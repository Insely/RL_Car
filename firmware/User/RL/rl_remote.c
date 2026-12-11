#include "rl_remote.h"
#include "rl_config.h"
#include "rl_car.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

volatile RLRemoteRx rl_remote_rx;
volatile RLRemoteDebug rl_remote_debug;

void rl_remote_rx_error(void) {rl_remote_rx.valid=0;rl_remote_rx.bad_frames++;}
/* 串口错误增加接收世代号。即使下一帧抢先到达，控制任务仍可识别这次中断。 */
void rl_remote_rx_transport_error(void) {
  rl_remote_rx_error();
  rl_remote_rx.discontinuities++;
}
static int valid_frame(const uint8_t *p) {
  unsigned ch[4]={ (p[0]|(p[1]<<8))&2047U,
    ((p[1]>>3)|(p[2]<<5))&2047U,
    ((p[2]>>6)|(p[3]<<2)|(p[4]<<10))&2047U,
    ((p[4]>>1)|(p[5]<<7))&2047U };
  for(unsigned i=0;i<4;i++)if(ch[i]<364U||ch[i]>1684U)return 0;
  unsigned a=(p[5]>>4)&3U,b=(p[5]>>6)&3U;
  return a>=1U&&a<=3U&&b>=1U&&b<=3U&&p[12]<=1U&&p[13]<=1U;
}
void rl_remote_receive(const uint8_t *bytes,uint32_t length,uint32_t now) {
  /* Normal DMA is restarted at IDLE/TC. Never scan a partial DBUS frame as valid. */
  if(!bytes||!length||length>36U||length%RC_FRAME_LENGTH){rl_remote_rx_error();return;}
  for(uint32_t i=0;i<length;i+=RC_FRAME_LENGTH) {
    const uint8_t *p=bytes+i;
    if(!valid_frame(p)){rl_remote_rx_error();return;}
  }
  for(uint32_t i=0;i<length;i+=RC_FRAME_LENGTH) {
    uint8_t packet[RC_FRAME_LENGTH];memcpy(packet,bytes+i,sizeof(packet));
    DT7_DecodeData(packet); /* Populate the original struct, including mouse/key. */
    rl_remote_rx.valid_frames++;
  }
  rl_remote_rx.last_us=now;rl_remote_rx.valid=1;
}
void rl_remote_init(RLRemoteState *s) {
  memset(s,0,sizeof(*s));
  s->last_discontinuity=rl_remote_rx.discontinuities;
}
static float stick(int16_t x) {
  float a=fabsf((float)x);
  if(a<=RL_REMOTE_DEADBAND)return 0;
  float value=fminf(1.f,(a-RL_REMOTE_DEADBAND)/(660.f-RL_REMOTE_DEADBAND));
  return x<0?-value:value;
}
static float slew(float old,float target,float step) {
  return old+fmaxf(-step,fminf(step,target-old));
}
uint32_t rl_remote_command(RLRemoteState *s,const DT7_data_s *d,const RLRemoteRx *rx,
                          uint32_t now,uint32_t car_fault,uint32_t entry_fault,RLCommand *cmd) {
  memset(cmd,0,sizeof(*cmd));cmd->time_us=rx->last_us;
  uint32_t elapsed=now-s->last_tick;s->last_tick=now;
  float dt=fminf(elapsed*1e-6f,.006f);
  int fresh=rx->valid&&rx->valid_frames&&(uint32_t)(now-rx->last_us)<=RL_REMOTE_TIMEOUT_US;
  int interrupted=rx->discontinuities!=s->last_discontinuity;
  s->last_discontinuity=rx->discontinuities;
  int neutral=abs((int)d->rc.ch[0])<=RL_REMOTE_DEADBAND&&abs((int)d->rc.ch[1])<=RL_REMOTE_DEADBAND;
  unsigned mode=(unsigned char)d->rc.s[RC_R_SW];
  if(s->active&&car_fault!=CAR_NONE&&car_fault!=CAR_WAIT) {
    s->fault=car_fault;s->active=s->ready=0;
  }
  if(!fresh || interrupted) {
    if(s->active)s->fault=CAR_REMOTE_LOST;
    s->active=s->ready=s->holding_stop=s->entry_valid=0;s->forward=s->turn=0;
  } else if(mode==RC_SW_UP||mode==RC_SW_DOWN) {
    s->active=0;s->forward=s->turn=0;
    if(!neutral){s->holding_stop=s->ready=s->entry_valid=0;}
    /* 停止档回中计时和传感器连续就绪计时独立进行，两项都通过才允许切入中位。 */
    else {
      if(!s->holding_stop){s->holding_stop=1;s->stop_since=now;}
      if(entry_fault)s->entry_valid=0;
      else if(!s->entry_valid){s->entry_valid=1;s->entry_since=now;}
      int held=(uint32_t)(now-s->stop_since)>=RL_REMOTE_STOP_HOLD_US;
      s->ready=held&&s->entry_valid&&(uint32_t)(now-s->entry_since)>=RL_REMOTE_ENTRY_STABLE_US;
      if(held)s->fault=0;
    }
  } else {
    /* 切入中位只使用此前获得的就绪许可。许可被消耗后须重新经过停止档。 */
    s->holding_stop=s->entry_valid=0;
    if(!s->active) {
      if(s->ready&&!s->fault&&!entry_fault&&mode==RC_SW_MID&&neutral)s->active=1;
      s->ready=0;
    }
    if(s->active) {
      if(mode!=RC_SW_MID){s->fault=CAR_REMOTE_LOST;s->active=0;}
      else {
        float forward=stick(d->rc.ch[1])*RL_REMOTE_FORWARD_SIGN*RL_REMOTE_MAX_FORWARD_M_S;
        float turn=stick(d->rc.ch[0])*RL_REMOTE_TURN_SIGN*RL_REMOTE_MAX_TURN_RAD_S;
        float forward_rate=(fabsf(forward)<fabsf(s->forward)||forward*s->forward<0)?RL_REMOTE_BRAKE_M_S2:RL_REMOTE_ACCEL_M_S2;
        s->forward=slew(s->forward,forward,forward_rate*dt);
        s->turn=slew(s->turn,turn,RL_REMOTE_TURN_ACCEL_RAD_S2*dt);
        cmd->forward=s->forward;cmd->turn=s->turn;cmd->flags=RL_CMD_ARM|RL_CMD_DEADMAN;
      }
    }
  }
  if(!s->active){s->forward=s->turn=0;}
  rl_remote_debug.age_us=now-rx->last_us;
  rl_remote_debug.valid_frames=rx->valid_frames;rl_remote_debug.bad_frames=rx->bad_frames;
  rl_remote_debug.fault=s->fault;
  if(s->fault)rl_remote_debug.last_trip=s->fault;
  for(unsigned i=0;i<5;i++)rl_remote_debug.channels[i]=d->rc.ch[i];
  for(unsigned i=0;i<2;i++)rl_remote_debug.switches[i]=(uint8_t)d->rc.s[i];
  rl_remote_debug.link_ok=fresh;rl_remote_debug.ready=s->ready;rl_remote_debug.active=s->active;
  rl_remote_debug.forward_m_s=cmd->forward;rl_remote_debug.turn_rad_s=cmd->turn;
  rl_remote_debug.entry_fault=entry_fault;
  return s->fault;
}
