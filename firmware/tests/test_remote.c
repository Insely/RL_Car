#include "rl_remote.h"
#include "rl_config.h"
#include "rl_car.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t packet[18];
static void encode(int x,int y,unsigned sw) {
  unsigned c[4]={(unsigned)(1024+x),(unsigned)(1024+y),1024,1024};memset(packet,0,18);
  packet[0]=c[0];packet[1]=(c[0]>>8)|(c[1]<<3);packet[2]=(c[1]>>5)|(c[2]<<6);
  packet[3]=c[2]>>2;packet[4]=(c[2]>>10)|(c[3]<<1);packet[5]=(c[3]>>7)|(sw<<4)|(3U<<6);
  packet[17]=4; /* wheel center=1024 */
}
static uint32_t update(RLRemoteState *s,uint32_t now,int x,int y,unsigned sw,uint32_t fault,RLCommand *cmd) {
  encode(x,y,sw);rl_remote_receive(packet,18,now);RLRemoteRx rx=rl_remote_rx;
  return rl_remote_command(s,&DT7_data,&rx,now,fault,CAR_NONE,cmd);
}
static void ready(RLRemoteState *s,uint32_t now,RLCommand *cmd) {
  update(s,now,0,0,RC_SW_UP,CAR_WAIT,cmd);
  update(s,now+RL_REMOTE_STOP_HOLD_US,0,0,RC_SW_UP,CAR_WAIT,cmd);assert(s->ready&&!cmd->flags);
  update(s,now+RL_REMOTE_STOP_HOLD_US+2000,0,0,RC_SW_MID,CAR_WAIT,cmd);assert(s->active&&cmd->flags==3&&!cmd->forward&&!cmd->turn);
}
static void car_tick(RLRemoteState *remote,RLCar *car,uint32_t now,unsigned sw,float pitch,float wheel) {
  encode(0,0,sw);rl_remote_receive(packet,18,now);RLRemoteRx rx=rl_remote_rx;
  RLSensors sample={.up_body={-sinf(pitch),0,cosf(pitch)},.wheel_rad_s={wheel,0},
    .imu_time_us=now,.encoder_time_us=now};
  for(unsigned i=0;i<3;i++)sample.specific_force_m_s2[i]=9.81f*sample.up_body[i];
  uint32_t times[2]={now,now};uint8_t temp[2]={25,25};
  uint32_t entry=car->armed?CAR_NONE:rl_car_remote_entry_fault(now,&sample,times,temp);
  RLCommand cmd;
  uint32_t reason=rl_remote_command(remote,&DT7_data,&rx,now,car->fault,entry,&cmd);
  rl_car_command(car,&cmd);
  if(reason)rl_car_trip(car,reason);
  rl_car_step(car,now,&sample,times,temp);
}
static void test_rearm_after_fall(const RLCarConfig *cfg) {
  RLRemoteState remote;RLCar car;rl_remote_init(&remote);rl_car_init(&car,cfg,1);
  uint32_t now=0xfffef000U;
  for(unsigned i=0;i<=150;i++,now+=2000)car_tick(&remote,&car,now,RC_SW_DOWN,0,0);
  car_tick(&remote,&car,now,RC_SW_MID,0,0);assert(car.armed&&car.inference_count==1);
  for(unsigned repeat=0;repeat<4;repeat++) {
    for(unsigned i=0;i<4;i++){now+=2000;car_tick(&remote,&car,now,RC_SW_MID,1.17f,0);}
    assert(!car.armed&&car.fault==RL_TILT&&!car.sent[0]&&!car.sent[1]);
    uint32_t count=car.inference_count;
    for(unsigned i=0;i<=150;i++){now+=2000;car_tick(&remote,&car,now,RC_SW_DOWN,0,2.2f);}
    assert(!remote.ready&&rl_remote_debug.entry_fault==CAR_TRIAL_SPEED);
    now+=2000;car_tick(&remote,&car,now,RC_SW_MID,0,0);assert(!car.armed);
    for(unsigned i=0;i<30;i++){now+=2000;car_tick(&remote,&car,now,RC_SW_MID,0,0);}
    assert(!car.armed&&car.inference_count==count);
    for(unsigned i=0;i<=150;i++){now+=2000;car_tick(&remote,&car,now,RC_SW_DOWN,.30f,1.5f);}
    assert(!remote.ready&&rl_remote_debug.entry_fault==RL_TILT);
    for(unsigned i=0;i<25;i++){now+=2000;car_tick(&remote,&car,now,RC_SW_DOWN,0,1.5f);}
    assert(!remote.ready);
    now+=2000;car_tick(&remote,&car,now,RC_SW_DOWN,0,1.5f);
    assert(remote.ready&&rl_remote_debug.entry_fault==CAR_NONE);
    now+=2000;car_tick(&remote,&car,now,RC_SW_MID,0,1.5f);
    assert(car.armed&&car.fault==CAR_NONE&&car.inference_count==count+1);
  }
  puts("DT7 rearm: four tilt trips, blocked wheel/tilt readiness, fresh manual switch required");
}
int main(void) {
  RLRemoteState s;RLCommand cmd;rl_remote_init(&s);uint32_t t=100000;
  update(&s,t,0,0,RC_SW_MID,CAR_WAIT,&cmd);assert(!cmd.flags&&!s.active); /* no boot auto-arm */
  update(&s,t+2000,0,0,RC_SW_DOWN,CAR_WAIT,&cmd);assert(!cmd.flags);
  update(&s,t+4000,0,0,RC_SW_UP,CAR_WAIT,&cmd);
  update(&s,t+6000,0,0,RC_SW_MID,CAR_WAIT,&cmd);assert(!cmd.flags); /* stop must be held */
  ready(&s,t+10000,&cmd);t+=RL_REMOTE_STOP_HOLD_US+12000;
  update(&s,t+2000,660,660,RC_SW_MID,0,&cmd);
  assert(cmd.forward>0&&cmd.forward<=RL_REMOTE_ACCEL_M_S2*.0021f&&cmd.turn<0);
  for(unsigned i=2;i<1002;i++)update(&s,t+i*2000,660,660,RC_SW_MID,0,&cmd);
  assert(fabsf(cmd.forward-RL_REMOTE_MAX_FORWARD_M_S)<1e-5f&&fabsf(cmd.turn+RL_REMOTE_MAX_TURN_RAD_S)<1e-5f);
  t+=2002000;
  for(unsigned i=1;i<1002;i++)update(&s,t+i*2000,0,0,RC_SW_MID,0,&cmd);
  assert(!cmd.forward&&!cmd.turn&&cmd.flags==3); /* centered maintains balance */
  t+=2002000;
  update(&s,t+2000,40,-40,RC_SW_MID,0,&cmd);assert(cmd.flags==3&&!cmd.forward&&!cmd.turn);
  update(&s,t+4000,41,-41,RC_SW_MID,0,&cmd);assert(cmd.flags==3&&cmd.forward<0&&cmd.turn<0);
  update(&s,t+6000,0,0,RC_SW_MID,0,&cmd);assert(cmd.flags==3&&!cmd.forward&&!cmd.turn);
  t+=6000;
  RLRemoteRx rx=rl_remote_rx;
  assert(rl_remote_command(&s,&DT7_data,&rx,t+100001,0,CAR_NONE,&cmd)==CAR_REMOTE_LOST);
  assert(!cmd.flags&&!s.active&&!s.ready);
  update(&s,t+102000,0,0,RC_SW_MID,CAR_WAIT,&cmd);assert(!cmd.flags); /* reconnect needs stop */
  ready(&s,t+104000,&cmd);t+=RL_REMOTE_STOP_HOLD_US+106000;
  assert(update(&s,t+2000,0,0,RC_SW_MID,RL_TILT,&cmd)==RL_TILT&&!cmd.flags);
  update(&s,t+4000,0,0,RC_SW_MID,CAR_WAIT,&cmd);assert(!cmd.flags); /* fault never auto-rearms */
  ready(&s,t+6000,&cmd);t+=RL_REMOTE_STOP_HOLD_US+8000;
  update(&s,t+2000,0,0,RC_SW_UP,0,&cmd);assert(!cmd.flags&&!cmd.forward&&!cmd.turn);
  update(&s,t+302000,0,0,RC_SW_DOWN,CAR_WAIT,&cmd);assert(!cmd.flags&&s.ready);
  update(&s,t+304000,0,0,RC_SW_MID,CAR_WAIT,&cmd);assert(cmd.flags==3&&s.active);
  update(&s,t+306000,0,0,RC_SW_DOWN,0,&cmd);assert(!cmd.flags&&!s.active);
  t+=310000;ready(&s,t,&cmd);t+=RL_REMOTE_STOP_HOLD_US+2000;
  /* A clean frame before the next control snapshot cannot hide a UART fault. */
  rl_remote_rx_transport_error();
  assert(update(&s,t+2000,0,0,RC_SW_MID,CAR_NONE,&cmd)==CAR_REMOTE_LOST);
  assert(rl_remote_rx.valid&&!cmd.flags&&!s.active&&rl_remote_debug.last_trip==CAR_REMOTE_LOST);
  update(&s,t+4000,0,0,RC_SW_MID,CAR_WAIT,&cmd);assert(!cmd.flags&&!s.active);
  t+=6000;
  /* Off-center activation, invalid/partial data, DBUS without CRC, and wrap-around. */
  rl_remote_init(&s);update(&s,t,0,0,RC_SW_UP,CAR_WAIT,&cmd);
  update(&s,t+300000,0,0,RC_SW_UP,CAR_WAIT,&cmd);
  update(&s,t+302000,0,100,RC_SW_MID,CAR_WAIT,&cmd);assert(!cmd.flags&&!s.ready);
  encode(0,0,RC_SW_UP);rl_remote_receive(packet,17,t);assert(!rl_remote_rx.valid);
  encode(0,0,RC_SW_UP);packet[5]&=15;rl_remote_receive(packet,18,t);assert(!rl_remote_rx.valid);
  encode(0,0,RC_SW_UP);packet[0]=0;packet[1]&=248;rl_remote_receive(packet,18,t);assert(!rl_remote_rx.valid);
  uint8_t burst[36];encode(123,-234,RC_SW_UP);memcpy(burst,packet,18);memcpy(burst+18,packet,18);
  unsigned n=rl_remote_rx.valid_frames;rl_remote_receive(burst,36,t);
  assert(rl_remote_rx.valid&&rl_remote_rx.valid_frames==n+2&&DT7_data.rc.ch[0]==123&&DT7_data.rc.ch[1]==-234);
  rl_remote_init(&s);ready(&s,0xffff0000U,&cmd);assert(s.active);
  rl_remote_rx_error();rx=rl_remote_rx;
  assert(rl_remote_command(&s,&DT7_data,&rx,0xffff0000U+302000,0,CAR_NONE,&cmd)==CAR_REMOTE_LOST&&!cmd.flags);
  /* Remote profile drives the same controller beyond 5 seconds; trial remains bounded. */
  RLCar c;RLCarConfig cfg={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},.current_limit_a={2,2},.motor_sign={-1,1}},.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};
  test_rearm_after_fall(&cfg);
  rl_car_init(&c,&cfg,1);cmd=(RLCommand){.time_us=100000};rl_car_command(&c,&cmd);
  for(unsigned i=0;i<3000;i++) {
    uint32_t now=100000+i*2000;cmd=(RLCommand){.time_us=now,.flags=3,.forward=i?-.10f:0,.turn=i?.3f:0};rl_car_command(&c,&cmd);
    RLSensors sensors={.up_body={0,0,1},.specific_force_m_s2={0,0,9.81f},.imu_time_us=now,.encoder_time_us=now};
    uint32_t times[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(&c,now,&sensors,times,temp);
    assert(c.fault==0&&c.armed&&abs(c.sent[0])<=1638&&abs(c.sent[1])<=1638);
  }
  /* Remote capture from +/-8deg, beyond old5deg entry, uses the real attitude. */
  for(int sign=-1;sign<=1;sign+=2) {
    rl_car_init(&c,&cfg,1);uint32_t now=7000000;
    cmd=(RLCommand){.time_us=now};rl_car_command(&c,&cmd);cmd.flags=3;rl_car_command(&c,&cmd);
    float angle=sign*8.f*.01745329252f;
    RLSensors tilted={.up_body={-sinf(angle),0,cosf(angle)},.imu_time_us=now,.encoder_time_us=now};
    for(unsigned j=0;j<3;j++)tilted.specific_force_m_s2[j]=9.81f*tilted.up_body[j];
    uint32_t ts[2]={now,now};uint8_t tp[2]={25,25};rl_car_step(&c,now,&tilted,ts,tp);
    assert(c.fault==0&&c.armed&&c.inference_count==1&&tilted.up_body[0]!=0);
    int16_t actual[2]={c.sent[0],c.sent[1]},expected[2];
    assert(rl_arm_nominal(&cfg.calibration));float request[2]={0,0};
    assert(rl_tick(now,&tilted,request,now,expected));assert(actual[0]==expected[0]&&actual[1]==expected[1]);
    /* Outside15deg on entry is rejected both on entry and during control. */
    angle=sign*15.5f*.01745329252f;tilted.up_body[0]=-sinf(angle);tilted.up_body[2]=cosf(angle);
    rl_car_init(&c,&cfg,1);cmd.flags=0;rl_car_command(&c,&cmd);cmd.flags=3;rl_car_command(&c,&cmd);
    rl_car_step(&c,now,&tilted,ts,tp);assert(c.fault==RL_TILT&&!c.armed&&!c.sent[0]&&!c.sent[1]);
  }
  /* Restore the moving remote session for the command-range guard below. */
  rl_car_init(&c,&cfg,1);cmd=(RLCommand){.time_us=100000};rl_car_command(&c,&cmd);
  cmd.flags=3;rl_car_command(&c,&cmd);
  cmd.forward=RL_REMOTE_MAX_FORWARD_M_S+.001f;rl_car_command(&c,&cmd);uint32_t now=cmd.time_us;RLSensors z={.up_body={0,0,1},.imu_time_us=now,.encoder_time_us=now};
  uint32_t times[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(&c,now,&z,times,temp);assert(c.fault==CAR_COMMAND&&!c.sent[0]&&!c.sent[1]);
  puts("DT7 remote tests passed: original struct, framing/range,boot inhibit,stop hold,neutral arm,mode/slew,loss/fault/reconnect,wrap,6s powered motion and2A guard");
}
