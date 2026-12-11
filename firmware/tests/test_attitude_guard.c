#include "rl_car.h"
#include "rl_config.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static RLCarConfig cfg(void) {
  RLCarConfig c={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},
    .current_limit_a={8,8},.motor_sign={-1,1}},.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};
  return c;
}
static void tick_spin(RLCar *c,uint32_t now,float angle,int roll,int stale,float rate,float spin) {
  RLCommand cmd={.flags=3,.time_us=now};rl_car_command(c,&cmd);
  RLSensors s={.up_body={0,0,cosf(angle)},.imu_time_us=now-(stale?7000U:0),.encoder_time_us=now};
  s.up_body[roll?1:0]=(roll?1.f:-1.f)*sinf(angle);
  s.gyro_rad_s[roll?0:1]=rate;
  for(int k=0;k<3;k++)s.gyro_rad_s[k]+=spin*s.up_body[k];
  for(int k=0;k<3;k++)s.specific_force_m_s2[k]=9.81f*s.up_body[k];
  uint32_t ts[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(c,now,&s,ts,temp);
}
static void tick(RLCar *c,uint32_t now,float angle,int roll,int stale,float rate) {
  tick_spin(c,now,angle,roll,stale,rate,0.f);
}
static void begin(RLCar*c,RLCarConfig*v,uint32_t now) {
  rl_car_init(c,v,1);RLCommand cmd={.time_us=now};rl_car_command(c,&cmd);tick(c,now,0,0,0,0);assert(c->armed);
}
int main(void) {
  RLCar c;RLCarConfig v=cfg();float angle=50.f*.01745329252f;
  for(int roll=0;roll<2;roll++)for(int sign=-1;sign<=1;sign+=2) {
    uint32_t now=0xffff0000U;begin(&c,&v,now);
    unsigned limit=roll?50:110;
    for(unsigned i=1;i<=limit;i++) {
      tick(&c,now+i*2000U,sign*angle,roll,0,0);
      if(RL_CONTINUOUS_RECOVERY||i<limit)assert(c.armed&&c.fault==0);
      else assert(!c.armed&&c.fault==RL_TILT&&!c.sent[0]&&!c.sent[1]);
    }
  }
  /* Large, brief pitch; full reset below40deg, no accumulation across bumps. */
  uint32_t now=100000;begin(&c,&v,now);
  for(unsigned j=0;j<5;j++) {
    for(unsigned i=0;i<40;i++){now+=2000;tick(&c,now,angle,0,0,0);assert(c.armed);}
    now+=2000;tick(&c,now,.1f,0,0,0);assert(c.armed);
  }
  /* Inward angular motion gets400ms, still bounded. */
  begin(&c,&v,now);
  for(unsigned i=1;i<=200;i++) {
    tick(&c,now+i*2000,angle,0,0,-1);
    if(RL_CONTINUOUS_RECOVERY||i<200)assert(c.armed);else assert(c.fault==RL_TILT&&!c.armed);
  }
  begin(&c,&v,now);for(unsigned i=1;i<=4;i++)tick(&c,now+i*2000,66.f*.01745329252f,0,0,0);assert(RL_CONTINUOUS_RECOVERY?(c.armed&&c.fault==0):(c.fault==RL_TILT&&!c.sent[0]));
  begin(&c,&v,now);tick(&c,now+2000,angle,0,1,0);assert(c.fault==RL_STALE_SENSOR&&!c.sent[0]);
  /* Grace period never weakens the15deg entry gate. */
  rl_car_init(&c,&v,1);RLCommand cmd={.time_us=now};rl_car_command(&c,&cmd);
  tick(&c,now,angle,0,0,0);assert(c.fault==RL_TILT&&!c.armed);
  for(int sign=-1;sign<=1;sign+=2) {
    now=100000;begin(&c,&v,now);
    /* Normal slope/turn and short spin peaks leave inference active. */
    for(unsigned i=0;i<30;i++){now+=2000;tick_spin(&c,now,.60f,1,0,0,sign*1.5f);assert(c.armed);}
    for(unsigned i=0;i<15;i++){now+=2000;tick_spin(&c,now,.60f,1,0,0,sign*5.f);assert(c.armed);}
    now+=2000;tick_spin(&c,now,.60f,1,0,0,sign*1.5f);assert(c.armed);
    for(unsigned i=0;i<15;i++){now+=2000;tick_spin(&c,now,.60f,1,0,0,sign*5.f);assert(c.armed);}
    unsigned count=c.inference_count;
    now+=2000;tick_spin(&c,now,.60f,1,0,0,sign*5.f);
    assert(!c.armed&&c.fault==RL_TILT&&!c.sent[0]&&!c.sent[1]&&c.inference_count==count);
    now+=2000;tick(&c,now,0,0,0,0);
    assert(!c.armed&&c.fault==RL_TILT&&!c.sent[0]&&!c.sent[1]&&c.inference_count==count);
  }
  /* Recover in both pitch directions while bounding each applied current step. */
  for(int sign=-1;sign<=1;sign+=2) {
    now=100000;begin(&c,&v,now);
    int16_t previous[2]={c.sent[0],c.sent[1]};
    for(unsigned j=1;j<=8;j++) {
      tick(&c,now+j*2000U,sign*.42f,0,0,0);
      assert(c.armed&&c.fault==CAR_NONE);
      for(unsigned wheel=0;wheel<2;wheel++) {
        float change=abs(c.sent[wheel]-previous[wheel])*(20.f/16384.f);
        assert(change<=1.402f);
        previous[wheel]=c.sent[wheel];
      }
    }
    assert(abs(c.sent[0])+abs(c.sent[1])>200);
  }
  puts("lean current transition: bounded current on both wheels in both pitch directions");
  puts("attitude integration passed: brief tilt allowed; severe tilt and spin latch zero output; entry and stale gates");
}
