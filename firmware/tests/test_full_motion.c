#include "rl_car.h"
#include "rl_config.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static RLCarConfig cfg(void) {
  RLCarConfig v={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},
    .current_limit_a={8,8},.motor_sign={-1,1}},.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};return v;
}
static RLSensors sensors(uint32_t now,float angle,float wheel,float force) {
  RLSensors s={.up_body={-sinf(angle),0,cosf(angle)},.wheel_rad_s={wheel,wheel},.imu_time_us=now,.encoder_time_us=now};
  for(unsigned i=0;i<3;i++)s.specific_force_m_s2[i]=force*s.up_body[i];
  return s;
}
static void begin(RLCar *c,RLCarConfig *v,uint32_t now) {
  rl_car_init(c,v,1);RLCommand cmd={.time_us=now};rl_car_command(c,&cmd);
}
static void step(RLCar *c,uint32_t now,float forward,float turn,float angle,float wheel,float force) {
  RLCommand cmd={.time_us=now,.flags=3,.forward=forward,.turn=turn};rl_car_command(c,&cmd);
  RLSensors s=sensors(now,angle,wheel,force);uint32_t t[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(c,now,&s,t,temp);
}
int main(void) {
  RLCar c;RLCarConfig v=cfg();uint32_t now=100000;begin(&c,&v,now);
  /* Full-range command must reach the actual history builder, not a hidden.25 clip. */
  int16_t expected[800][2];assert(rl_arm_nominal_motion(&v.calibration));
  for(unsigned i=0;i<800;i++) {
    uint32_t t=now+i*2000;RLSensors s=sensors(t,.04f,i?33.333333f:0,9.81f);
    float request[2]={i?1.f:0,i?1.5f:0};assert(rl_tick(t,&s,request,t,expected[i]));
  }
  begin(&c,&v,now);
  for(unsigned i=0;i<800;i++) {
    step(&c,now+i*2000,i?1.f:0,i?1.5f:0,.04f,i?33.333333f:0,9.81f);
    assert(c.armed&&c.fault==0&&c.sent[0]==expected[i][0]&&c.sent[1]==expected[i][1]);
    assert(abs(c.sent[0])<=6292&&abs(c.sent[1])<=6292); /* model.12Nm, nominalKt */
  }
  /*15deg entry; per-axis45deg dwell and65deg total tilt for8ms. */
  begin(&c,&v,now);step(&c,now,0,0,.24f,0,9.81f);assert(c.armed);
  step(&c,now+2000,0,0,.48f,0,9.81f);assert(c.armed&&c.fault==0);
  step(&c,now+4000,0,0,.60f,0,9.81f);assert(c.armed&&c.fault==0);
  for(unsigned i=3;i<7;i++)step(&c,now+i*2000,0,0,1.16f,0,9.81f);
  assert(RL_CONTINUOUS_RECOVERY?(c.armed&&c.fault==0):(c.fault==RL_TILT&&!c.sent[0]&&!c.sent[1]));
  /* Both signs/axes, non-unit up vectors, all motion entry points. */
  for(int sign=-1;sign<=1;sign+=2)for(unsigned axis=0;axis<3;axis++) {
    now=4000000;RLSensors x=sensors(now,0,0,9.81f);float req[2]={0,0};int16_t out[2];
    float angle=34.9f*.01745329252f;
    x.up_body[0]=axis==1?0:sign*sinf(angle)*(axis==2?.707106781f:1.f);
    x.up_body[1]=axis==0?0:sign*sinf(angle)*(axis==2?.707106781f:1.f);x.up_body[2]=cosf(angle);
    for(unsigned k=0;k<3;k++){x.specific_force_m_s2[k]=9.81f*x.up_body[k];x.up_body[k]*=.8f;}
    assert(rl_arm_nominal(&v.calibration));assert(!rl_tick(now,&x,req,now,out)&&rl_fault()==RL_TILT&&!out[0]&&!out[1]);
    RLCalibration verified=v.calibration;verified.verified=1;
    assert(rl_arm(&verified,1));assert(!rl_tick(now,&x,req,now,out)&&rl_fault()==RL_TILT);
    assert(rl_arm_nominal_motion(&v.calibration));assert(rl_tick(now,&x,req,now,out));
    RLPolicyDiagnostics d;assert(rl_diagnostic_start());assert(rl_diagnostic_tick(now,&x,req,now,&d));
    angle=66.f*.01745329252f;
    x.up_body[0]=axis==1?0:sign*sinf(angle)*(axis==2?.707106781f:1.f);
    x.up_body[1]=axis==0?0:sign*sinf(angle)*(axis==2?.707106781f:1.f);x.up_body[2]=cosf(angle);
    for(unsigned k=0;k<3;k++){x.specific_force_m_s2[k]=9.81f*x.up_body[k];x.up_body[k]*=.8f;}
    for(int diagnostic=0;diagnostic<2;diagnostic++) {
      assert(diagnostic?rl_diagnostic_start():rl_arm_nominal_motion(&v.calibration));
      for(unsigned i=0;i<4;i++) {
        uint32_t t=now+i*2000;x.imu_time_us=x.encoder_time_us=t;
        int ok=diagnostic?rl_diagnostic_tick(t,&x,req,t,&d):rl_tick(t,&x,req,t,out);
        if(i<3)assert(ok&&rl_fault()==RL_OK);else assert(!ok&&rl_fault()==RL_TILT);
      }
    }
    begin(&c,&v,now);step(&c,now,0,0,0,0,9.81f);assert(c.armed);
    for(unsigned i=1;i<=4;i++) {
      uint32_t t=now+i*2000;uint32_t ts[2]={t,t};uint8_t tp[2]={25,25};
      x.imu_time_us=x.encoder_time_us=t;RLCommand cmd={.time_us=t,.flags=3};rl_car_command(&c,&cmd);rl_car_step(&c,t,&x,ts,tp);
      if(RL_CONTINUOUS_RECOVERY||i<4)assert(c.armed&&!c.fault);else assert(c.fault==RL_TILT&&!c.armed&&!c.sent[0]&&!c.sent[1]);
    }
    begin(&c,&v,now);x.imu_time_us=x.encoder_time_us=now;uint32_t ts[2]={now,now};uint8_t tp[2]={25,25};RLCommand cmd={.time_us=now,.flags=3};
    rl_car_command(&c,&cmd);rl_car_step(&c,now,&x,ts,tp);assert(c.fault==RL_TILT&&!c.armed);
  }
  /* Freefall and landing history remain active with the final motion model. */
  now=100000;begin(&c,&v,now);step(&c,now,0,0,0,0,9.81f);
  for(unsigned i=1;i<=80;i++){step(&c,now+i*2000,1.f,1.5f,0,0,0);assert(c.armed&&c.fault==0);}
  assert(rl_policy_phase()&1U);
  for(unsigned i=81;i<650;i++){step(&c,now+i*2000,1.f,1.5f,.05f,0,9.81f);assert(c.armed&&c.fault==0&&abs(c.sent[0])<=6292&&abs(c.sent[1])<=6292);if(i==81)assert((rl_policy_phase()&3U)==2U);}
  assert(!(rl_policy_phase()&2U));
  /* Final output boundary respects both remote8A ceiling and per-wheel config. */
  int16_t requested[2]={6553,-6553},output[2];rl_car_output_currents(&c,requested,output);assert(output[0]==6553&&output[1]==-6553);
  requested[0]=6554;rl_car_output_currents(&c,requested,output);assert(!output[0]&&!output[1]);
  c.config.calibration.current_limit_a[0]=2;requested[0]=1639;requested[1]=0;
  rl_car_output_currents(&c,requested,output);assert(!output[0]&&!output[1]);
  /* Remote rejects requests outside the trained domain and caps above8A. */
  begin(&c,&v,now);step(&c,now,1.001f,0,0,0,9.81f);assert(c.fault==CAR_COMMAND);
  v.calibration.current_limit_a[0]=8.1f;begin(&c,&v,now);step(&c,now,0,0,0,0,9.81f);assert(c.fault==CAR_CONFIG);
  puts("full motion tests passed:1m/s1.5rad reaches policy,8A/model torque limits,15deg entry/continuous running recovery,legacy direct API attitude guards,freefall/landing phase and recovery duration,per-wheel boundary,trained range checks");
}
