/* Actual v51 inference and command state machine; no hardware or synthetic Kt. */
#include "rl_car.h"
#include "rl_telemetry.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static RLCar car;
static uint32_t now=10000;
static RLCarConfig cfg={.diagnostic_enabled=1};
static RLSensors sensor;
static void fresh(void) {
  sensor=(RLSensors){.up_body={.05f,0,.9987492f},.specific_force_m_s2={.4905f,0,9.79773f},
    .imu_time_us=now,.encoder_time_us=now};
}
static void request(unsigned flags) {
  RLCommand cmd={.time_us=now,.flags=flags};rl_car_command(&car,&cmd);
}
static void step(void) {uint32_t times[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(&car,now,&sensor,times,temp);}
static void begin(void) {rl_car_init(&car,&cfg,1);request(0);request(11);fresh();step();}
static void zero(void) {assert(!car.sent[0]&&!car.sent[1]&&!car.predicted[0]&&!car.predicted[1]);}
int main(int argc,char **argv) {
  begin();assert(car.diagnostic_active&&!car.armed&&car.fault==0&&car.inference_count==1);zero();
  float first[2]={car.diagnostic.raw_action[0],car.diagnostic.raw_action[1]};
  assert(fabsf(first[0])+fabsf(first[1])>1e-5f);
  /* For 20 identical steady observations, action history must stay at actual zero.
     Accidentally feeding predicted actions back changes these real network outputs. */
  for(unsigned i=1;i<20;i++) {
    now+=2000;fresh();request(11);step();assert(car.diagnostic_active&&car.inference_count==i+1);zero();
    for(int k=0;k<2;k++) {
      assert(fabsf(car.diagnostic.raw_action[k]-first[k])<1e-7f);
      assert(fabsf(car.diagnostic.torque_nm[k]-.06f*fmaxf(-1,fminf(1,first[k])))<1e-6f);
    }
  }
  for(unsigned i=0;i<1000;i++) {
    now+=2000;fresh();request(11);step();assert(car.diagnostic_active);zero();
    for(int k=0;k<2;k++)assert(isfinite(car.diagnostic.raw_action[k])&&fabsf(car.diagnostic.torque_nm[k])<=.120001f);
  }
  RLTelemetry t={.magic={'R','L','T','2'},.flags=0x303,.imu_status=2};
  memcpy(t.raw_action,car.diagnostic.raw_action,sizeof(t.raw_action));
  memcpy(t.policy_torque_nm,car.diagnostic.torque_nm,sizeof(t.policy_torque_nm));
  t.policy_us=777;t.inference_count=car.inference_count;t.previous_complete_loop_us=1234;t.max_complete_loop_us=1500;
  t.crc=rl_crc32((const uint8_t *)&t,sizeof(t)-4);
  if(argc==2){FILE *f=fopen(argv[1],"wb");assert(f);assert(fwrite(&t,1,sizeof(t),f)==sizeof(t));assert(fclose(f)==0);}
  /* The output boundary rejects a nonzero upstream target even if output is enabled. */
  int16_t bad[2]={1200,-1300},safe[2];car.config.output_enabled=1;
  rl_car_output_currents(&car,bad,safe);assert(!safe[0]&&!safe[1]);
  car.diagnostic_active=0;car.armed=1;rl_car_output_currents(&car,bad,safe);assert(!safe[0]&&!safe[1]);
  car.command.flags=3;car.diagnostic_active=1;rl_car_output_currents(&car,bad,safe);assert(!safe[0]&&!safe[1]);
  begin();request(3);assert(car.fault==CAR_COMMAND&&!car.diagnostic_active);zero();request(11);fresh();step();assert(!car.diagnostic_active);
  begin();request(7);assert(car.fault==CAR_COMMAND&&!car.diagnostic_active);zero();
  begin();now+=202000;fresh();step();assert(car.fault==CAR_COMMAND&&!car.diagnostic_active);zero();
  request(11);step();assert(!car.diagnostic_active); /* fault cannot rearm without DISARM */
  begin();now+=2000;fresh();sensor.imu_time_us=now-7000;step();assert(car.fault==RL_STALE_SENSOR&&!car.diagnostic_active);zero();
  begin();now+=2000;fresh();uint32_t times[2]={now-7000,now};uint8_t temp[2]={25,25};
  rl_car_step(&car,now,&sensor,times,temp);assert(car.fault==CAR_WHEEL_STALE);zero();
  begin();for(int i=0;i<4;i++){now+=2000;fresh();sensor.up_body[0]=.91354546f;sensor.up_body[2]=.40673664f;step();if(i<3)assert(car.diagnostic_active);zero();}assert(car.fault==RL_TILT);
  begin();now+=2000;fresh();sensor.gyro_rad_s[0]=NAN;step();assert(car.fault==RL_INPUT);zero();
  begin();now+=7000;fresh();request(11);step();assert(car.fault==RL_TIMING);zero();
  begin();now+=2000;fresh();times[0]=times[1]=now;temp[0]=70;rl_car_step(&car,now,&sensor,times,temp);assert(car.fault==CAR_TEMPERATURE);zero();temp[0]=25;
  cfg.diagnostic_enabled=0;begin();assert(car.fault==CAR_CONFIG&&!car.diagnostic_active);zero();cfg.diagnostic_enabled=1;
  rl_car_init(&car,&cfg,0);request(0);request(11);fresh();step();assert(car.fault==CAR_SELFTEST);zero();
  rl_car_init(&car,&cfg,1);request(0);request(11);times[0]=times[1]=now;
  rl_car_step(&car,now,NULL,times,temp);assert(car.fault==CAR_IMU);zero();
  rl_car_init(&car,&cfg,1);request(0);request(15);fresh();step();assert(car.fault==CAR_COMMAND);zero();
  /* A diagnostic entry cannot subsequently enter the calibrated current path. */
  rl_diagnostic_start();fresh();float requested[2]={0};int16_t current[2]={123,123};
  assert(!rl_tick(now,&sensor,requested,now,current));assert(!current[0]&&!current[1]);
  now=0xffffff00U;begin();now+=2000;fresh();request(11);step();assert(car.diagnostic_active);zero();
  request(0);assert(!car.diagnostic_active&&!car.armed);zero();
  puts("diagnostic tests passed: real actor, zero action history, absent calibration, final output guard, mode isolation, heartbeat/stale/tilt/NaN/timing/temp/selftest/wrap faults, RLT2 C fixture");
}
