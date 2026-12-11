#include "rl_car.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
extern int actor_board_selftest(float *maximum_error);
static RLCommand command(uint32_t now,unsigned flags) {RLCommand c={.sequence=1,.flags=flags,.time_us=now};return c;}
static RLCarConfig config(void) {
  /* Synthetic software-test values; these are NOT M3508 calibration data. */
  RLCarConfig c={.calibration={.torque_constant_nm_per_a={.05f,.06f},.current_limit_a={.4f,.3f},.motor_sign={1,-1},.verified=1},
    .sensor_verified=1,.output_enabled=1,.timing_verified=1,.vehicle_verified=1,.bench_enabled=1};return c;
}
static RLSensors sensors(uint32_t now) {
  RLSensors s={.up_body={0,0,1},.specific_force_m_s2={0,0,9.81f},.imu_time_us=now,.encoder_time_us=now};return s;
}
static void arm(RLCar *car,uint32_t now,unsigned mode) {
  RLCommand c=command(now,0);rl_car_command(car,&c);c.flags=3|mode;rl_car_command(car,&c);
}
static int step(RLCar *car,uint32_t now) {
  RLSensors s=sensors(now);uint32_t times[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(car,now,&s,times,temp);return car->armed;
}
int main(void) {
  float error;assert(actor_board_selftest(&error));assert(error<2e-5f);
  float s[3]={1,2,3},b[3];rl_sensor_to_body(s,b);assert(b[0]==2&&b[1]==-1&&b[2]==3);
  rl_sensor_to_body(s,s);assert(s[0]==2&&s[1]==-1&&s[2]==3);
  int16_t currents[2]={-819,1638};uint8_t packed[8];rl_pack_currents(currents,packed);
  assert(packed[0]==0xfc&&packed[1]==0xcd&&packed[2]==6&&packed[3]==0x66);
  for(int i=4;i<8;i++)assert(!packed[i]);
  uint8_t frame[8]={0,0,0xff,0x9c};assert(rl_c620_rpm(frame)==-100);
  RLCar car;RLCarConfig cfg=config();uint32_t now=10000;
  rl_car_init(&car,&cfg,1);RLCommand cmd=command(now,3);rl_car_command(&car,&cmd);assert(!step(&car,now));
  arm(&car,now,0);assert(step(&car,now));assert(car.fault==0);
  cmd=command(now,0);rl_car_command(&car,&cmd);assert(!car.armed&&!car.sent[0]&&!car.sent[1]);
  arm(&car,now,0);assert(step(&car,now));
  RLSensors v=sensors(now+2000);uint32_t times[2]={now+2000,now-7000};uint8_t temp[2]={25,25};
  rl_car_step(&car,now+2000,&v,times,temp);assert(car.fault==CAR_WHEEL_STALE&&!car.armed);
  cmd=command(now+4000,3);rl_car_command(&car,&cmd);assert(!step(&car,now+4000)); /* no automatic rearm */
  arm(&car,now+6000,0);assert(step(&car,now+6000));
  assert(!step(&car,now+208000));assert(car.fault==CAR_COMMAND);
  arm(&car,now+210000,0);v=sensors(now+210000);v.up_body[2]=.5f;v.up_body[0]=.8660254f;
  times[0]=times[1]=now+210000;rl_car_step(&car,now+210000,&v,times,temp);assert(car.fault==RL_TILT);
  cfg.calibration.verified=0;rl_car_init(&car,&cfg,1);arm(&car,now,0);assert(!step(&car,now));assert(car.fault==RL_CALIBRATION);
  cfg=config();cfg.timing_verified=0;rl_car_init(&car,&cfg,1);arm(&car,now,0);assert(!step(&car,now)&&car.fault==CAR_CONFIG);
  cfg=config();cfg.output_enabled=0;rl_car_init(&car,&cfg,1);arm(&car,now,0);assert(step(&car,now));
  for(unsigned i=1;i<=50;i++) {cmd=command(now+i*2000,3);cmd.forward=.1f;rl_car_command(&car,&cmd);
    assert(step(&car,cmd.time_us));assert(car.sent[0]==0&&car.sent[1]==0);}
  cfg=config();rl_car_init(&car,&cfg,0);arm(&car,now,0);assert(!step(&car,now)&&car.fault==CAR_SELFTEST);
  cfg=config();rl_car_init(&car,&cfg,1);now=0xffffff00U;arm(&car,now,0);assert(step(&car,now));assert(step(&car,now+2000U));
  cfg=config();rl_car_init(&car,&cfg,1);now=10000;arm(&car,now,0);v=sensors(now);v.gyro_rad_s[0]=NAN;
  times[0]=times[1]=now;rl_car_step(&car,now,&v,times,temp);assert(car.fault==RL_INPUT&&!car.sent[0]);
  cfg=config();rl_car_init(&car,&cfg,1);arm(&car,now,0);temp[1]=70;
  rl_car_step(&car,now,&v,times,temp);assert(car.fault==CAR_TEMPERATURE);temp[1]=25;
  /* Raw calibration pulses need neither a guessed Kt nor a running attitude filter. */
  cfg=config();cfg.calibration.verified=0;cfg.sensor_verified=0;rl_car_init(&car,&cfg,1);
  arm(&car,now,RL_CMD_BENCH);cmd=command(now,7);cmd.forward=20;cmd.turn=-20;rl_car_command(&car,&cmd);
  rl_car_step(&car,now,NULL,times,temp);assert(car.armed&&car.sent[0]==327&&car.sent[1]==-245);
  times[0]=times[1]=now+200000;cmd.time_us=now+200000;rl_car_command(&car,&cmd);
  rl_car_step(&car,now+200000,NULL,times,temp);assert(car.fault==CAR_BENCH_DONE&&!car.sent[0]);
  cmd.time_us+=2000;rl_car_command(&car,&cmd);assert(!step(&car,cmd.time_us));
  /* One DISARM packet also clears a bench session; changing live modes does not. */
  rl_car_init(&car,&cfg,1);arm(&car,now,RL_CMD_BENCH);assert(step(&car,now));
  cmd=command(now,0);rl_car_command(&car,&cmd);assert(!car.armed&&car.saw_disarm);
  cmd=command(now,3);rl_car_command(&car,&cmd);assert(car.arm_pending);
  rl_car_init(&car,&cfg,1);arm(&car,now,RL_CMD_BENCH);assert(step(&car,now));
  cmd=command(now+2000,3);rl_car_command(&car,&cmd);assert(!car.armed&&car.fault==CAR_COMMAND);
  cfg.bench_enabled=0;rl_car_init(&car,&cfg,1);arm(&car,now,RL_CMD_BENCH);
  assert(!step(&car,now)&&car.fault==CAR_CONFIG);
  puts("runtime tests passed: actor vectors, axes, CAN, arming, stale wheel, heartbeat, tilt, limits, shadow, NaN, wrap, pulse timeout");
  return 0;
}
