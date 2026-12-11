#include "rl_car.h"
#include "rl_config.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static RLCarConfig config(void) {
  RLCarConfig v={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},
    .current_limit_a={2,2},.motor_sign={-1,1}},.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};return v;
}
static void begin(RLCar *c,RLCarConfig *v,uint32_t now) {
  rl_car_init(c,v,1);RLCommand cmd={.time_us=now};rl_car_command(c,&cmd);
}
static void step(RLCar *c,uint32_t now,float left,float right,float angle,int stale) {
  RLCommand cmd={.flags=3,.time_us=now};rl_car_command(c,&cmd);
  RLSensors s={.up_body={-sinf(angle),0,cosf(angle)},.specific_force_m_s2={0,0,9.81f},
    .wheel_rad_s={left,right},.imu_time_us=now,.encoder_time_us=now};
  uint32_t times[2]={now-(stale?7000:0),now};uint8_t temperature[2]={25,25};
  rl_car_step(c,now,&s,times,temperature);
  assert(s.wheel_rad_s[0]==left || (isnan(left)&&isnan(s.wheel_rad_s[0])));
  assert(s.wheel_rad_s[1]==right); /* caller's raw data is never overwritten */
}
int main(void) {
  RLCar c;RLCarConfig v=config();uint32_t now=100000;
  int16_t expected[200][2];begin(&c,&v,now);
  for(unsigned i=0;i<200;i++) {
    step(&c,now+i*2000,.2f,.1f,0,0);assert(c.armed&&c.fault==0);
    expected[i][0]=c.sent[0];expected[i][1]=c.sent[1];
  }
  begin(&c,&v,now);
  for(unsigned i=0;i<200;i++) {
    float left=(i==40||i==41)?-66.49409866f:.2f;
    float right=(i==70||i==71)?66.49409866f:.1f;
    step(&c,now+i*2000,left,right,0,0);
    assert(c.fault==0&&c.armed&&c.inference_count==i+1);
    assert(c.sent[0]==expected[i][0]&&c.sent[1]==expected[i][1]);
    assert(c.wheel_for_policy[0]==.2f&&c.wheel_for_policy[1]==.1f);
    assert(!c.overspeed_active[0]);
    assert(c.wheel_glitch_samples[0]==(i==40?1:(i==41?2:0)));
    assert(!c.overspeed_active[1]);
    assert(c.wheel_glitch_samples[1]==(i==70?1:(i==71?2:0)));
  }
  assert(c.overspeed_episodes[0]==0&&c.overspeed_episodes[1]==0);
  /* Recorded253RPM=26.49rad/s is now inside the remote hard speed bound and does not trip/hold. */
  begin(&c,&v,now);step(&c,now,0,0,0,0);
  for(unsigned i=1;i<=20;i++){step(&c,now+i*2000,-26.49409866f,0,0,0);assert(c.armed&&!c.overspeed_active[0]&&c.wheel_for_policy[0]==-26.49409866f);}
  /* Per-wheel duration, signs and timer wrap:50ms is inclusive and latches. */
  for(unsigned wheel=0;wheel<2;wheel++)for(int sign=-1;sign<=1;sign+=2) {
    now=0xffffe000U;begin(&c,&v,now);step(&c,now,0,0,0,0);now+=2000;
    for(unsigned i=0;i<=25;i++) {
      float w=sign*(RL_REMOTE_STOP_WHEEL_RAD_S+1.f);step(&c,now+i*2000,wheel?0:w,wheel?w:0,0,0);
      if(RL_CONTINUOUS_RECOVERY)assert(c.fault==0&&c.armed&&!c.overspeed_active[wheel]);
      else if(i<25)assert(c.fault==0&&c.armed&&c.overspeed_active[wheel]);
      else assert(c.fault==CAR_TRIAL_SPEED&&!c.armed&&!c.sent[0]&&!c.sent[1]);
    }
    step(&c,now+52000,0,0,0,0);assert(RL_CONTINUOUS_RECOVERY?(c.fault==0&&c.armed):(c.fault==CAR_TRIAL_SPEED&&!c.armed));
  }
  /* Under-limit sample resets the timer; separate bursts never accumulate. */
  now=100000;begin(&c,&v,now);step(&c,now,0,0,0,0);now+=2000;
  for(unsigned i=0;i<6;i++)step(&c,now+i*2000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0,0);
  step(&c,now+12000,RL_REMOTE_STOP_WHEEL_RAD_S,0,0,0);assert(!c.overspeed_active[0]);
  for(unsigned i=0;i<25;i++){step(&c,now+14000+i*2000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0,0);assert(c.armed);}
  step(&c,now+64000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0,0);assert(RL_CONTINUOUS_RECOVERY?(c.fault==0&&c.armed):c.fault==CAR_TRIAL_SPEED);
  /* Alternating wheels cannot share an overspeed duration. */
  now=100000;begin(&c,&v,now);step(&c,now,0,0,0,0);
  for(unsigned i=1;i<=50;i++){int left=(i/5)%2;step(&c,now+i*2000,left?RL_REMOTE_STOP_WHEEL_RAD_S+1.f:0,left?0:RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0);assert(c.fault==0&&c.armed);}
  /* Stale feedback,NaN and deliberate stop remain immediate; hard tilt uses8ms. */
  now=100000;begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0,0);
  step(&c,now+4000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0,1);assert(c.fault==CAR_WHEEL_STALE&&!c.sent[0]);
  begin(&c,&v,now);step(&c,now,0,0,0,0);for(unsigned i=1;i<=4;i++)step(&c,now+i*2000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,1.16f,0);assert(RL_CONTINUOUS_RECOVERY?(c.fault==0&&c.armed):(c.fault==RL_TILT&&!c.sent[0]));
  begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,NAN,0,0,0);assert(c.fault==CAR_TRIAL_SPEED&&!c.sent[0]);
  begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,RL_REMOTE_STOP_WHEEL_RAD_S+1.f,0,0,0);
  RLCommand stop={.time_us=now+4000};rl_car_command(&c,&stop);
  assert(!c.armed&&!c.overspeed_active[0]&&!c.overspeed_since[0]&&!c.sent[0]);
  step(&c,now+6000,0,0,0,0);assert(c.armed&&!c.overspeed_active[0]);
  /* Entry and old trial gates retain immediate behavior. */
  begin(&c,&v,now);step(&c,now,RL_REMOTE_START_WHEEL_RAD_S+.1f,0,0,0);
  assert(c.fault==CAR_TRIAL_SPEED&&!c.armed);
  v.remote_enabled=0;begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,21,0,0,0);
  assert(c.fault==CAR_TRIAL_SPEED&&!c.armed);
  puts("wheel integration passed: clean/spike output parity; continuous mode keeps inference during high RPM/tilt; stale/NaN/stop,entry/trial preserved");
}
