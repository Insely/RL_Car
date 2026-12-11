#include "rl_car.h"
#include "rl_config.h"
#include "rl_wheel_measurement.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static RLCarConfig config(void){
 RLCarConfig v={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},.current_limit_a={8,8},.motor_sign={-1,1}},.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};return v;
}
static void begin(RLCar*c,RLCarConfig*v,uint32_t now){rl_car_init(c,v,1);RLCommand stop={.time_us=now};rl_car_command(c,&stop);}
static void step(RLCar*c,uint32_t now,float left,float right,float angle,int stale){
 RLCommand cmd={.flags=3,.time_us=now};rl_car_command(c,&cmd);
 RLSensors s={.up_body={-sinf(angle),0,cosf(angle)},.specific_force_m_s2={0,0,9.81f},.wheel_rad_s={left,right},.imu_time_us=now,.encoder_time_us=now};
 uint32_t times[2]={now-(stale?7000:0),now};uint8_t temp[2]={25,25};rl_car_step(c,now,&s,times,temp);
 for(int i=0;i<2;i++)assert(abs(c->sent[i])<=(int)floorf(RL_REMOTE_MAX_CURRENT_A*16384.f/20.f));
}
int main(void){
 float accepted=.2f;uint8_t pending=0;
 assert(rl_wheel_measurement(&accepted,&pending,66.f)==.2f);
 assert(rl_wheel_measurement(&accepted,&pending,66.f)==.2f);
 assert(rl_wheel_measurement(&accepted,&pending,.2f)==.2f&&pending==0);
 for(int i=0;i<2;i++)assert(rl_wheel_measurement(&accepted,&pending,66.f)==.2f);
 assert(rl_wheel_measurement(&accepted,&pending,66.f)==66.f&&pending==0);
 assert(rl_wheel_measurement(&accepted,&pending,67.f)==67.f);
 accepted=0;pending=0;for(int i=1;i<=9;i++)assert(rl_wheel_measurement(&accepted,&pending,i*10.f)==i*10.f);
 RLCar c;RLCarConfig v=config();uint32_t now=100000;int16_t expected[120][2];begin(&c,&v,now);
 for(unsigned i=0;i<120;i++){step(&c,now+i*2000,.2f,.1f,0,0);assert(c.armed);expected[i][0]=c.sent[0];expected[i][1]=c.sent[1];}
 begin(&c,&v,now);
 for(unsigned i=0;i<120;i++){
  float left=(i==40||i==41)?-66.49409866f:.2f;float right=(i==70||i==71)?66.49409866f:.1f;
  step(&c,now+i*2000,left,right,0,0);assert(c.armed&&!c.fault);
  assert(c.wheel_for_policy[0]==.2f&&c.wheel_for_policy[1]==.1f);
  assert(c.sent[0]==expected[i][0]&&c.sent[1]==expected[i][1]);
 }
 begin(&c,&v,now);step(&c,now,0,0,0,0);
 for(unsigned i=1;i<=80;i++){step(&c,now+i*2000,66,0,0,0);assert(c.armed);if(i>=3)assert(c.wheel_for_policy[0]==66);}
 for(unsigned wheel=0;wheel<2;wheel++)for(int sign=-1;sign<=1;sign+=2){
  now=0xffffe000U;begin(&c,&v,now);step(&c,now,0,0,0,0);now+=2000;
  for(unsigned i=0;i<=25;i++){
   float raw=sign*(RL_REMOTE_STOP_WHEEL_RAD_S+1);step(&c,now+i*2000,wheel?0:raw,wheel?raw:0,0,0);
   if(RL_CONTINUOUS_RECOVERY)assert(c.armed&&!c.fault&&!c.overspeed_active[wheel]);
   else if(i<25)assert(c.armed&&!c.fault&&c.overspeed_active[wheel]);
   else assert(!c.armed&&c.fault==CAR_TRIAL_SPEED&&!c.sent[0]&&!c.sent[1]);
  }
 }
 now=100000;begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,66,0,0,0);assert(c.wheel_glitch_samples[0]==1);
 step(&c,now+4000,66,0,0,1);assert(c.fault==CAR_WHEEL_STALE&&!c.armed&&!c.sent[0]);
 begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,NAN,0,0,0);assert(c.fault==CAR_TRIAL_SPEED&&!c.armed);
 begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,66,0,0,0);RLCommand stop={.time_us=now+4000};rl_car_command(&c,&stop);
 assert(!c.armed&&!c.wheel_glitch_samples[0]&&!c.overspeed_active[0]&&!c.sent[0]);
 begin(&c,&v,now);step(&c,now,0,0,0,0);step(&c,now+2000,0,0,1.16f,0);assert(c.armed);step(&c,now+4000,0,0,0,0);assert(c.armed);
 begin(&c,&v,now);step(&c,now,0,0,0,0);for(unsigned i=1;i<=4;i++)step(&c,now+i*2000,0,0,1.16f,0);assert(RL_CONTINUOUS_RECOVERY?(c.armed&&!c.fault):(!c.armed&&c.fault==RL_TILT&&!c.sent[0]));
 puts("wheel tests passed: recorded spike output parity; real motion admitted; continuous high-speed/tilt recovery; timestamp wrap; stale/NaN/deadman");
}
