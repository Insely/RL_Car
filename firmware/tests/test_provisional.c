#include "rl_car.h"
#include "rl_config.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static RLCarConfig cfg(int powered){
 RLCarConfig c={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},.current_limit_a={2,2},.motor_sign={-1,1},.verified=0},.output_enabled=powered,.provisional_enabled=1,.diagnostic_enabled=1};return c;
}
static RLSensors sensor(uint32_t now,float deg){float a=deg*.01745329252f;RLSensors s={.up_body={-sinf(a),0,cosf(a)},.specific_force_m_s2={0,0,9.81f},.imu_time_us=now,.encoder_time_us=now};return s;}
static void begin(RLCar *c,RLCarConfig *v,uint32_t now){rl_car_init(c,v,1);RLCommand cmd={.time_us=now};rl_car_command(c,&cmd);cmd.flags=3;rl_car_command(c,&cmd);}
static void step(RLCar *c,uint32_t now,float deg,float speed){RLCommand cmd={.flags=3,.time_us=now};rl_car_command(c,&cmd);RLSensors s=sensor(now,deg);s.wheel_rad_s[0]=speed;uint32_t time[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(c,now,&s,time,temp);}
int main(void){
 RLCar c;RLCarConfig v=cfg(0);uint32_t now=100000;
 /* Compare the complete nominal zero-output path to a software-approved reference. */
 int16_t expected[300][2];RLCalibration accepted=v.calibration;accepted.verified=1;assert(rl_arm(&accepted,1));
 for(int i=0;i<300;i++){uint32_t t=now+i*2000;RLSensors s=sensor(t,1.5f*sinf(i*.03f));float request[2]={0,0};assert(rl_tick(t,&s,request,t,expected[i]));int16_t zero[2]={0,0};rl_record_sent_current(zero);}
 begin(&c,&v,now);
 for(int i=0;i<300;i++){step(&c,now+i*2000,1.5f*sinf(i*.03f),0);assert(c.fault==0&&c.provisional_active&&c.armed);assert(c.predicted[0]==expected[i][0]&&c.predicted[1]==expected[i][1]);assert(!c.sent[0]&&!c.sent[1]);assert(!c.config.calibration.verified&&!c.config.sensor_verified);int16_t forced[2]={1600,-1600},out[2];rl_car_output_currents(&c,forced,out);assert(!out[0]&&!out[1]);}
 assert(c.inference_count==300);
 /* The firmware deadline uses wrap-safe time and cannot repeat under continued ARM. */
 v=cfg(1);now=0xffff0000U;begin(&c,&v,now);
 for(unsigned i=0;i<=2600;i++){step(&c,now+i*2000,0,0);if(i<2500){assert(c.fault==0&&c.armed);assert(abs(c.sent[0])<=1638&&abs(c.sent[1])<=1638);}else{assert(c.fault==CAR_TRIAL_DONE&&!c.armed&&!c.sent[0]&&!c.sent[1]);}}
 now=100000;begin(&c,&v,now);step(&c,now,6,0);assert(c.fault==RL_TILT&&!c.sent[0]);
 begin(&c,&v,now);step(&c,now,0,1.1f);assert(c.fault==CAR_TRIAL_SPEED);
 begin(&c,&v,now);step(&c,now,0,0);step(&c,now+2000,11,0);assert(c.fault==RL_TILT&&!c.sent[0]);
 begin(&c,&v,now);step(&c,now,0,0);step(&c,now+2000,0,20.1f);assert(c.fault==CAR_TRIAL_SPEED&&!c.sent[0]);
 begin(&c,&v,now);RLCommand move={.flags=3,.time_us=now,.forward=.01f};rl_car_command(&c,&move);RLSensors s=sensor(now,0);uint32_t times[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(&c,now,&s,times,temp);assert(c.fault==CAR_COMMAND);
 v.calibration.current_limit_a[0]=2.1f;begin(&c,&v,now);step(&c,now,0,0);assert(c.fault==CAR_CONFIG);v=cfg(1);
 begin(&c,&v,now);step(&c,now,0,0);s=sensor(now+2000,0);s.gyro_rad_s[0]=NAN;times[0]=times[1]=now+2000;rl_car_step(&c,now+2000,&s,times,temp);assert(c.fault==RL_INPUT&&!c.sent[0]);
 begin(&c,&v,now);step(&c,now,0,0);int16_t bad[2]={1639,0},out[2];rl_car_output_currents(&c,bad,out);assert(!out[0]&&!out[1]);
 RLCommand disarm={.time_us=now};rl_car_command(&c,&disarm);rl_car_output_currents(&c,bad,out);assert(!out[0]&&!out[1]);
 begin(&c,&v,now);step(&c,now,0,0);s=sensor(now+210001,0);times[0]=times[1]=now+210001;
 rl_car_step(&c,now+210001,&s,times,temp);assert(c.fault==CAR_COMMAND&&!c.sent[0]&&!c.sent[1]);
 v=cfg(0);v.calibration.torque_constant_nm_per_a[0]=NAN;begin(&c,&v,now);step(&c,now,0,0);assert(c.fault==RL_CALIBRATION&&!c.armed);
 puts("provisional tests passed: full shadow equals reference, metadata honest,5s wrap/stop/no repeat,2A limit,entry5deg/1rad,stop10deg/20rad,NaN/motion/final boundary");
}
