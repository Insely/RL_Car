#include "../User/RL/rl_controller.c"
#include "rl_car.h"
#include <assert.h>
#include <stdio.h>
static void step(RLCar*c,uint32_t now,float v,float wheel,float pitch,int stale){
 RLCommand cmd={.flags=3,.time_us=now,.forward=v};rl_car_command(c,&cmd);
 RLSensors s={.up_body={-sinf(pitch),0,cosf(pitch)},.wheel_rad_s={wheel,wheel},.imu_time_us=now-(stale?7000U:0),.encoder_time_us=now};
 for(int i=0;i<3;i++)s.specific_force_m_s2[i]=9.81f*s.up_body[i];
 uint32_t ts[2]={now,now};uint8_t temp[2]={25,25};rl_car_step(c,now,&s,ts,temp);
}
int main(void){
 RLCar c;RLCarConfig cfg={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},.current_limit_a={8,8},.motor_sign={-1,1}},.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};
 rl_car_init(&c,&cfg,1);RLCommand stop={0};rl_car_command(&c,&stop);uint32_t now=100000;
 step(&c,now,0,0,0,0);assert(c.armed);
 for(int i=0;i<400;i++){now+=2000;step(&c,now,.6f,20,0,0);assert(c.armed&&!mobility.hold);}
 for(int i=0;i<80;i++){now+=2000;step(&c,now,.6f,0,.50f,0);assert(c.armed);}
 assert(mobility.hold&&mobility.events&&c.fault==0);
 #if RL_LEARNED_CONTACT
 assert(state.requested[0]>.5f&&state.filtered[0]>.5f);
#else
 assert(state.requested[0]==0&&state.filtered[0]==0&&fabsf(state.velocity_integral)<.001f);
#endif
 now+=2000;step(&c,now,-.2f,0,.1f,0);assert(c.armed&&!mobility.hold&&state.requested[0]<0);
 for(int i=0;i<400;i++){now+=2000;step(&c,now,.6f,20,0,0);assert(c.armed&&!mobility.hold);}
 for(int i=0;i<80;i++){now+=2000;step(&c,now,.6f,0,.50f,0);assert(c.armed);}
 assert(mobility.hold);
 unsigned backing=0;
 for(int i=0;i<400;i++){now+=2000;step(&c,now,.6f,0,.1f,0);assert(c.armed&&mobility.hold);backing+=state.requested[0]<-.1f;}
 #if RL_LEARNED_CONTACT
 assert(backing==0&&mobility.backoff_phase==0&&state.requested[0]>.5f);
#else
 assert(backing>0&&backing<=300&&mobility.backoff_phase==2&&state.requested[0]==0);
#endif
 now+=2000;step(&c,now,.6f,0,.50f,1);
 assert(c.fault==RL_STALE_SENSOR&&!c.armed&&!c.sent[0]&&!c.sent[1]);
 puts("mobility integration passed: contact keeps armed,versioned contact memory/command behavior,reverse release,stale latches zero");
}
