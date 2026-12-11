#define V55_COLLISION_BACKOFF 1
#pragma once
#ifndef RL_LEARNED_CONTACT
#define RL_LEARNED_CONTACT 0
#endif
#include <math.h>
/* No route/contact labels. A reversal must establish progress in its new direction
 * before a wheel deceleration can be treated as an impact. IMU corroborates it. */
#ifndef V55_COLLISION_BACKOFF
#define V55_COLLISION_BACKOFF 0
#endif
typedef struct {int ticks,hold,events,impact_ticks,terrain_ticks,progress_ticks,last_sign,primed,backoff_phase,backoff_ticks,backoff_ready,impact_memory_ticks,air_evidence_ticks;float direction,yaw,request_average,speed_average,backoff_distance,impact_velocity,contact_progress;} MobilitySupervisor;
static inline int mobility_update(MobilitySupervisor *s,const float *up,const float *gyro,
 const float *wheels,const float *force,float *requested,int freefall,int recovering,float dt,int advance){
 if(advance){
  if(s->terrain_ticks>0)s->terrain_ticks--;
  int low_g=freefall||(force&&force[0]*force[0]+force[1]*force[1]+force[2]*force[2]<49.f);
  s->air_evidence_ticks=low_g?s->air_evidence_ticks+1:0;
  if(recovering||s->air_evidence_ticks>=5)s->terrain_ticks=250;
  s->request_average+=dt/(.15f+dt)*(requested[0]-s->request_average);
 }
 int excluded=freefall||recovering||s->terrain_ticks>0;
 int settled=fabsf(requested[0]-s->request_average)<.04f;
 int direction=requested[0]>=0?1:-1;
 float speed=.03f*((wheels[0]+wheels[1])*.5f+gyro[1]),deceleration=0;
 if(advance){
  float previous=s->speed_average;s->speed_average+=dt/(.01f+dt)*(speed-s->speed_average);deceleration=(s->speed_average-previous)/dt;
  if(direction!=s->last_sign||fabsf(requested[0])<.05f){s->last_sign=direction;s->primed=0;s->progress_ticks=0;s->impact_memory_ticks=0;s->impact_velocity=0;}
  if(direction*speed>.15f&&fabsf(requested[0])>=.15f){if(s->progress_ticks<75)s->progress_ticks++;if(s->progress_ticks>=75)s->primed=1;}
  else if(!s->primed)s->progress_ticks=0;
  int hit=force&&(direction*force[0]<-4.f||force[0]*force[0]+force[1]*force[1]+force[2]*force[2]>144.f);
  if(hit)s->impact_memory_ticks=10;else if(s->impact_memory_ticks>0)s->impact_memory_ticks--;
 }
 float norm=sqrtf(up[0]*up[0]+up[1]*up[1]+up[2]*up[2]);
 float linear=force?force[0]-9.81f*up[0]/fmaxf(norm,1e-6f):0.f;
 if(advance)s->impact_velocity=.8f*s->impact_velocity+fmaxf(0.f,-direction*linear-4.f)*dt;
 if(fabsf(requested[0])<.05f||(s->hold&&requested[0]*s->direction<0)){s->hold=0;s->ticks=0;s->yaw=0;s->backoff_phase=s->backoff_ticks=s->backoff_ready=0;s->backoff_distance=0;}
 if(advance&&s->hold){s->yaw+=(up[0]*gyro[0]+up[1]*gyro[1]+up[2]*gyro[2])*dt;if(fabsf(s->yaw)>=.5f){s->hold=0;s->ticks=0;s->yaw=0;}}
 /* 候选事件包括持续受阻、带 IMU 佐证的急减速，以及纵向占主导的冲击。 */
 if(advance&&!s->hold){
  int blocked=s->primed&&fabsf(requested[0])>=.15f&&fabsf(speed)<.10f&&-direction*up[0]>.466307658f*up[2]&&fabsf(gyro[1])<1.f&&settled&&!excluded;
  s->ticks=blocked?s->ticks+1:0;
  int corroborated=s->impact_memory_ticks>0;
  int impact=s->primed&&corroborated&&settled&&fabsf(requested[0])>=.15f&&direction*deceleration< -20.f&&direction*speed<fabsf(requested[0])-.25f&&!excluded;
  s->impact_ticks=impact?s->impact_ticks+1:0;
  /* Ramp entry combines deceleration with increased vertical support. */
  int hard_impact=s->primed&&settled&&fabsf(requested[0])>=.15f&&!excluded&&force&&direction*linear< -12.f&&-direction*force[0]>1.5f*fabsf(force[2])&&s->impact_velocity>=.05f;
  if(s->ticks>=50||s->impact_ticks>=2||hard_impact){s->hold=1;s->direction=direction;s->yaw=0;s->events++;s->backoff_phase=s->backoff_ticks=s->backoff_ready=0;s->backoff_distance=0;}
 }
#if RL_LEARNED_CONTACT
 if(s->hold){
  if(advance&&!excluded&&up[2]>.85f)s->contact_progress+=fmaxf(0.f,s->direction*speed)*dt;
  if(s->contact_progress+1e-6f>=.12f){s->hold=0;s->ticks=0;s->yaw=0;s->contact_progress=0;}
  return 0; /* context for the learned policy; never veto its forward command */
 }
 s->contact_progress=0;
#endif
 if(s->hold){
  /* 传统碰撞处理先撤销前进请求。满足姿态条件时，短暂向原运动方向的反向退让。 */
  requested[0]=0;
#if V55_COLLISION_BACKOFF
  if(advance){
   if(s->backoff_phase==1&&(excluded||fabsf(up[0])>.363970234f*up[2]||fabsf(gyro[1])>1.5f))s->backoff_phase=2;
   int calm=fabsf(up[0])<.176326981f*up[2]&&fabsf(gyro[1])<.4f&&fabsf(speed)<.15f;
   if(s->backoff_phase==0){s->backoff_ready=calm&&!excluded?s->backoff_ready+1:0;if(s->backoff_ready>=50)s->backoff_phase=1;}
   if(s->backoff_phase==1){s->backoff_ticks++;s->backoff_distance+=fmaxf(0.f,-s->direction*speed)*dt;if(s->backoff_ticks>=300||s->backoff_distance>=.03f)s->backoff_phase=2;}
  }
  if(s->backoff_phase==1&&!excluded)requested[0]=-.15f*s->direction;
#endif
 }
 return s->hold;
}
