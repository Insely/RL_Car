#pragma once
#include <math.h>
#ifndef RL_REMOTE_STOP_UP_Z
#define RL_REMOTE_STOP_UP_Z .422618262f
#endif
/* Motion profile:45deg per-axis dwell;65deg total tilt must persist8ms.
 * In the40..45deg band elapsed excess decays, preventing isolated peaks from
 * accumulating indefinitely. Reset this state on every disarm/re-arm. */
typedef struct {float pitch_s,roll_s,hard_s,spin_s;} RLAttitudeGuard;
static inline int rl_attitude_failed(RLAttitudeGuard *g,const float up[3],const float gyro[3],float norm,float dt){
 float x=fabsf(up[0]),y=fabsf(up[1]),z=up[2];
 g->hard_s=z<=RL_REMOTE_STOP_UP_Z*norm?g->hard_s+dt:0.f;
 if(g->hard_s+1e-7f>=.008f)return 1;
 /* Project rotation onto world up. A normal commanded turn is at most
  * 1.5 rad/s. Confirm sustained, tilted rotation before cutting output. */
 float vertical_rate=up[0]*gyro[0]+up[1]*gyro[1]+z*gyro[2];
 int tilted_spin=z<.848048096f*norm && fabsf(vertical_rate)>4.5f*norm; /* 32deg */
 g->spin_s=tilted_spin?g->spin_s+dt:0.f;
 if(g->spin_s+1e-7f>=.032f)return 1;
 if(x>z)g->pitch_s+=dt;
 else g->pitch_s=x<.839099631f*z?0.f:fmaxf(0.f,g->pitch_s-dt);
 if(y>z)g->roll_s+=dt;
 else g->roll_s=y<.839099631f*z?0.f:fmaxf(0.f,g->roll_s-dt);
 /* 由俯仰方向和角速度判断车体是否已朝直立回转，回正时给俯仰确认留出更多时间。 */
 float hold=up[0]*gyro[1]>.02f*norm?.40f:.22f;
 return g->pitch_s+1e-7f>=hold||g->roll_s+1e-7f>=.10f;
}
