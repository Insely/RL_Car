#include "rl_controller.h"
#include "actor.h"
#include "controller_state.h"
#include <math.h>
#include <string.h>
typedef char RLDimensionCheck[(ACTOR_OBSERVATION_DIM==DS_HISTORY*DS_FRAME) ? 1 : -1];

static DeploymentStateC state;
static RLCalibration calibration;
static RLFault fault=RL_DISARMED;
static uint32_t last_tick;
static int have_tick,diagnostic_mode;
static int trip(RLFault reason) { fault=reason; ds_reset(&state); return 0; }
int rl_up_from_body_to_world_wxyz(const float q[4], float up[3]) {
  if(!up) return 0;
  up[0]=up[1]=up[2]=0;
  if(!q) return 0;
  float norm2=0;
  for(int i=0;i<4;i++) { if(!isfinite(q[i])) return 0; norm2+=q[i]*q[i]; }
  if(!isfinite(norm2) || norm2<1e-12f) return 0;
  float inv=1/sqrtf(norm2),w=q[0]*inv,x=q[1]*inv,y=q[2]*inv,z=q[3]*inv;
  up[0]=2*(x*z-w*y); up[1]=2*(y*z+w*x); up[2]=1-2*(x*x+y*y);
  return 1;
}
int rl_up_from_zyx_rpy_rad(float roll, float pitch, float up[3]) {
  if(!up) return 0;
  up[0]=up[1]=up[2]=0;
  if(!isfinite(roll) || !isfinite(pitch)) return 0;
  up[0]=-sinf(pitch);up[1]=cosf(pitch)*sinf(roll);up[2]=cosf(pitch)*cosf(roll);return 1;
}
void rl_reset(void) { ds_reset(&state); memset(&calibration,0,sizeof(calibration));fault=RL_DISARMED;have_tick=0;diagnostic_mode=0; }
RLFault rl_fault(void) { return fault; }
int rl_arm(const RLCalibration *value, int sensor_contract_verified) {
  rl_reset();
  if(!value || !value->verified || !sensor_contract_verified) return trip(RL_CALIBRATION);
  for(int i=0;i<2;i++) {
    if(!isfinite(value->torque_constant_nm_per_a[i]) || value->torque_constant_nm_per_a[i]<=0 ||
       !isfinite(value->current_limit_a[i]) || value->current_limit_a[i]<=0 || value->current_limit_a[i]>20 ||
       (value->motor_sign[i]!=1 && value->motor_sign[i]!=-1)) return trip(RL_CALIBRATION);
  }
  calibration=*value; fault=RL_OK; return 1;
}
int rl_diagnostic_start(void) {
  rl_reset();diagnostic_mode=1;fault=RL_OK;return 1;
}
/* One observation/history/filter implementation serves both paths. */
static int run_policy(uint32_t now,const RLSensors *s,const float requested[2],uint32_t command_time,
                      float action[2],float sent[2]) {
  if(fault!=RL_OK) return 0;
  if(!s || !requested) return trip(RL_INPUT);
  int32_t imu_age=(int32_t)(now-s->imu_time_us), encoder_age=(int32_t)(now-s->encoder_time_us);
  int32_t command_age=(int32_t)(now-command_time);
  if(imu_age<0 || encoder_age<0 || command_age<0) return trip(RL_INPUT);
  if(imu_age>6000 || encoder_age>6000) return trip(RL_STALE_SENSOR);
  if(command_age>200000) return trip(RL_HEARTBEAT);
  int32_t elapsed=(int32_t)(now-last_tick);
  if(have_tick && (elapsed<=0 || elapsed>6000)) return trip(RL_TIMING);
  float norm2=0;
  for(int i=0;i<3;i++) {
    if(!isfinite(s->up_body[i]) || !isfinite(s->gyro_rad_s[i])) return trip(RL_INPUT);
    norm2+=s->up_body[i]*s->up_body[i];
  }
  if(!isfinite(norm2) || norm2<.25f || norm2>2.25f) return trip(RL_INPUT);
#if DS_ACCELEROMETER
  for(int i=0;i<3;i++) if(!isfinite(s->specific_force_m_s2[i])) return trip(RL_INPUT);
#endif
  if(s->up_body[2]/sqrtf(norm2)<.866025404f) return trip(RL_TILT);
  float command[2], observation[ACTOR_OBSERVATION_DIM];
  const float limits[2]={.25f,.8f};
  for(int i=0;i<2;i++) {
    if(!isfinite(requested[i]) || !isfinite(s->wheel_rad_s[i])) return trip(RL_INPUT);
    command[i]=ds_clip(requested[i],-limits[i],limits[i]);
  }
  if(!ds_control_tick(&state,s->up_body,s->gyro_rad_s,s->wheel_rad_s,command,s->specific_force_m_s2,have_tick,observation) ||
     !actor_predict(observation,action) || !ds_motor_command(&state,action,sent)) return trip(RL_INFERENCE);
  last_tick=now;have_tick=1;return 1;
}
int rl_diagnostic_tick(uint32_t now,const RLSensors *s,const float requested[2],uint32_t command_time,
                       RLPolicyDiagnostics *result) {
  if(!result) return trip(RL_INPUT);
  memset(result,0,sizeof(*result));
  if(!diagnostic_mode) return trip(RL_CALIBRATION);
  float sent[2];
  if(!run_policy(now,s,requested,command_time,result->raw_action,sent)) return 0;
  for(int i=0;i<2;i++) {
    result->torque_nm[i]=sent[i]*ACTOR_TORQUE_SCALE_NM;
    /* The plant received zero: both action history and next filter step start at zero. */
    state.last_command[i]=0;
  }
  return 1;
}
int rl_tick(uint32_t now,const RLSensors *s,const float requested[2],uint32_t command_time,
            int16_t current[2]) {
  if(!current) return trip(RL_INPUT);
  current[0]=current[1]=0;
  if(diagnostic_mode) return trip(RL_CALIBRATION);
  float action[2],sent[2];
  if(!run_policy(now,s,requested,command_time,action,sent)) return 0;
  for(int i=0;i<2;i++) {
    float amps=ds_clip(sent[i]*ACTOR_TORQUE_SCALE_NM/calibration.torque_constant_nm_per_a[i],
                       -calibration.current_limit_a[i],calibration.current_limit_a[i]);
    /* Rounding must not exceed either the verified current limit or actor torque range. */
    float maximum_amps=fminf(calibration.current_limit_a[i],
                            ACTOR_TORQUE_SCALE_NM/calibration.torque_constant_nm_per_a[i]);
    float maximum_units=floorf(maximum_amps*(16384.f/20.f));
    current[i]=(int16_t)lrintf(ds_clip(amps*calibration.motor_sign[i]*(16384.f/20.f),-maximum_units,maximum_units));
    /* Both the observation and output-filter memory track what was actually issued. */
    state.last_command[i]=ds_clip(current[i]*(20.f/16384.f)*calibration.motor_sign[i]*
                                  calibration.torque_constant_nm_per_a[i]/ACTOR_TORQUE_SCALE_NM,-1,1);
  }
  return 1;
}

void rl_record_sent_current(const int16_t current[2]) {
  if (!current || fault!=RL_OK) return;
  for (int i=0;i<2;i++) state.last_command[i]=ds_clip(current[i]*(20.f/16384.f)*calibration.motor_sign[i]*
    calibration.torque_constant_nm_per_a[i]/ACTOR_TORQUE_SCALE_NM,-1,1);
}
