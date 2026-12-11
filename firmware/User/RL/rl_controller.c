#include "rl_controller.h"
#include "rl_config.h"
#include "rl_attitude_guard.h"
#include "mobility_supervisor.h"
#include "rl_fast_math.h"
#include "rl_motion_dense.h"
#define ACTOR_MOTION_DENSE0 rl_motion_dense0
#define ACTOR_MOTION_TANHF rl_fast_tanhf
#include "actor.h"
#include "controller_state.h"
#include <math.h>
#include <stddef.h>
#include <string.h>
typedef char RLDimensionCheck[(ACTOR_OBSERVATION_DIM==DS_HISTORY*DS_FRAME) ? 1 : -1];

/* 策略状态包含传感器历史、指令滤波和上拍实际电流。由单个控制任务顺序更新。 */
static DeploymentStateC state;
static RLCalibration calibration;
static RLPolicyDiagnostics last_policy_diagnostics;
static RLFault fault=RL_DISARMED;
static float command_limits[2]={.25f,.8f};
static float minimum_up_z=RL_DEFAULT_STOP_UP_Z;
static uint32_t last_tick;
static int have_tick,diagnostic_mode,motion_attitude;
static RLAttitudeGuard attitude_guard;
static MobilitySupervisor mobility;
/* ds_update_with_acceleration fills EVERY history frame whenever initialized==0.
 * Stop/reset only needs to clear metadata and action/filter memory. Avoid repeatedly
 * zeroing 8 KiB of history for a burst of DISARM packets in one 2 ms cycle. */
_Static_assert(offsetof(DeploymentStateC,frames)+sizeof(state.frames)==sizeof(state),
               "history must be the last member for bounded state reset");
static void reset_state(void) { memset(&state,0,offsetof(DeploymentStateC,frames)); }
static int trip(RLFault reason) { memset(&last_policy_diagnostics,0,sizeof(last_policy_diagnostics));fault=reason; reset_state(); return 0; }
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
void rl_reset(void) { memset(&last_policy_diagnostics,0,sizeof(last_policy_diagnostics));command_limits[0]=.25f;command_limits[1]=.8f;minimum_up_z=RL_DEFAULT_STOP_UP_Z;reset_state(); memset(&calibration,0,sizeof(calibration));fault=RL_DISARMED;have_tick=0;diagnostic_mode=0;motion_attitude=0;memset(&attitude_guard,0,sizeof(attitude_guard));memset(&mobility,0,sizeof(mobility)); }
RLFault rl_fault(void) { return fault; }
uint32_t rl_policy_phase(void) {return (state.freefall?1U:0U)|(state.recovery_ticks>0?2U:0U);}
void rl_get_policy_diagnostics(RLPolicyDiagnostics *result) {if(result)*result=last_policy_diagnostics;}
static int configure_calibration(const RLCalibration *value) {
  if(!value)return trip(RL_CALIBRATION);
  for(int i=0;i<2;i++) {
    if(!isfinite(value->torque_constant_nm_per_a[i]) || value->torque_constant_nm_per_a[i]<=0 ||
       !isfinite(value->current_limit_a[i]) || value->current_limit_a[i]<=0 || value->current_limit_a[i]>20 ||
       (value->motor_sign[i]!=1 && value->motor_sign[i]!=-1)) return trip(RL_CALIBRATION);
  }
  calibration=*value; fault=RL_OK; return 1;
}
int rl_arm(const RLCalibration *value, int sensor_contract_verified) {
  rl_reset();
  if(!value || !value->verified || !sensor_contract_verified)return trip(RL_CALIBRATION);
  return configure_calibration(value);
}
/* Numeric-only entry for explicitly bounded provisional profiles. Keeps verified0
 * in both controller calibration and public metadata; never used by production arm. */
int rl_arm_nominal(const RLCalibration *value) {
  rl_reset();return configure_calibration(value);
}
int rl_arm_nominal_motion(const RLCalibration *value) {
  if(!rl_arm_nominal(value))return 0;
  command_limits[0]=DS_FORWARD_LIMIT;command_limits[1]=DS_TURN_LIMIT;minimum_up_z=RL_REMOTE_STOP_UP_Z;motion_attitude=1;return 1;
}
int rl_arm_continuous_motion(const RLCalibration *value) {
  if(!rl_arm_nominal_motion(value))return 0;
  motion_attitude=2;
  return 1;
}
int rl_diagnostic_start(void) {
  rl_reset();command_limits[0]=DS_FORWARD_LIMIT;command_limits[1]=DS_TURN_LIMIT;
  minimum_up_z=RL_REMOTE_STOP_UP_Z; /* Same motion-model attitude envelope, always zero output. */
  diagnostic_mode=1;motion_attitude=1;fault=RL_OK;return 1;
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
  if(motion_attitude==2) {
    /* Continue valid-sensor inference through every supported attitude. */
  } else if(motion_attitude) {
    float dt=have_tick?elapsed*1e-6f:.002f;
    if(rl_attitude_failed(&attitude_guard,s->up_body,s->gyro_rad_s,sqrtf(norm2),dt)) return trip(RL_TILT);
  } else if(s->up_body[2]/sqrtf(norm2)<minimum_up_z) return trip(RL_TILT);
  float command[2], observation[ACTOR_OBSERVATION_DIM];

  for(int i=0;i<2;i++) {
    if(!isfinite(requested[i]) || !isfinite(s->wheel_rad_s[i])) return trip(RL_INPUT);
    command[i]=ds_clip(requested[i],-command_limits[i],command_limits[i]);
  }
  /* 先用上一拍的指令推进观测历史，再将本拍指令写入即将推理的最新帧。 */
  if(have_tick) {
    float previous[2]={state.requested[0],state.requested[1]};
    if(!ds_update_with_acceleration(&state,s->up_body,s->gyro_rad_s,s->wheel_rad_s,previous,s->specific_force_m_s2,1,observation))return trip(RL_INFERENCE);
  }
  /* 按 IMU 安装偏移扣除角加速度和向心项，减小车身转动对碰撞判定的影响。 */
  float collision_force[3],r[3]={DS_IMU_OFFSET_X,DS_IMU_OFFSET_Y,DS_IMU_OFFSET_Z};
  float wr=0,ww=0;
  for(int i=0;i<3;i++){wr+=s->gyro_rad_s[i]*r[i];ww+=s->gyro_rad_s[i]*s->gyro_rad_s[i];}
  for(int i=0;i<3;i++){
    int j=(i+1)%3,k=(i+2)%3;
    float rotational=state.angular_acceleration[j]*r[k]-state.angular_acceleration[k]*r[j]+s->gyro_rad_s[i]*wr-r[i]*ww;
    collision_force[i]=s->specific_force_m_s2[i]-rotational;
    if(!isfinite(collision_force[i]))return trip(RL_INPUT);
  }
  int previously_holding=mobility.hold,previous_events=mobility.events;
  int holding=motion_attitude?mobility_update(&mobility,s->up_body,s->gyro_rad_s,s->wheel_rad_s,collision_force,command,
      state.freefall,state.recovery_ticks>0,.002f,have_tick):0;
#if RL_LEARNED_CONTACT
  (void)holding;(void)previously_holding;
  if(mobility.events!=previous_events)state.velocity_integral=state.velocity_integral_correction=0;
  if(have_tick&&mobility.hold&&fabsf(mobility.speed_average)<.05f){state.velocity_integral*=.996007989f;state.velocity_integral_correction*=.996007989f;}
#else
  (void)previous_events;
  if(holding && !previously_holding) {
    state.filtered[0]=state.filtered_correction[0]=0;
    state.velocity_integral=state.velocity_integral_correction=0;
    state.integral_reference=state.reference_correction=0;
  }
#endif
  if(!ds_control_tick(&state,s->up_body,s->gyro_rad_s,s->wheel_rad_s,command,s->specific_force_m_s2,0,observation)) return trip(RL_INFERENCE);
#if RL_LEARNED_CONTACT
  if(mobility.hold&&fabsf(command[0])>=.05f)observation[ACTOR_OBSERVATION_DIM-23+15]=1.f;
#endif
  /* 记录上拍实际电流对应的归一化输出，作为地面大倾角下的限幅起点。 */
  float prior[2]={state.last_command[0],state.last_command[1]};
  if(!actor_predict(observation,action) || !ds_motor_command(&state,action,sent)) return trip(RL_INFERENCE);
  /* Keep the direction of the requested two-wheel torque change. Only limit
   * sharp grounded changes at appreciable tilt, using last applied current. */
  if(motion_attitude==1 && !diagnostic_mode && !state.freefall && !state.recovery_ticks) {
    float up=s->up_body[2]/sqrtf(norm2);
    float blend=ds_clip((.978147601f-up)/(.978147601f-.951056516f),0.f,1.f);
    if(blend>0.f) {
      float ratio=1.f;
      for(unsigned i=0;i<2;i++) {
        float delta=fabsf(sent[i]-prior[i]);
        float limit=1.400f*calibration.torque_constant_nm_per_a[i]/ACTOR_TORQUE_SCALE_NM;
        float permitted=2.f+blend*(limit-2.f);
        if(delta>permitted)ratio=fminf(ratio,permitted/delta);
      }
      /* 对两轮使用相同缩放比例，保持策略给出的电流变化方向。 */
      if(ratio<1.f)for(unsigned i=0;i<2;i++)
        state.last_command[i]=sent[i]=prior[i]+ratio*(sent[i]-prior[i]);
    }
  }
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
    last_policy_diagnostics.raw_action[i]=action[i];
    last_policy_diagnostics.torque_nm[i]=sent[i]*ACTOR_TORQUE_SCALE_NM;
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
