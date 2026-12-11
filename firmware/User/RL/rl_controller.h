#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  RL_OK=0, RL_DISARMED, RL_CALIBRATION, RL_INPUT, RL_STALE_SENSOR,
  RL_HEARTBEAT, RL_TIMING, RL_TILT, RL_INFERENCE
} RLFault;
typedef struct {
  float torque_constant_nm_per_a[2]; /* left, right; effective or explicitly provisional bare-shaft gain */
  float current_limit_a[2];
  int motor_sign[2];
  int verified;
} RLCalibration;
/* 推理侧统一使用车体坐标和 SI 单位，两种时间戳来自各自的传感器采样。 */
typedef struct {
  float up_body[3], gyro_rad_s[3], wheel_rad_s[2]; /* left, right */
  float specific_force_m_s2[3]; /* BMI088 raw accelerometer in body frame, including apparent gravity */
  uint32_t imu_time_us, encoder_time_us;
} RLSensors;
typedef struct {
  float raw_action[2];
  float torque_nm[2]; /* filtered candidate torque; never an applied torque */
} RLPolicyDiagnostics;
void rl_reset(void);
/* Separate inference-only entry: no calibration claims and no current conversion. */
int rl_diagnostic_start(void);
int rl_diagnostic_tick(uint32_t now_us, const RLSensors *sensors, const float requested[2],
                       uint32_t command_time_us, RLPolicyDiagnostics *result);
int rl_arm(const RLCalibration *calibration, int sensor_contract_verified);
/* Nominal experiment entry; caller must enforce compiled-zero or bounded trial. */
int rl_arm_nominal(const RLCalibration *calibration);
/* Remote final-model range: generated DS forward/turn limits, metadata stays unverified. */
int rl_arm_nominal_motion(const RLCalibration *calibration);
/* Explicit continuous running profile; keeps finite/freshness/current contracts. */
int rl_arm_continuous_motion(const RLCalibration *calibration);
RLFault rl_fault(void);
/* bit0=freefall,bit1=landing recovery, from original generated state. */
uint32_t rl_policy_phase(void);
void rl_get_policy_diagnostics(RLPolicyDiagnostics *result);
/* Board shadow mode: record the zero current actually sent. */
void rl_record_sent_current(const int16_t current_command[2]);
/* Explicit convention: normalized body-to-world active quaternion [w,x,y,z]. */
int rl_up_from_body_to_world_wxyz(const float quaternion[4], float up_body[3]);
/* ZYX body-to-world Euler convention, angles in radians. Yaw does not affect world up. */
int rl_up_from_zyx_rpy_rad(float roll, float pitch, float up_body[3]);
/* 500 Hz, coherent sensor snapshot. Always writes zero current on failure.
   Output is signed C620 command units, left then right; caller maps CAN IDs.
   A failed/absent task still requires a separate board watchdog. */
int rl_tick(uint32_t now_us, const RLSensors *sensors, const float requested[2],
            uint32_t command_time_us, int16_t current_command[2]);
#ifdef __cplusplus
}
#endif
