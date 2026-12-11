#pragma once
/* User confirmed: STM32H723VGT6, CAN1, left ID1/right ID2, bare M3508 1:1.
 * Board axes: X right, Y forward, Z up. Body = [sensor Y,-sensor X,sensor Z].
 * Record parameter sources; datasheet-derived Kt below is a nominal estimate, not a measured calibration. */
#define RL_CAN_STARTUP_STABLE_US 100000U
#define RL_CAN_STARTUP_TIMEOUT_US 3000000U
#define RL_LEFT_CAN_ID 1U
#define RL_RIGHT_CAN_ID 2U
/* Release=shadow; TrialRelease=5s; Debug=DT7 remote. */
#ifndef RL_REMOTE_ENABLED
#define RL_REMOTE_ENABLED 0
#endif
#define RL_REMOTE_TIMEOUT_US 100000U
/* 以下三个时间分别用于接收重启、停止档回中保持和传感器连续就绪。 */
#define RL_REMOTE_RX_RETRY_US 50000U
#define RL_REMOTE_STOP_HOLD_US 300000U
#define RL_REMOTE_ENTRY_STABLE_US 50000U
/* 入场门槛用于重新解锁。运行时超速使用单独的原始轮速门槛和确认时间。 */
#define RL_REMOTE_START_WHEEL_RAD_S 2.0f
#define RL_REMOTE_STOP_WHEEL_RAD_S 90.0f /* raw speed;50ms continuous per wheel */
#define RL_REMOTE_OVERSPEED_CONFIRM_US 50000U /* continuous, per wheel; not cumulative */
#define RL_REMOTE_START_UP_Z 0.965925826f /* cos15deg, true attitude */
#define RL_DEFAULT_STOP_UP_Z 0.866025404f /* cos30deg, legacy calibrated/nominal API */
#define RL_REMOTE_STOP_UP_Z 0.422618262f /* cos65deg; running temporal guard is evaluated in rl_tick */
#define RL_REMOTE_MAX_CURRENT_A 8.0f
#define RL_REMOTE_DEADBAND 40
#define RL_REMOTE_FORWARD_SIGN 1
#define RL_REMOTE_TURN_SIGN (-1) /* stick right -> clockwise body yaw */
#define RL_REMOTE_MAX_FORWARD_M_S 1.0f
#define RL_REMOTE_MAX_TURN_RAD_S 1.5f
#define RL_REMOTE_ACCEL_M_S2 1.5f
#define RL_REMOTE_BRAKE_M_S2 2.0f
#define RL_REMOTE_TURN_ACCEL_RAD_S2 6.0f
#ifndef RL_OUTPUT_ENABLED
#define RL_OUTPUT_ENABLED 0
#endif
#define RL_BENCH_ENABLED 0
/* Provisional nominal parameters, NOT a claim of measured calibration. */
#define RL_PROVISIONAL_TEST_ENABLED 1
#define RL_PROVISIONAL_MAX_A 2.0f
#define RL_TRIAL_MAX_US 5000000U
#define RL_TRIAL_START_UP_Z 0.996194698f /* cos5deg */
#define RL_TRIAL_STOP_UP_Z 0.984807753f /* cos10deg */
#define RL_TRIAL_START_WHEEL_RAD_S 1.0f
#define RL_TRIAL_STOP_WHEEL_RAD_S 20.0f
/* Explicit host-requested inference only; CAN currents are forced to zero. */
#define RL_DIAGNOSTIC_ENABLED 1
#define RL_TELEMETRY_DIVIDER 2U /* 250 Hz logs, 500 Hz policy/control */
#define RL_BENCH_MAX_PULSE_US 100000U
#define RL_CALIBRATION_VERIFIED 0
#define RL_SENSOR_CONTRACT_VERIFIED 0
#define RL_TIMING_VERIFIED 0
#define RL_VEHICLE_VERIFIED 0
/* Nominal bare-shaft estimate: P19 Kt0.3 / (3591/187), eta_gear assumed1.
 * Current-definition/gear-loss uncertainty is unmeasured; VERIFIED stays0. */
#define RL_LEFT_KT_NM_A 0.015622389307f
#define RL_RIGHT_KT_NM_A 0.015622389307f
/* Initial probe command caps, not measured continuous operating limits. */
#define RL_LEFT_CURRENT_LIMIT_A 2.0f
#define RL_RIGHT_CURRENT_LIMIT_A 2.0f
/* User observed forward rolling: left raw RPM < 0, right raw RPM > 0. */
#define RL_LEFT_WHEEL_FEEDBACK_SIGN (-1)
#define RL_RIGHT_WHEEL_FEEDBACK_SIGN 1
/* Bench +/-2A direction confirmed: left positive=backward, right positive=forward. */
#define RL_LEFT_MOTOR_SIGN (-1)
#define RL_RIGHT_MOTOR_SIGN 1
/* Initial gyro bias from two static logs, original sensor axes, rad/s.
 * User accepted preliminary values; thermal stability/residual retest pending. */
#define RL_GYRO_BIAS_X 0.002377891564f
#define RL_GYRO_BIAS_Y 0.002852305147f
#define RL_GYRO_BIAS_Z 0.004815688494f
#define RL_MOTOR_MAX_TEMP_C 70U /* conservative initial stop threshold */
#define RL_SENSOR_TIMEOUT_US 6000U
#define RL_COMMAND_TIMEOUT_US 200000U
#define RL_CONTROL_PERIOD_US 2000U
#define RL_MAX_CONTROL_EXEC_US 1800U

/* Guarded recovery permits brief tilt while latching on confirmed loss of control. */
#define RL_CONTINUOUS_RECOVERY 0

#ifndef RL_LEARNED_CONTACT
#define RL_LEARNED_CONTACT 0
#endif
