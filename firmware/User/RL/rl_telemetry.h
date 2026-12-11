#pragma once
#include <stddef.h>
#include <stdint.h>
/* RLT2: the first 140 bytes retain RLT1 offsets; extension precedes a new CRC. */
typedef struct {
  char magic[4];
  uint32_t sequence,time_us,fault,flags,loop_us,max_loop_us,period_us,stack_words;
  uint32_t imu_age_us,left_age_us,right_age_us,log_dropped;
  float up[3],gyro[3],specific_force[3],wheel_rad_s[2],requested[2],imu_temp,selftest_error;
  /* predicted 为控制器预测指令，sent 为板级发送路径记录值。RPM 和电流反馈保留原始单位。 */
  int16_t predicted[2],sent[2],rpm[2],feedback_current_raw[2];
  uint8_t temperature[2],imu_status,imu_init_error;
  uint32_t rx_count[2];
  float raw_action[2],policy_torque_nm[2];
  /* policy_us 统计车辆控制调用时间。完整循环耗时包含发布日志快照的开销。 */
  uint32_t policy_us,inference_count,previous_complete_loop_us,max_complete_loop_us,crc;
} RLTelemetry;
_Static_assert(sizeof(RLTelemetry)==176,"telemetry wire size");
_Static_assert(offsetof(RLTelemetry,imu_status)==130,"IMU diagnostic wire offset");
_Static_assert(offsetof(RLTelemetry,crc)==172,"telemetry CRC offset");
