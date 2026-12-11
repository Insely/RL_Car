#pragma once
#include "rl_controller.h"
#include "rl_protocol.h"
typedef enum {
  CAR_NONE=0, CAR_WAIT=100, CAR_SELFTEST, CAR_IMU, CAR_CAN, CAR_WHEEL_STALE,
  CAR_TEMPERATURE, CAR_COMMAND, CAR_OVERRUN, CAR_RX_OVERFLOW, CAR_CONFIG, CAR_BENCH_DONE, CAR_UART, CAR_TRIAL_DONE, CAR_TRIAL_SPEED, CAR_REMOTE_LOST
} RLCarFault;
typedef struct {
  RLCalibration calibration;
  int sensor_verified, output_enabled, timing_verified, vehicle_verified, bench_enabled, diagnostic_enabled, provisional_enabled, remote_enabled;
} RLCarConfig;
typedef struct {
  RLCarConfig config;
  RLCommand command;
  /* arm_pending 表示已收到使能边沿，尚待本拍传感器和配置校验。 */
  int selftest_ok, armed, saw_disarm, previous_arm, arm_pending;
  uint32_t fault, bench_start;
  int bench_active,diagnostic_active,provisional_active;
  uint32_t provisional_start;
  uint32_t inference_count;
  /* Runtime remote spike quarantine: raw feedback stays in the original structs/log. */
  uint32_t overspeed_since[2],overspeed_episodes[2];
  uint8_t overspeed_active[2];
  uint8_t wheel_glitch_samples[2];
  float last_safe_wheel[2],wheel_for_policy[2];
  RLPolicyDiagnostics diagnostic;
  /* 两组值都使用 C620 指令单位。predicted 供诊断，sent 供最后的输出检查。 */
  int16_t predicted[2], sent[2];
} RLCar;
void rl_car_init(RLCar *car, const RLCarConfig *config, int selftest_ok);
void rl_car_command(RLCar *car, const RLCommand *command);
void rl_car_trip(RLCar *car, uint32_t fault);
uint32_t rl_car_remote_entry_fault(uint32_t now, const RLSensors *sensors,
                                   const uint32_t wheel_time_us[2], const uint8_t temperature[2]);
void rl_car_step(RLCar *car, uint32_t now_us, const RLSensors *sensors,
                 const uint32_t wheel_time_us[2], const uint8_t temperature[2]);
/* Last output boundary: diagnostic requests and disabled output always yield zeros. */
void rl_car_output_currents(const RLCar *car, const int16_t requested[2], int16_t output[2]);
