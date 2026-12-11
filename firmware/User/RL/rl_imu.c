#include "rl_imu.h"
#include "IMU_updata.h"
#include <string.h>
/* Startup only, before supervision/IWDG/control timing starts. The original driver
 * resets and verifies the chip on each attempt. Never retry/rearm during operation. */
int RLImu_Init(void) {
  uint8_t first_error=0;
  for (uint8_t attempt=1;attempt<=3;attempt++) {
    IMU_Init();
    if(attempt==1)first_error=IMU_data.init_error;
    IMU_data.init_attempts=attempt;IMU_data.init_first_error=first_error;
    if(IMU_data.init_ok)return 1;
    if(IMU_data.update_status!=IMU_STATUS_INIT_DRIVER && IMU_data.update_status!=IMU_STATUS_INIT_SPI)return 0;
  }
  return 0; /* Persistent failure still latches CAR_IMU; no bypass of motor stop. */
}
void RLImu_DataReadyISR(uint16_t pin,uint32_t now) { IMU_DataReadyISR(pin,now); }
/* 从驱动取本次有效的姿态、角速度和比力，再将四元数换算为车体坐标中的世界向上方向。 */
int RLImu_Read(RLSensors *s) {
  if (!s) return 0;
  IMU_Updata();
  if (!IMU_data.feedback_ready || !rl_up_from_body_to_world_wxyz(IMU_data.AHRS.q,s->up_body)) return 0;
  memcpy(s->gyro_rad_s,IMU_data.gyro,sizeof(s->gyro_rad_s));
  memcpy(s->specific_force_m_s2,IMU_data.accel,sizeof(s->specific_force_m_s2));
  s->imu_time_us=IMU_data.feedback_time_us;
  return 1;
}

void RLImu_WriteTelemetry(RLTelemetry *t,uint32_t now) {
  if (!t) return;
  /* Always expose the original published structure, even when this control read failed.
   * These values may be old: flags bit 1, status and age remain authoritative. */
  memcpy(t->gyro,IMU_data.gyro,sizeof(t->gyro));
  memcpy(t->specific_force,IMU_data.accel,sizeof(t->specific_force));
  (void)rl_up_from_body_to_world_wxyz(IMU_data.AHRS.q,t->up);
  t->imu_temp=IMU_data.temp;
  t->imu_age_us=now-IMU_data.feedback_time_us;
  t->imu_status=IMU_data.update_status;
  t->imu_init_error=IMU_data.init_error;
}
