#include "IMU_updata.h"
#include "Stm32_time.h"
#include "rl_config.h"
#include "rl_protocol.h"
#include "BMI088driver.h"
#include "BMI088Middleware.h"
#include "BMI088reg.h"
#include "AHRS.h"
#include "spi.h"
#include "tim.h"
#include "pid.h"
#include <math.h>
#include <string.h>
extern float BMI088_ACCEL_SEN, BMI088_GYRO_SEN;
static volatile uint32_t accel_time,gyro_time,accel_count,gyro_count;
static uint32_t used_accel,used_gyro,last_update;
static int initialized;
/* Legacy heater: TIM3 CH4, ARR=19999, at most 22.5% duty. */
#define IMU_TEMP_TARGET_C 40.0f
#define IMU_HEAT_PWM_MAX 4500U
pid_t IMU_tempure_pid;
static volatile int heater_inhibited=1;
struct IMU_t IMU_data;
struct IMU_t IMU_data_history[10];
unsigned long ulTdleCycleCount;
void IMU_HeatStop(void) {
  heater_inhibited=1;
  __HAL_TIM_SET_COMPARE(&htim3,TIM_CHANNEL_4,0);
}
static void IMU_TempControl(float temp) {
  uint16_t pwm=0;
  if (!isfinite(temp) || temp>=IMU_TEMP_TARGET_C || heater_inhibited) {
    PID_Reset(&IMU_tempure_pid,0,0);
  } else {
    float output=PID_Cal(&IMU_tempure_pid,temp,IMU_TEMP_TARGET_C);
    if (isfinite(output) && output>0)
      pwm=(uint16_t)fminf(output,(float)IMU_HEAT_PWM_MAX);
  }
  /* A heartbeat interrupt must not be undone by a preempted temperature update. */
  uint32_t irq=__get_PRIMASK();__disable_irq();
  __HAL_TIM_SET_COMPARE(&htim3,TIM_CHANNEL_4,heater_inhibited?0:pwm);
  __set_PRIMASK(irq);
}
void IMU_DataReadyISR(uint16_t pin,uint32_t now) {
  if (pin==ACC_INT_Pin) {accel_time=now;accel_count++;}
  if (pin==GYRO_INT_Pin) {gyro_time=now;gyro_count++;}
}
void IMU_Init(void) {
  IMU_HeatStop();
  PID_Set(&IMU_tempure_pid,2000,0.2f,0,0,4500,4400);
  memset(&IMU_data, 0, sizeof(IMU_data));
  memset(IMU_data_history, 0, sizeof(IMU_data_history));
  const float bias[3] = {RL_GYRO_BIAS_X,RL_GYRO_BIAS_Y,RL_GYRO_BIAS_Z};
  memcpy(IMU_data.calibration,bias,sizeof(bias));
  memcpy(IMU_data.cali_end,bias,sizeof(bias));
  IMU_data.update_status=IMU_STATUS_INITIALIZING;
  BMI088_transfer_clear();
  IMU_data.init_error=BMI088_init();
  IMU_data.init_attempts=1;IMU_data.init_first_error=IMU_data.init_error;
  int spi_ok=BMI088_transfer_ok();
  IMU_data.init_ok=IMU_data.init_error==BMI088_NO_ERROR && spi_ok;
  IMU_data.update_status=IMU_data.init_error!=BMI088_NO_ERROR?IMU_STATUS_INIT_DRIVER:
    (!spi_ok?IMU_STATUS_INIT_SPI:IMU_STATUS_WAIT_DRDY);
  if (IMU_data.init_ok) {
    if (HAL_TIM_PWM_Start(&htim3,TIM_CHANNEL_4)==HAL_OK) heater_inhibited=0;
    else {IMU_data.init_ok=0;IMU_data.update_status=IMU_STATUS_HEATER_PWM;}
  }
  initialized=0;used_accel=used_gyro=0;
}
/* Burst transfers preserve the accelerometer's extra SPI dummy byte.
 * BMI088 DS001: https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi088-ds001.pdf */
static int read_regs(int accel,uint8_t reg,uint8_t *out,unsigned n) {
  uint8_t tx[16]={0},rx[16]={0};unsigned offset=accel?2U:1U;
  if (n+offset>sizeof(tx)) return 0;
  tx[0]=reg|0x80U;
  if (accel) BMI088_ACCEL_NS_L();else BMI088_GYRO_NS_L();
  HAL_StatusTypeDef status=HAL_SPI_TransmitReceive(&hspi2,tx,rx,(uint16_t)(n+offset),1);
  if (accel) BMI088_ACCEL_NS_H();else BMI088_GYRO_NS_H();
  if (status!=HAL_OK) return 0;
  memcpy(out,rx+offset,n);return 1;
}
static int16_t le16(const uint8_t *p) {return (int16_t)((uint16_t)p[0]|((uint16_t)p[1]<<8));}
void IMU_Updata(void) {
  /* Every early return before a checked temperature read leaves the heater off. */
  __HAL_TIM_SET_COMPARE(&htim3,TIM_CHANNEL_4,0);
  IMU_data.feedback_ready=0;
  /* Keep the last AHRS result while waiting for data; ready/status describe this call. */
  if (!IMU_data.init_ok) return;
  struct IMU_t next=IMU_data;
  uint32_t irq=__get_PRIMASK();__disable_irq();
  uint32_t ac=accel_count,gc=gyro_count,at=accel_time,gt=gyro_time;
  __set_PRIMASK(irq);
  uint32_t now=Get_SysTime_us();
  if (!ac || !gc) {IMU_data.update_status=IMU_STATUS_WAIT_DRDY;return;}
  if (now-at>RL_SENSOR_TIMEOUT_US || now-gt>RL_SENSOR_TIMEOUT_US) {IMU_data.update_status=IMU_STATUS_STALE_DRDY;return;}
  if (ac==used_accel || gc==used_gyro) {IMU_data.update_status=IMU_STATUS_WAIT_DRDY;return;}
  uint8_t a[6],g[8],t[2],id;
  if (!read_regs(1,BMI088_ACC_CHIP_ID,&id,1) ||
      !read_regs(1,BMI088_ACCEL_XOUT_L,a,6) || !read_regs(0,BMI088_GYRO_CHIP_ID,g,8) ||
      !read_regs(1,BMI088_TEMP_M,t,2)) {IMU_data.update_status=IMU_STATUS_SPI_READ;return;}
  if (id!=BMI088_ACC_CHIP_ID_VALUE || g[0]!=BMI088_GYRO_CHIP_ID_VALUE) {IMU_data.update_status=IMU_STATUS_CHIP_ID;return;}
  float sensor_g[3],sensor_a[3];
  for (unsigned i=0;i<3;i++) {sensor_g[i]=le16(g+2+2*i)*BMI088_GYRO_SEN-next.calibration[i];sensor_a[i]=le16(a+2*i)*BMI088_ACCEL_SEN;}
  rl_sensor_to_body(sensor_g,next.gyro);
  rl_sensor_to_body(sensor_a,next.accel);
  int16_t temp=(int16_t)(((uint16_t)t[0]<<3)|(t[1]>>5));if(temp>1023)temp-=2048;
  next.temp=temp*BMI088_TEMP_FACTOR+BMI088_TEMP_OFFSET;
  /* Temperature regulation is independent of attitude-filter convergence. */
  IMU_TempControl(next.temp);
  float norm=0;
  for (int i=0;i<3;i++) norm+=next.accel[i]*next.accel[i];
  if (!isfinite(norm)) {IMU_data.update_status=IMU_STATUS_ACCEL_NORM;return;}
  if (!initialized) {
    if (norm<64.0f || norm>144.0f) {IMU_data.update_status=IMU_STATUS_ACCEL_NORM;return;}
    AHRS_init(next.AHRS.q,next.accel,next.mag);initialized=1;next.AHRS.err_code=1;
  } else {
    float dt=(now-last_update)*1e-6f;
    if (dt<0.001f || dt>0.006f) {initialized=0;IMU_data.update_status=IMU_STATUS_AHRS_DT;return;}
    next.AHRS.err_code=AHRS_update(next.AHRS.q,dt,next.gyro,next.accel,next.mag);
    IMU_data.AHRS.err_code=next.AHRS.err_code;
    if (!next.AHRS.err_code) {initialized=0;IMU_data.update_status=IMU_STATUS_AHRS_UPDATE;return;}
  }
  float norm2=0;
  for (int i=0;i<4;i++) {if (!isfinite(next.AHRS.q[i])) {initialized=0;IMU_data.update_status=IMU_STATUS_QUATERNION;return;}norm2+=next.AHRS.q[i]*next.AHRS.q[i];}
  if (!isfinite(norm2)||norm2<0.25f||norm2>2.25f) {initialized=0;IMU_data.update_status=IMU_STATUS_QUATERNION;return;}
  get_angle(next.AHRS.q,&next.AHRS.yaw,&next.AHRS.pitch,&next.AHRS.roll);
  if (!isfinite(next.AHRS.yaw)||!isfinite(next.AHRS.pitch)||!isfinite(next.AHRS.roll)) {initialized=0;IMU_data.update_status=IMU_STATUS_EULER;return;}
  float yaw_step=next.AHRS.yaw-IMU_data.AHRS.last_yaw;
  if (yaw_step>3.14159265359f) yaw_step-=6.28318530718f;
  else if (yaw_step< -3.14159265359f) yaw_step+=6.28318530718f;
  next.AHRS.yaw_rad_cnt+=yaw_step;
  next.AHRS.yaw_angle_cnt=next.AHRS.yaw_rad_cnt*57.2957795131f;
  next.AHRS.last_yaw=next.AHRS.yaw;
  used_accel=ac;used_gyro=gc;last_update=now;
  next.feedback_time_us=(now-at>now-gt)?at:gt;
  next.feedback_tick=Get_SysTime_ms();
  next.feedback_count=IMU_data.feedback_count+1;
  next.feedback_ready=1;
  next.update_status=IMU_STATUS_READY;
  IMU_data=next;
  memmove(IMU_data_history+1,IMU_data_history,9*sizeof(IMU_data_history[0]));
  IMU_data_history[0]=IMU_data;
}
