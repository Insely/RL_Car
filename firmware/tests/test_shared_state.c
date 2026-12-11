/* Tests real motor/IMU driver code with mocked SPI and AHRS dependencies.
 * This tests storage, units, data freshness and the RL adapter, not real sensor/AHRS behavior. */
#include "motor.h"
#include "IMU_updata.h"
#include "rl_imu.h"
#include "rl_config.h"
#include "rl_protocol.h"
#include "BMI088driver.h"
#include "BMI088reg.h"
#include "AHRS.h"
#include "spi.h"
#include "tim.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
FDCAN_HandleTypeDef hfdcan1,hfdcan2,hfdcan3;
SPI_HandleTypeDef hspi2;
TIM_HandleTypeDef htim3;
float BMI088_ACCEL_SEN=.001f,BMI088_GYRO_SEN=.001f; /* synthetic software-test scales */
static uint32_t now_us;
static int selected_accel,spi_fail,wrong_chip,ahrs_fail,invalid_q,init_fail,init_spi_fail,pwm_fail;
static int16_t raw_temperature=16;
static int init_transient,init_calls;
static int16_t raw_accel[3]={1000,2000,10000},raw_gyro[3]={100,200,300};
uint32_t Get_SysTime_us(void) {return now_us;}
uint32_t Get_SysTime_ms(void) {return now_us/1000;}
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *h,uint32_t channel) {
  assert(h==&htim3&&channel==TIM_CHANNEL_4&&htim3.CCR4==0);
  return pwm_fail?HAL_ERROR:HAL_OK;
}
void BMI088_transfer_clear(void) {}
int BMI088_transfer_ok(void) {return !init_spi_fail;}
uint8_t BMI088_init(void) {
  init_calls++;
  if(init_transient>0){init_transient--;return BMI088_INT1_IO_CTRL_ERROR;}
  return init_fail?BMI088_NO_SENSOR:BMI088_NO_ERROR;
}
void BMI088_ACCEL_NS_L(void) {selected_accel=1;}
void BMI088_ACCEL_NS_H(void) {}
void BMI088_GYRO_NS_L(void) {selected_accel=0;}
void BMI088_GYRO_NS_H(void) {}
static void le16(uint8_t *p,int16_t value) {p[0]=(uint8_t)value;p[1]=(uint8_t)((uint16_t)value>>8);}
HAL_StatusTypeDef HAL_SPI_TransmitReceive(SPI_HandleTypeDef *h,const uint8_t *tx,uint8_t *rx,uint16_t size,uint32_t timeout) {
  assert(h==&hspi2&&timeout==1);if(spi_fail)return HAL_ERROR;
  memset(rx,0,size);unsigned offset=selected_accel?2:1;uint8_t reg=tx[0]&0x7f;uint8_t *data=rx+offset;
  if(selected_accel&&reg==BMI088_ACC_CHIP_ID) {assert(size==3);data[0]=wrong_chip?0:BMI088_ACC_CHIP_ID_VALUE;}
  else if(selected_accel&&reg==BMI088_ACCEL_XOUT_L) {assert(size==8);for(int i=0;i<3;i++)le16(data+2*i,raw_accel[i]);}
  else if(!selected_accel&&reg==BMI088_GYRO_CHIP_ID) {assert(size==9);data[0]=wrong_chip?0:BMI088_GYRO_CHIP_ID_VALUE;
    for(int i=0;i<3;i++)le16(data+2+2*i,raw_gyro[i]);}
  else {assert(selected_accel&&reg==BMI088_TEMP_M&&size==4);
    uint16_t encoded=(uint16_t)raw_temperature&0x7ffU;
    data[0]=(uint8_t)(encoded>>3);data[1]=(uint8_t)(encoded<<5);}
  return HAL_OK;
}
void AHRS_init(float q[4],const float accel[3],const float mag[3]) {
  (void)accel;(void)mag;q[0]=1;q[1]=q[2]=q[3]=0;
}
uint8_t AHRS_update(float q[4],float dt,const float gyro[3],const float accel[3],const float mag[3]) {
  (void)gyro;(void)accel;(void)mag;assert(dt>=.001f&&dt<=.006f);
  if(invalid_q)q[0]=NAN;
  return !ahrs_fail;
}
void get_angle(const float q[4],float *yaw,float *pitch,float *roll) {
  (void)q;*yaw=.1f;*pitch=.2f;*roll=.3f;
}
static void ready(uint32_t at) {IMU_DataReadyISR(ACC_INT_Pin,at);IMU_DataReadyISR(GYRO_INT_Pin,at+100);now_us=at+200;}
static void can_frame(uint8_t data[8],uint16_t ecd,int16_t rpm,int16_t current,uint8_t temperature) {
  data[0]=(uint8_t)(ecd>>8);data[1]=(uint8_t)ecd;data[2]=(uint8_t)((uint16_t)rpm>>8);data[3]=(uint8_t)rpm;
  data[4]=(uint8_t)((uint16_t)current>>8);data[5]=(uint8_t)current;data[6]=temperature;data[7]=0;
}
static void near(float a,float b) {assert(fabsf(a-b)<.00001f);}
int main(int argc,char **argv) {
  uint8_t frame[8];DJIMotor_Init(DJI_M3508,CAN_1_1);DJIMotor_Init(DJI_M3508,CAN_1_2);
  now_us=10000;can_frame(frame,8190,-100,-1234,35);DJIMotor_DecodeCandata(&hfdcan1,0x201,frame);
  DJI_motor_data_s left=DJIMotor_GetData(CAN_1_1),right=DJIMotor_GetData(CAN_1_2);
  assert(left.ecd==8190&&left.last_ecd==8190&&left.ecd_cnt==8190&&left.speed_rpm==-100&&left.given_current==-1234);
  assert(left.round_speed==-100&&left.feedback_time_us==10000&&left.feedback_count==1&&left.feedback_ready&&left.temperate==35);
  assert(!right.feedback_ready&&!right.feedback_count); /* one motor cannot refresh the other */
  now_us=11000;can_frame(frame,2,300,500,36);DJIMotor_DecodeCandata(&hfdcan1,0x201,frame);
  left=DJIMotor_GetData(CAN_1_1);assert(left.ecd_cnt==8194&&left.round_speed==300&&left.feedback_count==2);
  now_us=12000;can_frame(frame,8190,-20,-22,30);DJIMotor_DecodeCandata(&hfdcan1,0x201,frame);
  left=DJIMotor_GetData(CAN_1_1);assert(left.ecd_cnt==8190&&left.feedback_count==3);
  now_us=13000;can_frame(frame,100,10,42,25);DJIMotor_DecodeCandata(&hfdcan1,0x202,frame);
  right=DJIMotor_GetData(CAN_1_2);assert(right.feedback_time_us==13000&&right.feedback_count==1);
  assert(DJIMotor_GetData(CAN_1_1).feedback_time_us==12000);
  FDCAN_HandleTypeDef unknown;now_us=14000;DJIMotor_DecodeCandata(&unknown,0x201,frame);
  DJIMotor_DecodeCandata(&hfdcan1,0x200,frame);DJIMotor_DecodeCandata(&hfdcan1,0x7ff,frame);
  can_frame(frame,8192,0,0,25);DJIMotor_DecodeCandata(&hfdcan1,0x201,frame);
  assert(DJIMotor_GetData(CAN_1_1).feedback_time_us==12000);
  DJIMotor_Set(-321,CAN_1_1);DJIMotor_Set(456,CAN_1_2);
  assert(DJIMotor_data[0][0].set==-321&&DJIMotor_data[0][1].set==456);
  DJIMotor_Set(123,(DJIcan_id)-1);assert(!DJIMotor_GetData((DJIcan_id)-1).feedback_ready);
  assert(WHEEL_RATIO==1.f&&USE_DMMotor==0&&USE_GIMBAL==0&&USE_SHOOT==0);
  /* User's forward motion is raw left-negative/right-positive, normalized once. */
  int16_t forward_rpm[2]={-60,60},reverse_rpm[2]={60,-60},zero_rpm[2]={0,0};
  float wheel_rad_s[2];rl_wheel_rpm_to_body_rad_s(forward_rpm,wheel_rad_s);
  near(wheel_rad_s[0],6.28318530718f);near(wheel_rad_s[1],6.28318530718f);
  assert(forward_rpm[0]==-60&&forward_rpm[1]==60);
  rl_wheel_rpm_to_body_rad_s(reverse_rpm,wheel_rad_s);
  near(wheel_rad_s[0],-6.28318530718f);near(wheel_rad_s[1],-6.28318530718f);
  rl_wheel_rpm_to_body_rad_s(zero_rpm,wheel_rad_s);near(wheel_rad_s[0],0);near(wheel_rad_s[1],0);


  assert(RLImu_Init());assert(IMU_data.init_ok&&!IMU_data.feedback_ready);
  assert(IMU_data.init_attempts==1&&IMU_data.init_first_error==0);
  assert(IMU_data.update_status==IMU_STATUS_WAIT_DRDY && IMU_data.init_error==0);
  assert(htim3.CCR4==0);
  RLSensors sensors={0};ready(20000);assert(RLImu_Read(&sensors));assert(htim3.CCR4==4500);
  near(IMU_data.calibration[0],RL_GYRO_BIAS_X);near(IMU_data.calibration[1],RL_GYRO_BIAS_Y);near(IMU_data.calibration[2],RL_GYRO_BIAS_Z);
  near(IMU_data.gyro[0],.2f-RL_GYRO_BIAS_Y);
  near(IMU_data.gyro[1],RL_GYRO_BIAS_X-.1f);near(IMU_data.gyro[2],.3f-RL_GYRO_BIAS_Z);
  near(IMU_data.accel[0],2);near(IMU_data.accel[1],-1);near(IMU_data.accel[2],10);
  assert(IMU_data.update_status==IMU_STATUS_READY);
  near(IMU_data.temp,25);near(IMU_data.AHRS.pitch,.2f);near(IMU_data.AHRS.roll,.3f);
  assert(IMU_data.feedback_time_us==20000&&IMU_data.feedback_count==1&&IMU_data.feedback_ready);
  near(sensors.gyro_rad_s[0],IMU_data.gyro[0]);near(sensors.specific_force_m_s2[1],IMU_data.accel[1]);
  near(sensors.up_body[2],1);assert(sensors.imu_time_us==IMU_data.feedback_time_us);
  assert(!RLImu_Read(&sensors));assert(!IMU_data.feedback_ready&&IMU_data.feedback_count==1);
  assert(IMU_data.update_status==IMU_STATUS_WAIT_DRDY && IMU_data.AHRS.err_code==1);
  assert(htim3.CCR4==0);
  ready(22000);assert(RLImu_Read(&sensors));assert(IMU_data_history[1].feedback_count==1&&IMU_data.feedback_count==2);
  ready(24000);spi_fail=1;assert(!RLImu_Read(&sensors));spi_fail=0;
  assert(IMU_data.update_status==IMU_STATUS_SPI_READ);
  assert(htim3.CCR4==0);
  assert(!IMU_data.feedback_ready&&IMU_data.feedback_time_us==22000&&IMU_data.feedback_count==2);
  ready(26000);wrong_chip=1;assert(!RLImu_Read(&sensors));wrong_chip=0;
  assert(IMU_data.update_status==IMU_STATUS_CHIP_ID);
  assert(htim3.CCR4==0);
  assert(IMU_data.feedback_time_us==22000&&IMU_data.feedback_count==2);
  ready(29000);assert(!RLImu_Read(&sensors)); /* dt exceeds 6ms: reset filter and publish nothing */
  assert(IMU_data.update_status==IMU_STATUS_AHRS_DT);
  ready(30000);assert(RLImu_Read(&sensors));
  ready(32000);ahrs_fail=1;assert(!RLImu_Read(&sensors));ahrs_fail=0;
  assert(IMU_data.feedback_time_us==30000);
  assert(IMU_data.update_status==IMU_STATUS_AHRS_UPDATE && IMU_data.AHRS.err_code==0);
  ready(34000);assert(RLImu_Read(&sensors));
  ready(36000);invalid_q=1;assert(!RLImu_Read(&sensors));invalid_q=0;
  assert(IMU_data.feedback_time_us==34000);
  assert(IMU_data.update_status==IMU_STATUS_QUATERNION);
  ready(38000);assert(RLImu_Read(&sensors));
  /* Fixed synthetic sensor-axis biases verify subtract-then-rotate exactly once. */
  IMU_data.calibration[0]=.05f;IMU_data.calibration[1]=.025f;IMU_data.calibration[2]=.015f;ready(40000);assert(RLImu_Read(&sensors));near(IMU_data.gyro[1],-.05f);
  ready(42000);now_us+=7000;assert(!RLImu_Read(&sensors));assert(IMU_data.feedback_time_us==40000);
  assert(IMU_data.update_status==IMU_STATUS_STALE_DRDY);
  assert(htim3.CCR4==0);
  /* Reproduce the reported symptom: accepted original struct has values while the
   * control read is invalid and its intermediate sensor cache is empty. Logging
   * must still expose the original values without setting the IMU-valid flag. */
  memset(&sensors,0,sizeof(sensors));
  RLTelemetry t={.magic={'R','L','T','2'},.fault=102,.flags=1};
  RLImu_WriteTelemetry(&t,now_us);
  near(t.gyro[0],.175f);near(t.gyro[1],-.05f);near(t.gyro[2],.285f);near(t.specific_force[2],10);near(t.imu_temp,25);
  near(t.up[2],1);assert(t.imu_age_us==now_us-40000);
  assert(t.imu_status==IMU_STATUS_STALE_DRDY && t.imu_init_error==0 && t.flags==1);
  t.crc=rl_crc32((const uint8_t *)&t,sizeof(t)-4);
  if(argc==2) {FILE *f=fopen(argv[1],"wb");assert(f);assert(fwrite(&t,1,sizeof(t),f)==sizeof(t));assert(fclose(f)==0);}
  IMU_data.AHRS.q[0]=NAN;RLImu_WriteTelemetry(&t,now_us);
  near(t.up[0],0);near(t.up[1],0);near(t.up[2],0);near(t.gyro[0],.175f);
  /* Restore a fresh filter and verify temperature decisions using real decoded samples. */
  assert(RLImu_Init());raw_temperature=135; /* 39.875 C; current configured target is 40 C */
  ready(52000);assert(RLImu_Read(&sensors));assert(htim3.CCR4>0&&htim3.CCR4<=4500);
  raw_temperature=136;ready(54000);assert(RLImu_Read(&sensors));near(IMU_data.temp,40);assert(htim3.CCR4==0);
  raw_temperature=216;ready(56000);assert(RLImu_Read(&sensors));near(IMU_data.temp,50);assert(htim3.CCR4==0);
  raw_temperature=16;ready(58000);assert(RLImu_Read(&sensors));assert(htim3.CCR4==4500);
  IMU_HeatStop();assert(htim3.CCR4==0);
  ready(60000);assert(RLImu_Read(&sensors));assert(htim3.CCR4==0); /* stop remains latched */
  assert(RLImu_Init());ready(62000);assert(RLImu_Read(&sensors));assert(htim3.CCR4==4500);
  int before=init_calls;pwm_fail=1;assert(!RLImu_Init());assert(htim3.CCR4==0);pwm_fail=0;
  assert(init_calls-before==1&&IMU_data.init_attempts==1);
  assert(IMU_data.update_status==IMU_STATUS_HEATER_PWM);
  before=init_calls;init_fail=1;assert(!RLImu_Init());assert(!RLImu_Read(&sensors)&&!IMU_data.feedback_ready);
  assert(init_calls-before==3&&IMU_data.init_attempts==3&&IMU_data.init_first_error==BMI088_NO_SENSOR);
  assert(IMU_data.update_status==IMU_STATUS_INIT_DRIVER && IMU_data.init_error==BMI088_NO_SENSOR);
  init_fail=0;init_spi_fail=1;assert(!RLImu_Init());assert(!RLImu_Read(&sensors));
  assert(IMU_data.update_status==IMU_STATUS_INIT_SPI && IMU_data.init_error==0);
  init_spi_fail=0;init_transient=2;before=init_calls;
  assert(RLImu_Init()&&init_calls-before==3&&IMU_data.init_attempts==3);
  assert(IMU_data.init_first_error==BMI088_INT1_IO_CTRL_ERROR&&IMU_data.init_error==0);
  assert(!IMU_data.feedback_ready&&IMU_data.feedback_count==0);
  init_transient=3;before=init_calls;assert(!RLImu_Init());
  assert(init_calls-before==3&&IMU_data.init_attempts==3&&IMU_data.init_error==BMI088_INT1_IO_CTRL_ERROR);
  assert(!IMU_data.init_ok&&!IMU_data.feedback_ready&&htim3.CCR4==0);
  puts("shared-state tests passed: heater limit/cutoff/latched stop, original DJI array, signed RPM, 1:1 gearing, encoder wrap, per-wheel age, IMU axes, history, stale/SPI/ID/AHRS failure, adapter copies");
}
