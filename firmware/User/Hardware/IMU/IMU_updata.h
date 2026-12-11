/**
 * @file IMU_Updata.h
 * @author sethome
 * @brief
 * @version 0.1
 * @date 2022-11-19
 *
 * @copyright Copyright (c) 2022
 *
 */
#include "struct_typedef.h"
#include "Kalman_Filter_c.h"
#if !defined(RL_BALANCE_BUILD)
#include "hipnuc_dec.h"
#include "dm_imu.h"
#endif

#ifndef __IMU_UPDATA__
#define __IMU_UPDATA__


/* Status 0 identifies old firmware with no diagnostic bytes. */
typedef enum {
    IMU_STATUS_UNKNOWN=0, IMU_STATUS_INITIALIZING=1, IMU_STATUS_READY=2,
    IMU_STATUS_INIT_DRIVER=3, IMU_STATUS_INIT_SPI=4, IMU_STATUS_WAIT_DRDY=5,
    IMU_STATUS_STALE_DRDY=6, IMU_STATUS_SPI_READ=7, IMU_STATUS_CHIP_ID=8,
    IMU_STATUS_ACCEL_NORM=9, IMU_STATUS_AHRS_DT=10, IMU_STATUS_AHRS_UPDATE=11,
    IMU_STATUS_QUATERNION=12, IMU_STATUS_EULER=13, IMU_STATUS_HEATER_PWM=14
} IMU_Status;

struct IMU_t
{
	fp32 gyro[3];  // RL build: body frame X front/Y left/Z up, bias removed, rad/s
	fp32 accel[3]; // RL build: body-frame raw specific force, m/s^2, gravity retained
	fp32 mag[3];   // 磁力计ut
	fp32 temp;	   // 温度
	
	float calibration[3]; // RL build: gyro bias in ORIGINAL sensor axes, rad/s
	float cali_end[3];

	Attitude_3D_t KF; //卡尔曼滤波结果

	struct
	{
		fp32 q[4];			   //四元数
		fp32 pitch, yaw, roll; //欧拉角
	} Mahony;

	struct
	{
		fp32 q[4];			   //四元数
		fp32 pitch, yaw, roll; //欧拉角
	} madgwick;

	struct
	{
		fp32 q[4];			   //四元数
		fp32 pitch, yaw, roll; //欧拉角
		int8_t err_code;
		fp32 last_yaw;
		fp32 yaw_rad_cnt;
		fp32 yaw_angle_cnt;
	} AHRS;

    /* Published only after a complete, checked BMI088 + AHRS update. */
    uint32_t feedback_time_us;
    uint32_t feedback_tick;
    uint32_t feedback_count;
    uint8_t feedback_ready;
    uint8_t init_ok;
    uint8_t init_error;    // BMI088_init return value; retained after startup
    uint8_t update_status; // IMU_Status: current acquisition/publication result
    uint8_t init_attempts; // bounded startup attempts; visible in original struct
    uint8_t init_first_error; // first BMI088_init result, retained after a successful retry
};

extern struct IMU_t IMU_data;
extern struct IMU_t IMU_data_history[10]; // IMU历史数据结构体
#if !defined(RL_BALANCE_BUILD)
extern hipnuc_raw_t IMU_HI_GIMBAL_data;
//extern dm_imu_t dm_imu_data;
extern imu_t imu_data;
#endif
extern unsigned  long ulTdleCycleCount;	


// 外部调用
void IMU_Init(void);   // IMU初始化
void IMU_Updata(void); // 500 Hz in RL build; failure clears ready without refreshing time
void IMU_DataReadyISR(uint16_t pin, uint32_t now_us);
void IMU_HeatStop(void); // ISR-safe: latch heating off until IMU_Init()
#if !defined(RL_BALANCE_BUILD)
void MagUpdate(void);  // 磁力计数据更新
void MagZero(void); // 清零地磁计
void Get_Angle(fp32 q[4], fp32 *yaw, fp32 *pitch, fp32 *roll);//非调用Lib版本
void Process_IMUData();
float get_history_data(uint8_t yaw_or_pitch,uint32_t history_time);
float get_history_q_data(uint8_t i,uint32_t history_time);//获取历史数据函数
float rad2degree(float a);
float degree2rad(float a);
void IMU_CailProgram(void);
void IMU_Offest(void);
#endif
#endif
// end of flie
