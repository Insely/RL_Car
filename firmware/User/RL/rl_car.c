#include "rl_car.h"
#include "rl_config.h"
#include "rl_wheel_measurement.h"
#include <math.h>
#include <string.h>
void rl_car_init(RLCar *car,const RLCarConfig *config,int selftest_ok) {
  memset(car,0,sizeof(*car));car->config=*config;car->selftest_ok=selftest_ok;
  car->fault=selftest_ok?CAR_WAIT:CAR_SELFTEST;rl_reset();
}
/* 撤销当前和待执行的使能请求，同时清空电流和策略历史。重新使能前必须再收到停止指令。 */
void rl_car_trip(RLCar *car,uint32_t fault) {
  car->armed=0;car->arm_pending=0;car->saw_disarm=0;car->bench_active=0;car->diagnostic_active=0;car->provisional_active=0;
  memset(&car->diagnostic,0,sizeof(car->diagnostic));
  memset(car->overspeed_active,0,sizeof(car->overspeed_active));
  memset(car->overspeed_since,0,sizeof(car->overspeed_since));
  memset(car->last_safe_wheel,0,sizeof(car->last_safe_wheel));
  memset(car->wheel_glitch_samples,0,sizeof(car->wheel_glitch_samples));
  memset(car->wheel_for_policy,0,sizeof(car->wheel_for_policy));
  car->fault=fault;car->predicted[0]=car->predicted[1]=car->sent[0]=car->sent[1]=0;rl_reset();
}
/* 仅在收到停止指令之后识别新的 ARM 上升沿。同一使能帧反复到达不会重新解锁。 */
void rl_car_command(RLCar *car,const RLCommand *command) {
  if ((car->armed||car->diagnostic_active) && (command->flags&3U)==3U &&
      ((car->command.flags^command->flags)&(RL_CMD_BENCH|RL_CMD_DIAGNOSTIC))) {
    rl_car_trip(car,CAR_COMMAND);car->previous_arm=1;return;
  }
  car->command=*command;
  int arm=(command->flags&RL_CMD_ARM)!=0;
  if (!arm || !(command->flags&RL_CMD_DEADMAN)) {
    rl_car_trip(car,CAR_WAIT);car->saw_disarm=1;
  } else if (!car->previous_arm && car->saw_disarm) {
    car->arm_pending=1;car->saw_disarm=0;
  }
  car->previous_arm=arm;
}
/* 停止档预检与最终遥控使能共用同一组姿态、轮速、温度和时效条件。 */
uint32_t rl_car_remote_entry_fault(uint32_t now,const RLSensors *s,
                                  const uint32_t wheel_time[2],const uint8_t temp[2]) {
  if(!s)return CAR_IMU;
  if(now-s->imu_time_us>RL_SENSOR_TIMEOUT_US || now-s->encoder_time_us>RL_SENSOR_TIMEOUT_US)
    return RL_STALE_SENSOR;
  for(unsigned i=0;i<2;i++) {
    if(now-wheel_time[i]>RL_SENSOR_TIMEOUT_US)return CAR_WHEEL_STALE;
    if(temp[i]>=RL_MOTOR_MAX_TEMP_C)return CAR_TEMPERATURE;
    if(!isfinite(s->wheel_rad_s[i]) || fabsf(s->wheel_rad_s[i])>RL_REMOTE_START_WHEEL_RAD_S)
      return CAR_TRIAL_SPEED;
  }
  float norm2=0.f;
  for(unsigned i=0;i<3;i++) {
    if(!isfinite(s->up_body[i]) || !isfinite(s->gyro_rad_s[i]) || !isfinite(s->specific_force_m_s2[i]))
      return RL_INPUT;
    norm2+=s->up_body[i]*s->up_body[i];
  }
  if(!isfinite(norm2) || norm2<.25f || norm2>2.25f)return RL_INPUT;
  return s->up_body[2]<RL_REMOTE_START_UP_Z*sqrtf(norm2)?RL_TILT:CAR_NONE;
}
void rl_car_step(RLCar *car,uint32_t now,const RLSensors *s,const uint32_t wheel_time[2],const uint8_t temp[2]) {
  car->predicted[0]=car->predicted[1]=car->sent[0]=car->sent[1]=0;
  memset(&car->diagnostic,0,sizeof(car->diagnostic));
  if (!car->armed && !car->arm_pending && !car->diagnostic_active) return;
  if (!car->selftest_ok) {rl_car_trip(car,CAR_SELFTEST);return;}

  if (!(car->command.flags&RL_CMD_DEADMAN) || (int32_t)(now-car->command.time_us)<0 ||
      now-car->command.time_us>RL_COMMAND_TIMEOUT_US) {rl_car_trip(car,CAR_COMMAND);return;}
  for (unsigned i=0;i<2;i++) {
    if ((int32_t)(now-wheel_time[i])<0 || now-wheel_time[i]>RL_SENSOR_TIMEOUT_US) {rl_car_trip(car,CAR_WHEEL_STALE);return;}
    if (temp[i]>=RL_MOTOR_MAX_TEMP_C) {rl_car_trip(car,CAR_TEMPERATURE);return;}
  }
  if ((car->command.flags&(RL_CMD_BENCH|RL_CMD_DIAGNOSTIC))==(RL_CMD_BENCH|RL_CMD_DIAGNOSTIC)) {
    rl_car_trip(car,CAR_COMMAND);return;
  }
  if (car->command.flags&RL_CMD_DIAGNOSTIC) {
    if (!car->config.diagnostic_enabled) {rl_car_trip(car,CAR_CONFIG);return;}
    if (!s) {rl_car_trip(car,CAR_IMU);return;}
    if (car->arm_pending) {
      car->arm_pending=0;car->armed=0;car->diagnostic_active=1;car->fault=CAR_NONE;
      rl_diagnostic_start();
    }
    float requested[2]={car->command.forward,car->command.turn};
    if (!rl_diagnostic_tick(now,s,requested,car->command.time_us,&car->diagnostic)) {
      uint32_t fault=rl_fault();rl_car_trip(car,fault);return;
    }
    car->inference_count++;
    return; /* No Kt/sign/current mapping and no assignment to car.sent. */
  }
  if (car->command.flags&RL_CMD_BENCH) {
    if (!car->config.output_enabled || !car->config.bench_enabled) {rl_car_trip(car,CAR_CONFIG);return;}
    if (car->arm_pending) {car->arm_pending=0;car->bench_start=now;car->bench_active=1;car->armed=1;car->fault=CAR_NONE;}
    if (!car->bench_active || now-car->bench_start>=RL_BENCH_MAX_PULSE_US) {rl_car_trip(car,CAR_BENCH_DONE);return;}
    float amps[2]={car->command.forward,car->command.turn};
    for (unsigned i=0;i<2;i++) {
      float limit=car->config.calibration.current_limit_a[i];
      if (!isfinite(limit)||limit<=0||limit>20||!isfinite(amps[i])) {rl_car_trip(car,CAR_CONFIG);return;}
      float units=floorf(limit*(16384.f/20.f));
      float value=fmaxf(-units,fminf(units,amps[i]*(16384.f/20.f)));
      car->predicted[i]=car->sent[i]=(int16_t)truncf(value);
    }
    return;
  }
  if (!s) {rl_car_trip(car,CAR_IMU);return;}
  RLSensors policy_sensors=*s;
  if (car->config.provisional_enabled) {
    /* Explicit experimental profile. Metadata VERIFIED flags remain unchanged.
     * rl_arm_nominal checks parameters without promoting any VERIFIED flag. */
    if (car->config.bench_enabled) {rl_car_trip(car,CAR_CONFIG);return;}
    if (car->config.remote_enabled) {
      if(!car->config.output_enabled || !isfinite(car->command.forward) || !isfinite(car->command.turn) ||
         fabsf(car->command.forward)>RL_REMOTE_MAX_FORWARD_M_S+1e-6f ||
         fabsf(car->command.turn)>RL_REMOTE_MAX_TURN_RAD_S+1e-6f){rl_car_trip(car,CAR_COMMAND);return;}
    } else if (car->command.forward!=0 || car->command.turn!=0) {rl_car_trip(car,CAR_COMMAND);return;}
    for(unsigned i=0;i<2;i++) {
      float limit=car->config.calibration.current_limit_a[i];
      float profile_limit=car->config.remote_enabled?RL_REMOTE_MAX_CURRENT_A:RL_PROVISIONAL_MAX_A;
      if(!isfinite(limit)||limit<=0||limit>profile_limit) {rl_car_trip(car,CAR_CONFIG);return;}
    }
    if(car->config.output_enabled) {
      float norm2=0;
      for(unsigned i=0;i<3;i++) {
        if(!isfinite(s->up_body[i])){rl_car_trip(car,RL_INPUT);return;}
        norm2+=s->up_body[i]*s->up_body[i];
      }
      if(!isfinite(norm2)||norm2<.25f||norm2>2.25f){rl_car_trip(car,RL_INPUT);return;}
      /* Remote can enter from a small lean. Keep true IMU up vector for the policy;
       * do not calibrate a tilted body as upright. Trial retains its5deg entry. */
      float entry=car->config.remote_enabled?RL_REMOTE_START_UP_Z:RL_TRIAL_START_UP_Z;
      /* Remote running dwell is enforced once in rl_tick; keep entry immediate. */
      float running=car->config.remote_enabled?RL_REMOTE_STOP_UP_Z:RL_TRIAL_STOP_UP_Z;
      float minimum=car->arm_pending?entry:running;
      if((car->arm_pending || !car->config.remote_enabled) && s->up_body[2]/sqrtf(norm2)<minimum){rl_car_trip(car,RL_TILT);return;}
      float speed=car->arm_pending?(car->config.remote_enabled?RL_REMOTE_START_WHEEL_RAD_S:RL_TRIAL_START_WHEEL_RAD_S):
        (car->config.remote_enabled?RL_REMOTE_STOP_WHEEL_RAD_S:RL_TRIAL_STOP_WHEEL_RAD_S);
      for(unsigned i=0;i<2;i++) {
        float raw=s->wheel_rad_s[i];
        if(!isfinite(raw)){rl_car_trip(car,CAR_TRIAL_SPEED);return;}
        if(car->config.remote_enabled && !car->arm_pending) {
          if(!RL_CONTINUOUS_RECOVERY && fabsf(raw)>speed) {
            if(!car->overspeed_active[i]){car->overspeed_active[i]=1;car->overspeed_since[i]=now;car->overspeed_episodes[i]++;}
            if((uint32_t)(now-car->overspeed_since[i])>=RL_REMOTE_OVERSPEED_CONFIRM_US){rl_car_trip(car,CAR_TRIAL_SPEED);return;}
          } else {car->overspeed_active[i]=0;car->overspeed_since[i]=0;}
          policy_sensors.wheel_rad_s[i]=rl_wheel_measurement(&car->last_safe_wheel[i],&car->wheel_glitch_samples[i],raw);
        } else {
          if(fabsf(raw)>speed){rl_car_trip(car,CAR_TRIAL_SPEED);return;}
          car->overspeed_active[i]=0;car->overspeed_since[i]=0;car->last_safe_wheel[i]=raw;car->wheel_glitch_samples[i]=0;
        }
      }
      if(!car->config.remote_enabled && car->provisional_active && (uint32_t)(now-car->provisional_start)>=RL_TRIAL_MAX_US){rl_car_trip(car,CAR_TRIAL_DONE);return;}
    }
    if(car->arm_pending) {
      if(car->config.remote_enabled) {
        uint32_t reason=rl_car_remote_entry_fault(now,s,wheel_time,temp);
        if(reason){rl_car_trip(car,reason);return;}
      }
      car->arm_pending=0;
      if(!(car->config.remote_enabled?(RL_CONTINUOUS_RECOVERY?rl_arm_continuous_motion(&car->config.calibration):rl_arm_nominal_motion(&car->config.calibration)):rl_arm_nominal(&car->config.calibration))){rl_car_trip(car,rl_fault());return;}
      car->armed=1;car->provisional_active=1;car->provisional_start=now;car->fault=CAR_NONE;
    }
  } else if (car->arm_pending) {
    car->arm_pending=0;
    if (car->config.output_enabled && (!car->config.timing_verified || !car->config.vehicle_verified)) {
      rl_car_trip(car,CAR_CONFIG);return;
    }
    if (!rl_arm(&car->config.calibration,car->config.sensor_verified)) {uint32_t f=rl_fault();rl_car_trip(car,f);return;}
    car->armed=1;car->fault=CAR_NONE;
  }
  float requested[2]={car->command.forward,car->command.turn};
  /* 原始轮速供独立超速检测使用，经过尖峰过滤的副本才进入策略。 */
  memcpy(car->wheel_for_policy,policy_sensors.wheel_rad_s,sizeof(car->wheel_for_policy));
  if (!rl_tick(now,&policy_sensors,requested,car->command.time_us,car->predicted)) {uint32_t f=rl_fault();rl_car_trip(car,f);return;}
  rl_get_policy_diagnostics(&car->diagnostic);
  car->inference_count++;
  if (car->config.output_enabled) memcpy(car->sent,car->predicted,sizeof(car->sent));
  else rl_record_sent_current(car->sent);
}

/* CAN 发送前的独立检查。板端根据当前使能状态和电流上限再次核对即将发送的值。 */
void rl_car_output_currents(const RLCar *car,const int16_t requested[2],int16_t output[2]) {
  output[0]=output[1]=0;
  if (!car || !requested || !car->config.output_enabled || !car->armed || car->fault!=CAR_NONE || car->diagnostic_active ||
      (car->command.flags&RL_CMD_DIAGNOSTIC)) return;
  if(car->config.provisional_enabled) {
    if(!car->provisional_active || car->command.flags!=(RL_CMD_ARM|RL_CMD_DEADMAN))return;
    float profile_limit=car->config.remote_enabled?RL_REMOTE_MAX_CURRENT_A:RL_PROVISIONAL_MAX_A;
    for(unsigned i=0;i<2;i++) {
      float limit=car->config.calibration.current_limit_a[i];
      if(!isfinite(limit)||limit<=0||limit>profile_limit)return;
      int maximum=(int)floorf(limit*(16384.f/20.f));
      if(requested[i]>maximum||requested[i]<-maximum)return;
    }
  }
  output[0]=requested[0];output[1]=requested[1];
}
