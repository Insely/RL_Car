#include "rl_board.h"
#include "rl_car.h"
#include "rl_config.h"
#include "rl_imu.h"
#include "rl_remote.h"
#include "rl_can_startup.h"
#include "motor.h"
#include "IMU_updata.h"
#include "Stm32_time.h"
#include "fdcan.h"
#include "tim.h"
#include "iwdg.h"
#include "UART_data_txrx.h"
#include "FreeRTOS.h"
#include "task.h"
#include "LED.h"
#include <string.h>

_Static_assert(RL_LEFT_CAN_ID==1 && RL_RIGHT_CAN_ID==2,"CAN packer requires left1/right2");
extern int actor_board_selftest(float *maximum_error);
/* 板级锁停只记录第一个原因。调试时先看此值，再查对应的 CAN 或 UART 细节。 */
volatile uint32_t rl_board_fatal;
static volatile uint32_t heartbeat;
static RLCanStartup can_startup;
volatile RLCanDebug rl_can_debug;
volatile uint32_t rl_boot_reset_rsr;
static uint32_t boot_reset_bits;
void RLBoard_CaptureResetCause(void) {
  rl_boot_reset_rsr=RCC->RSR;
  boot_reset_bits=(__HAL_RCC_GET_FLAG(RCC_FLAG_IWDG1RST)?1U:0U)|
    (__HAL_RCC_GET_FLAG(RCC_FLAG_WWDG1RST)?2U:0U)|
    (__HAL_RCC_GET_FLAG(RCC_FLAG_SFTRST)?4U:0U)|
    (__HAL_RCC_GET_FLAG(RCC_FLAG_PINRST)?8U:0U)|
    (__HAL_RCC_GET_FLAG(RCC_FLAG_PORRST)?16U:0U)|
    (__HAL_RCC_GET_FLAG(RCC_FLAG_BORRST)?32U:0U)|
    (__HAL_RCC_GET_FLAG(RCC_FLAG_LPWR1RST)?64U:0U);
  __HAL_RCC_CLEAR_RESET_FLAGS();
}
static volatile int supervision;
static TaskHandle_t control_task,log_task;
static RLCar car;
#if !RL_REMOTE_ENABLED
static RLLink link;
#endif
#if RL_REMOTE_ENABLED
static RLRemoteState remote_state;
static volatile int remote_rx_service_allowed;
#endif
static RLSensors sensors;
static int imu_ok;
static float selftest_error;
static uint32_t loop_max,period_us,previous_start,log_sequence,log_dropped;
static uint32_t policy_us,previous_complete_loop_us,max_complete_loop_us;
/* Sampled in the low-priority logger, never scanned inside the 2 ms control task. */
static volatile uint32_t control_stack_words;
_Static_assert(RL_TELEMETRY_DIVIDER==2U,"RLT2 line budget requires 250 Hz telemetry");
#if !RL_REMOTE_ENABLED
#define RX_CAPACITY 512U
static uint8_t rx_bytes[RX_CAPACITY];
static uint32_t rx_time[RX_CAPACITY];
static volatile uint32_t rx_write,rx_read;
#endif
#define LOG_CAPACITY 32U
static RLTelemetry log_queue[LOG_CAPACITY];
static volatile uint32_t log_write,log_read;
uint32_t RLBoard_NowUs(void) {return Get_SysTime_us();}
uint32_t actor_selftest_clock(void) {return RLBoard_NowUs();}
static void latch(uint32_t reason) {
  uint32_t irq=__get_PRIMASK();__disable_irq();
  if(!rl_board_fatal)rl_board_fatal=reason;
  __set_PRIMASK(irq);
}
static void can_fault(RLCanFaultReason reason,uint32_t status) {
  uint32_t irq=__get_PRIMASK();__disable_irq();
  if(!rl_can_debug.first_reason) {
    rl_can_debug.first_time_us=RLBoard_NowUs();
    rl_can_debug.first_error_code=hfdcan1.ErrorCode;
    rl_can_debug.first_psr=hfdcan1.Instance?hfdcan1.Instance->PSR:0;
    rl_can_debug.first_ecr=hfdcan1.Instance?hfdcan1.Instance->ECR:0;
    rl_can_debug.first_status=status;
    rl_can_debug.first_reason=(uint32_t)reason;
  }
  latch(CAR_CAN);__set_PRIMASK(irq);
}
static int can_write(const int16_t current[2]) {
  /* Cold startup waits for both ESC feedback streams to settle. Warm reset keeps
   * the original immediate zero packet, avoiding an added stop delay. */
  if(!can_startup.ready){DJIMotor_Set(0,CAN_1_1);DJIMotor_Set(0,CAN_1_2);return 1;}
  int16_t safe[2]={0,0};
#if RL_OUTPUT_ENABLED
  rl_car_output_currents(&car,current,safe);
#else
  (void)current; /* Compiled-out output: even a bad upstream target cannot drive a motor. */
#endif
  DJIMotor_Set(safe[0],CAN_1_1);
  DJIMotor_Set(safe[1],CAN_1_2);
  const int16_t set[2]={DJIMotor_data[DJI_CAN_1][0].set,DJIMotor_data[DJI_CAN_1][1].set};
  uint8_t data[8];rl_pack_currents(set,data);
  FDCAN_TxHeaderTypeDef h={0};
  h.Identifier=0x200;h.IdType=FDCAN_STANDARD_ID;h.TxFrameType=FDCAN_DATA_FRAME;
  h.DataLength=FDCAN_DLC_BYTES_8;h.ErrorStateIndicator=FDCAN_ESI_ACTIVE;
  h.BitRateSwitch=FDCAN_BRS_OFF;h.FDFormat=FDCAN_CLASSIC_CAN;
  h.TxEventFifoControl=FDCAN_NO_TX_EVENTS;
  if (HAL_FDCAN_IsTxBufferMessagePending(&hfdcan1,FDCAN_TX_BUFFER0)) {can_fault(RL_CAN_FAULT_TX_PENDING,0);return 0;}
  if (HAL_FDCAN_AddMessageToTxBuffer(&hfdcan1,&h,data,FDCAN_TX_BUFFER0)!=HAL_OK) {can_fault(RL_CAN_FAULT_TX_LOAD,0);return 0;}
  if(HAL_FDCAN_EnableTxBufferRequest(&hfdcan1,FDCAN_TX_BUFFER0)!=HAL_OK){can_fault(RL_CAN_FAULT_TX_REQUEST,0);return 0;}
  return 1;
}
static void can_zero(void) {
  const int16_t zero[2]={0,0};
  DJIMotor_Set(0,CAN_1_1);DJIMotor_Set(0,CAN_1_2);
  if(!can_startup.ready)return;
  if (HAL_FDCAN_IsTxBufferMessagePending(&hfdcan1,FDCAN_TX_BUFFER0))
    (void)HAL_FDCAN_AbortTxRequest(&hfdcan1,FDCAN_TX_BUFFER0);
  /* If cancellation is still pending, the timer retries on its next interrupt. */
  if (!HAL_FDCAN_IsTxBufferMessagePending(&hfdcan1,FDCAN_TX_BUFFER0)) (void)can_write(zero);
}
void RLBoard_Init(void) {
  int cold=(boot_reset_bits&0x30U)!=0 || boot_reset_bits==0; /* POR/BOR or unknown */
  rl_can_startup_init(&can_startup,cold,RLBoard_NowUs());
  rl_can_debug.cold_start=cold;rl_can_debug.startup_ready=can_startup.ready;
  DJIMotor_Init(DJI_M3508,CAN_1_1);
  DJIMotor_Init(DJI_M3508,CAN_1_2);
  FDCAN_FilterTypeDef filter={.IdType=FDCAN_STANDARD_ID,.FilterIndex=0,
    .FilterType=FDCAN_FILTER_RANGE,.FilterConfig=FDCAN_FILTER_TO_RXFIFO0,
    .FilterID1=0x201,.FilterID2=0x202};
  if (HAL_RCCEx_GetPeriphCLKFreq(RCC_PERIPHCLK_FDCAN)!=120000000U ||
      HAL_RCC_GetHCLKFreq()!=240000000U) latch(CAR_CONFIG);
  if (HAL_FDCAN_ConfigFilter(&hfdcan1,&filter)!=HAL_OK ||
      HAL_FDCAN_ConfigGlobalFilter(&hfdcan1,FDCAN_REJECT,FDCAN_REJECT,FDCAN_REJECT_REMOTE,FDCAN_REJECT_REMOTE)!=HAL_OK ||
      HAL_FDCAN_ActivateNotification(&hfdcan1,FDCAN_IT_RX_FIFO0_NEW_MESSAGE|FDCAN_IT_RX_FIFO0_MESSAGE_LOST|
         FDCAN_IT_BUS_OFF|FDCAN_IT_ERROR_PASSIVE|FDCAN_IT_ARB_PROTOCOL_ERROR|FDCAN_IT_DATA_PROTOCOL_ERROR,0)!=HAL_OK ||
      HAL_FDCAN_Start(&hfdcan1)!=HAL_OK) can_fault(RL_CAN_FAULT_INIT,0);
  can_zero();
}
void HAL_FDCAN_RxFifo0Callback(FDCAN_HandleTypeDef *h,uint32_t events) {
  if(h!=&hfdcan1)return;
  if(events&FDCAN_IT_RX_FIFO0_MESSAGE_LOST)can_fault(RL_CAN_FAULT_RX_LOST,events);
  unsigned budget=16;
  while (budget-- && HAL_FDCAN_GetRxFifoFillLevel(h,FDCAN_RX_FIFO0)) {
    FDCAN_RxHeaderTypeDef header;uint8_t data[64];
    if(HAL_FDCAN_GetRxMessage(h,FDCAN_RX_FIFO0,&header,data)!=HAL_OK) {can_fault(RL_CAN_FAULT_RX_READ,0);break;}
    if(header.IdType!=FDCAN_STANDARD_ID || header.RxFrameType!=FDCAN_DATA_FRAME ||
       header.DataLength!=FDCAN_DLC_BYTES_8 || header.FDFormat!=FDCAN_CLASSIC_CAN ||
       header.Identifier<0x201 || header.Identifier>0x202)continue;
    DJIMotor_DecodeCandata(h,header.Identifier,data);
  }
}
void HAL_FDCAN_ErrorCallback(FDCAN_HandleTypeDef *h) {if(h==&hfdcan1)can_fault(RL_CAN_FAULT_HAL_ERROR,0);}
void HAL_FDCAN_ErrorStatusCallback(FDCAN_HandleTypeDef *h,uint32_t status) {if(h==&hfdcan1)can_fault(RL_CAN_FAULT_STATUS,status);}
void HAL_GPIO_EXTI_Callback(uint16_t pin) {RLImu_DataReadyISR(pin,RLBoard_NowUs());}
void RLBoard_SerialRxISR(const uint8_t *data,uint32_t size) {
#if RL_REMOTE_ENABLED
  (void)data;(void)size; /* Debug owns commands via DT7 only. */
#else
  if (size>RX_CAPACITY || rx_write-rx_read+size>RX_CAPACITY) {latch(CAR_RX_OVERFLOW);return;}
  uint32_t now=RLBoard_NowUs(),write=rx_write;
  for(uint32_t i=0;i<size;i++) {rx_bytes[write%RX_CAPACITY]=data[i];rx_time[write%RX_CAPACITY]=now;write++;}
  __DMB();rx_write=write;
#endif
}
void RLBoard_SerialTxCompleteISR(void) {
  if (log_task) {BaseType_t wake=pdFALSE;vTaskNotifyGiveFromISR(log_task,&wake);portYIELD_FROM_ISR(wake);}
}
void RLBoard_SerialFaultISR(void) {latch(CAR_UART);}
/* 1 kHz 中断负责监视心跳和请求零电流。每两个节拍唤醒一次 500 Hz 控制任务。 */
void RLBoard_Timer1kHzISR(void) {
  if (!supervision)return;
  uint32_t now=RLBoard_NowUs();
  if (now-heartbeat>RL_SENSOR_TIMEOUT_US) {latch(CAR_OVERRUN);IMU_HeatStop();}
  if (rl_board_fatal)can_zero();
  static unsigned divider;
  if (++divider==2) {
    divider=0;BaseType_t wake=pdFALSE;
    vTaskNotifyGiveFromISR(control_task,&wake);portYIELD_FROM_ISR(wake);
  }
}
#if !RL_REMOTE_ENABLED
static void serial_commands(void) {
  uint32_t available=rx_write-rx_read;
  /* Bounded parsing, with each packet carrying its actual serial arrival timestamp. */
  for(uint32_t i=0;i<available;i++) {
    uint32_t read=rx_read;RLCommand command;
    uint8_t byte=rx_bytes[read%RX_CAPACITY];uint32_t time=rx_time[read%RX_CAPACITY];
    __DMB();rx_read=read+1;
    if(rl_link_byte(&link,byte,time,&command)) {
      if(rl_can_startup_command_allowed(&can_startup,&command))rl_car_command(&car,&command);
    }
  }
}
#else
static void remote_commands(uint32_t entry_fault) {
  /* Copy the original decoder data and its validity/time as one ISR snapshot. */
  uint32_t irq=__get_PRIMASK();__disable_irq();
  DT7_data_s data=DT7_data;RLRemoteRx rx=rl_remote_rx;__set_PRIMASK(irq);
  RLCommand request;
  if(!can_startup.ready)rl_remote_init(&remote_state); /* do not retain an enable across startup */
  uint32_t reason=rl_remote_command(&remote_state,&data,&rx,RLBoard_NowUs(),car.fault,entry_fault,&request);
  rl_car_command(&car,&request);
  if(reason)rl_car_trip(&car,reason);
}
#endif
/* 控制任务只把快照写入日志队列，UART DMA 发送由低优先级任务负责。 */
static void log_sample(uint32_t now,uint32_t elapsed,const DJI_motor_data_s snapshot[2]) {
  if(log_write-log_read>=LOG_CAPACITY) {log_dropped++;return;}
  RLTelemetry *t=&log_queue[log_write%LOG_CAPACITY];memset(t,0,sizeof(*t));
  memcpy(t->magic,"RLT2",4);t->sequence=log_sequence++;t->time_us=now;
  t->fault=rl_board_fatal?rl_board_fatal:car.fault;
  uint32_t phase=rl_policy_phase();
  t->flags=(car.selftest_ok?1U:0U)|(imu_ok?2U:0U)|(car.armed?4U:0U)|
    (car.config.output_enabled?8U:0U)|(car.config.calibration.verified?16U:0U)|
    (car.config.sensor_verified?32U:0U)|(car.config.timing_verified?64U:0U)|(car.config.vehicle_verified?128U:0U)|
    (car.diagnostic_active?256U:0U)|(car.config.diagnostic_enabled?512U:0U)|
    (car.config.provisional_enabled?1024U:0U)|(car.provisional_active?2048U:0U)|(car.config.remote_enabled?4096U:0U)|
    (car.overspeed_active[0]?8192U:0U)|(car.overspeed_active[1]?16384U:0U)|
    (can_startup.ready?32768U:0U)|(boot_reset_bits<<16)|
    ((phase&1U)?(1U<<23):0U)|((phase&2U)?(1U<<24):0U);
  t->loop_us=elapsed;t->max_loop_us=loop_max;t->period_us=period_us;
  t->stack_words=control_stack_words;t->log_dropped=log_dropped;
  t->left_age_us=now-snapshot[0].feedback_time_us;t->right_age_us=now-snapshot[1].feedback_time_us;
  RLImu_WriteTelemetry(t,now);
  memcpy(t->wheel_rad_s,sensors.wheel_rad_s,sizeof(t->wheel_rad_s));
  t->requested[0]=car.command.forward;t->requested[1]=car.command.turn;
  t->selftest_error=selftest_error;
  memcpy(t->predicted,car.predicted,sizeof(t->predicted));memcpy(t->sent,car.sent,sizeof(t->sent));
  for(unsigned i=0;i<2;i++) {t->rpm[i]=snapshot[i].speed_rpm;t->feedback_current_raw[i]=snapshot[i].given_current;
    t->temperature[i]=snapshot[i].temperate;t->rx_count[i]=snapshot[i].feedback_count;}
  memcpy(t->raw_action,car.diagnostic.raw_action,sizeof(t->raw_action));
  memcpy(t->policy_torque_nm,car.diagnostic.torque_nm,sizeof(t->policy_torque_nm));
  t->policy_us=policy_us;t->inference_count=car.inference_count;
  t->previous_complete_loop_us=previous_complete_loop_us;t->max_complete_loop_us=max_complete_loop_us;
  t->crc=rl_crc32((const uint8_t*)t,sizeof(*t)-4);__DMB();log_write++;
  if (log_task) xTaskNotifyGive(log_task);
}
/* 每拍依次读取传感器、更新解锁状态、执行控制、发送 CAN 电流并发布心跳。 */
void RLBoard_ControlTask(void *argument) {
  (void)argument;control_task=xTaskGetCurrentTaskHandle();
  int test=actor_board_selftest(&selftest_error);
  RLCarConfig config={.calibration={.torque_constant_nm_per_a={RL_LEFT_KT_NM_A,RL_RIGHT_KT_NM_A},
    .current_limit_a={RL_REMOTE_ENABLED?RL_REMOTE_MAX_CURRENT_A:RL_LEFT_CURRENT_LIMIT_A,
      RL_REMOTE_ENABLED?RL_REMOTE_MAX_CURRENT_A:RL_RIGHT_CURRENT_LIMIT_A},
    .motor_sign={RL_LEFT_MOTOR_SIGN,RL_RIGHT_MOTOR_SIGN},.verified=RL_CALIBRATION_VERIFIED},
    .sensor_verified=RL_SENSOR_CONTRACT_VERIFIED,.output_enabled=RL_OUTPUT_ENABLED,
    .timing_verified=RL_TIMING_VERIFIED,.vehicle_verified=RL_VEHICLE_VERIFIED,.bench_enabled=RL_BENCH_ENABLED,.diagnostic_enabled=RL_DIAGNOSTIC_ENABLED,.provisional_enabled=RL_PROVISIONAL_TEST_ENABLED,.remote_enabled=RL_REMOTE_ENABLED};
  rl_car_init(&car,&config,test);
#if RL_REMOTE_ENABLED
  rl_remote_init(&remote_state);
#endif
  if (!RLImu_Init()) latch(CAR_IMU);
  MX_IWDG1_Init();heartbeat=RLBoard_NowUs();supervision=1;
  if(HAL_TIM_Base_Start_IT(&htim13)!=HAL_OK)Error_Handler();
  for(;;) {
    uint32_t notifications=ulTaskNotifyTake(pdTRUE,portMAX_DELAY),start=RLBoard_NowUs();
    if(previous_start) {period_us=start-previous_start;if(period_us<1500U||period_us>2500U)latch(CAR_OVERRUN);}
    previous_start=start;if(notifications!=1)latch(CAR_OVERRUN);
#if !RL_REMOTE_ENABLED
    serial_commands();
#endif
    imu_ok=RLImu_Read(&sensors);
    DJI_motor_data_s snapshot[2];uint32_t irq=__get_PRIMASK();__disable_irq();
    snapshot[0]=DJIMotor_GetData(CAN_1_1);snapshot[1]=DJIMotor_GetData(CAN_1_2);__set_PRIMASK(irq);
    const int16_t raw_rpm[2]={snapshot[0].speed_rpm,snapshot[1].speed_rpm};
    rl_wheel_rpm_to_body_rad_s(raw_rpm,sensors.wheel_rad_s);
    uint32_t times[2]={snapshot[0].feedback_time_us,snapshot[1].feedback_time_us};
    uint32_t now=RLBoard_NowUs();
    /* 策略只有一个编码器时间戳，取较旧的一侧，避免另一侧的新样本掩盖超时。 */
    sensors.encoder_time_us=(now-times[0]>now-times[1])?times[0]:times[1];
    uint8_t temperature[2]={snapshot[0].temperate,snapshot[1].temperate};
    if(!rl_board_fatal&&!can_startup.ready) {
      uint8_t valid[2]={snapshot[0].feedback_ready,snapshot[1].feedback_ready};
      int ready=rl_can_startup_poll(&can_startup,now,times,valid);
      rl_can_debug.startup_ready=can_startup.ready;
      rl_can_debug.startup_wait_us=now-can_startup.started_us;
      if(ready<0)can_fault(RL_CAN_FAULT_STARTUP_TIMEOUT,0);
    }
#if RL_REMOTE_ENABLED
    uint32_t entry_fault=CAR_NONE;
    /* 停机时继续检查入场条件，让遥控就绪位反映当前板级和传感器状态。 */
    if(!car.armed) {
      if(rl_board_fatal)entry_fault=rl_board_fatal;
      else if(!car.selftest_ok)entry_fault=CAR_SELFTEST;
      else if(!can_startup.ready)entry_fault=CAR_WAIT;
      else if(!snapshot[0].feedback_ready||!snapshot[1].feedback_ready)entry_fault=CAR_WHEEL_STALE;
      else entry_fault=rl_car_remote_entry_fault(now,imu_ok?&sensors:NULL,times,temperature);
    }
    remote_commands(entry_fault);
    now=RLBoard_NowUs();
#endif
    uint32_t policy_start=RLBoard_NowUs();
    int policy_requested=car.armed||car.arm_pending||car.diagnostic_active;
    if(rl_board_fatal)rl_car_trip(&car,rl_board_fatal);
    else if(!can_startup.ready) {
      RLCommand stop={.time_us=now};rl_car_command(&car,&stop);
    }
    else if ((car.armed||car.arm_pending||car.diagnostic_active) && (!snapshot[0].feedback_ready||!snapshot[1].feedback_ready))rl_car_trip(&car,CAR_WHEEL_STALE);
    else rl_car_step(&car,now,imu_ok?&sensors:NULL,times,temperature);
    policy_us=policy_requested?RLBoard_NowUs()-policy_start:0;
    if(RLBoard_NowUs()-start>RL_MAX_CONTROL_EXEC_US)latch(CAR_OVERRUN);
    irq=__get_PRIMASK();__disable_irq();
#if RL_REMOTE_ENABLED
    /* A receiver interrupt can invalidate the command after the snapshot. */
    if(car.armed && (!rl_remote_rx.valid || rl_remote_rx.discontinuities!=remote_state.last_discontinuity)) {
      car.sent[0]=car.sent[1]=0;
      rl_record_sent_current(car.sent);
    }
#endif
    if(rl_board_fatal) {car.sent[0]=car.sent[1]=0;can_zero();}
    else if(!can_write(car.sent)) {latch(CAR_CAN);car.sent[0]=car.sent[1]=0;can_zero();}
    __set_PRIMASK(irq);
#if RL_REMOTE_ENABLED
    /* 只有控制任务确认已经解除使能、且没有板级锁停时，日志任务才可恢复遥控接收。 */
    remote_rx_service_allowed=!car.armed && !car.arm_pending && !rl_board_fatal;
#endif
    uint32_t elapsed=RLBoard_NowUs()-start;
    if(elapsed>loop_max)loop_max=elapsed;
    static unsigned log_divider;
    if (++log_divider==RL_TELEMETRY_DIVIDER) {log_divider=0;log_sample(RLBoard_NowUs(),elapsed,snapshot);}
    /* Measured through enqueue/CRC, reported on the next emitted telemetry frame. */
    previous_complete_loop_us=RLBoard_NowUs()-start;
    if(previous_complete_loop_us>max_complete_loop_us)max_complete_loop_us=previous_complete_loop_us;
    /* Includes logging overhead; no stale beat may be revived after the timer trips. */
    if(RLBoard_NowUs()-start>=RL_CONTROL_PERIOD_US)latch(CAR_OVERRUN);
    heartbeat=RLBoard_NowUs();
    if(rl_board_fatal!=CAR_OVERRUN)HAL_IWDG_Refresh(&hiwdg1);
    else IMU_HeatStop();
  }
}
void RLBoard_LogTask(void *argument) {
  (void)argument;log_task=xTaskGetCurrentTaskHandle();Uart_Init();
  static RLTelemetry transmitting;
  uint32_t led_tick=HAL_GetTick(),stack_tick=led_tick;
  if (control_task) control_stack_words=uxTaskGetStackHighWaterMark(control_task);
  unsigned led_on=0;
  for(;;) {
#if RL_REMOTE_ENABLED
    if(remote_rx_service_allowed && !rl_board_fatal)UART_ServiceRemoteRx();
#endif
    /* Blocking SPI6 LED writes stay outside the control loop and critical section.
     * Blink only while the control task keeps completing its iterations. */
    uint32_t tick=HAL_GetTick();
    if (control_task && tick-stack_tick>=100U) {
      stack_tick=tick;control_stack_words=uxTaskGetStackHighWaterMark(control_task);
    }
    if (tick-led_tick>=500U) {
      led_tick=tick;
      uint32_t beat=heartbeat,now=RLBoard_NowUs();
      if (supervision && now-beat<=RL_SENSOR_TIMEOUT_US) {
        led_on=!led_on;
        LED_ShowColor(led_on?GREEN:BLACK);
      } else {
        led_on=0;
        LED_ShowColor(RED);
      }
    }
    /* Only this task starts TX; DMA owns transmitting until gState is READY. */
    if (huart1.gState==HAL_UART_STATE_READY && log_read!=log_write) {
      transmitting=log_queue[log_read%LOG_CAPACITY];
      if (UART_SendDataChecked(&UART1_data,(const uint8_t*)&transmitting,sizeof(transmitting))==HAL_OK) {
        __DMB();log_read++;
      }
    }
    /* Producer and TX completion both wake the logger. No polling wait in control. */
    (void)ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(2));
  }
}
