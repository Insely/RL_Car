#pragma once
#include <stdint.h>
void RLBoard_Init(void);
void RLBoard_ControlTask(void *argument);
void RLBoard_LogTask(void *argument);
void RLBoard_Timer1kHzISR(void);
void RLBoard_SerialRxISR(const uint8_t *data,uint32_t length);
void RLBoard_SerialTxCompleteISR(void);
void RLBoard_SerialFaultISR(void);
uint32_t RLBoard_NowUs(void);

/* Capture/clear RCC reset flags once at startup; raw value is also visible in Debug. */
extern volatile uint32_t rl_boot_reset_rsr;
/* 当前板级锁停码。为零时可以继续查看遥控和车辆控制层的故障码。 */
extern volatile uint32_t rl_board_fatal;
void RLBoard_CaptureResetCause(void);

/* Captures the first CAN failure without clearing any runtime fault. */
typedef enum {
  RL_CAN_FAULT_INIT=1,RL_CAN_FAULT_TX_PENDING,RL_CAN_FAULT_TX_LOAD,RL_CAN_FAULT_TX_REQUEST,
  RL_CAN_FAULT_RX_LOST,RL_CAN_FAULT_RX_READ,RL_CAN_FAULT_HAL_ERROR,RL_CAN_FAULT_STATUS,
  RL_CAN_FAULT_STARTUP_TIMEOUT
} RLCanFaultReason;
typedef struct {
  uint32_t first_reason,first_time_us,first_error_code,first_psr,first_ecr,first_status;
  uint32_t cold_start,startup_ready,startup_wait_us;
} RLCanDebug;
extern volatile RLCanDebug rl_can_debug;
