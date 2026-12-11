/**
 * @file UART_data_txrx.h
 * @author set
 \home
 * @brief 串口数据发送接受
 * @version 0.1
 * @date 2022-11-20
 *
 * @copyright Copyright (c) 2022
 *
 */

#ifndef __UART_DATA_TXRX__
#define __UART_DATA_TXRX__

#include "stm32h7xx.h" 
#include "stm32h7xx_hal_uart.h"
#include "main.h"
#include "usart.h"
#include "struct_typedef.h"

#define UART_BUFFER_SIZE 256//串口缓冲区大小
//串口数据结构体

typedef PACKED_STRUCT()
{
  UART_HandleTypeDef *huart;
  DMA_HandleTypeDef *hdma_usart_rx;
  DMA_HandleTypeDef *hdma_usart_tx;

  uint8_t rev_data[UART_BUFFER_SIZE];
  volatile HAL_StatusTypeDef Uart_status;
} transmit_data;

extern transmit_data UART7_data;
extern transmit_data UART10_data;
extern transmit_data UART1_data;
extern transmit_data UART5_data; /* DR16 receiver; enabled only in remote profile. */
extern transmit_data UART8_data;

//外部调用
void Uart_Init(void);                                                                                                                         //初始化
void Uart_DMARxTxStart(transmit_data *data, UART_HandleTypeDef *huart, DMA_HandleTypeDef *hdma_usart_rx, DMA_HandleTypeDef *hdma_usart_tx); //初始化                                                                                               //接受中断
void UART_SendData(transmit_data uart, uint8_t data[], uint16_t size);                                                                       //发送

#if defined(RL_BALANCE_BUILD)
typedef struct {
  uint32_t first_port,first_reason,first_error_code,first_time_us;
  uint32_t uart1_startup_clears,uart5_startup_clears;
  uint32_t uart5_rx_failures,uart5_rx_restarts;
} RLUartDebug;
extern volatile RLUartDebug rl_uart_debug;
/* Remote builds call this from the low-priority logger after RX faults. */
void UART_ServiceRemoteRx(void);
/* Caller retains buffer ownership until UART TX completion; HAL_BUSY never blocks. */
HAL_StatusTypeDef UART_SendDataChecked(transmit_data *uart,const uint8_t *data,uint16_t size);
#endif

//内部调用
void Uart_DMARxTxStart(transmit_data *data, UART_HandleTypeDef *huart, DMA_HandleTypeDef *hdma_usart_rx, DMA_HandleTypeDef *hdma_usart_tx); //初始化
#endif
// end of file
