#pragma once
#include "main.h"
typedef enum {HAL_OK=0,HAL_ERROR=1,HAL_BUSY=2,HAL_TIMEOUT=3} HAL_StatusTypeDef;
typedef struct {uint32_t remaining,disabled;} DMA_HandleTypeDef;
typedef struct {DMA_HandleTypeDef *hdmarx,*hdmatx;uint32_t gState,ErrorCode,pending_flags,clear_calls,flush_calls;} UART_HandleTypeDef;
#define HAL_UART_STATE_READY 0U
#define HAL_UART_STATE_BUSY_TX 1U
#define DMA_IT_HT 1U
#define __HAL_DMA_DISABLE_IT(handle,mask) ((handle)->disabled|=(mask))
#define __HAL_DMA_GET_COUNTER(handle) ((handle)->remaining)
extern UART_HandleTypeDef huart1,huart5;
extern DMA_HandleTypeDef hdma_usart1_rx,hdma_usart1_tx;
HAL_StatusTypeDef HAL_UARTEx_ReceiveToIdle_DMA(UART_HandleTypeDef *,uint8_t *,uint16_t);
HAL_StatusTypeDef HAL_UART_AbortReceive(UART_HandleTypeDef *);
HAL_StatusTypeDef HAL_UART_Transmit_DMA(UART_HandleTypeDef *,const uint8_t *,uint16_t);
void HAL_UARTEx_RxEventCallback(UART_HandleTypeDef *,uint16_t);
void HAL_UART_TxCpltCallback(UART_HandleTypeDef *);
void HAL_UART_ErrorCallback(UART_HandleTypeDef *);

#define UART_CLEAR_OREF 8U
#define UART_CLEAR_NEF 4U
#define UART_CLEAR_PEF 1U
#define UART_CLEAR_FEF 2U
#define UART_CLEAR_IDLEF 16U
#define UART_RXDATA_FLUSH_REQUEST 1U
#define HAL_UART_ERROR_ORE 8U
void test_uart_clear(UART_HandleTypeDef *,uint32_t);
void test_uart_flush(UART_HandleTypeDef *,uint32_t);
#define __HAL_UART_CLEAR_FLAG(u,f) test_uart_clear(u,f)
#define __HAL_UART_SEND_REQ(u,r) test_uart_flush(u,r)
