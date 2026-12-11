/* Real UART1 BSP tested against mocked HAL; no hardware is accessed. */
#include "UART_data_txrx.h"
#include "rl_protocol.h"
#include "rl_config.h"
#if RL_REMOTE_ENABLED
#include "rl_remote.h"
#include "rl_car.h"
UART_HandleTypeDef huart5;
DMA_HandleTypeDef hdma_uart5_rx;
static unsigned remote_starts,remote_aborts;

static HAL_StatusTypeDef remote_start_result=HAL_OK;
static HAL_StatusTypeDef remote_abort_result=HAL_OK;

#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>
UART_HandleTypeDef huart1;
#if !RL_REMOTE_ENABLED
UART_HandleTypeDef huart5;
#endif
uint32_t test_uart_primask;
static uint32_t now_us=100000;
uint32_t RLBoard_NowUs(void){return now_us;}
void test_uart_clear(UART_HandleTypeDef *u,uint32_t flags){assert(test_uart_primask);u->pending_flags&=~flags;u->clear_calls++;}
void test_uart_flush(UART_HandleTypeDef *u,uint32_t request){assert(test_uart_primask&&request==UART_RXDATA_FLUSH_REQUEST);u->flush_calls++;}
DMA_HandleTypeDef hdma_usart1_rx,hdma_usart1_tx;
static unsigned faults,tx_complete,rx_calls,receive_starts;
static HAL_StatusTypeDef start_result=HAL_OK,tx_result=HAL_OK;
static unsigned expected_board_faults(unsigned count) {
  return RL_REMOTE_ENABLED?0:count;
}
static uint8_t captured[2048];static unsigned count;
static const uint8_t *dma_owned;static unsigned dma_size;
void RLBoard_SerialRxISR(const uint8_t *p,uint32_t size) {
  assert(count+size<=sizeof(captured));memcpy(captured+count,p,size);count+=size;rx_calls++;
}
void RLBoard_SerialFaultISR(void) {faults++;}
void RLBoard_SerialTxCompleteISR(void) {tx_complete++;}
HAL_StatusTypeDef HAL_UARTEx_ReceiveToIdle_DMA(UART_HandleTypeDef *uart,uint8_t *data,uint16_t size) {
  /* Match real HAL: pending ORE can abort reception immediately as EIE is set. */
  if(uart->pending_flags&UART_CLEAR_OREF){uart->ErrorCode=HAL_UART_ERROR_ORE;HAL_UART_ErrorCallback(uart);return HAL_ERROR;}
  uart->ErrorCode=0;

#if RL_REMOTE_ENABLED
  if(uart==&huart5){assert(data==UART5_data.rev_data&&size==36);remote_starts++;return remote_start_result;}
#endif
  assert(uart==&huart1&&data==UART1_data.rev_data&&size==UART_BUFFER_SIZE);
  assert(uart->hdmarx==&hdma_usart1_rx);hdma_usart1_rx.remaining=size;receive_starts++;return start_result;
}
HAL_StatusTypeDef HAL_UART_Transmit_DMA(UART_HandleTypeDef *uart,const uint8_t *data,uint16_t size) {
  assert(uart==&huart1);
  if(uart->gState!=HAL_UART_STATE_READY)return HAL_BUSY;
  if(tx_result==HAL_OK) {uart->gState=HAL_UART_STATE_BUSY_TX;dma_owned=data;dma_size=size;}
  return tx_result;
}
#if RL_REMOTE_ENABLED
HAL_StatusTypeDef HAL_UART_AbortReceive(UART_HandleTypeDef *uart) {
  assert(uart==&huart5&&!test_uart_primask);
  remote_aborts++;
  return remote_abort_result;
}
static uint32_t remote_command(RLRemoteState *remote,unsigned sw,RLCommand *command) {
  uint8_t rc[18]={0};rc[1]=4;rc[2]=32;rc[4]=1;rc[5]=(uint8_t)(0xc8U|(sw<<4));rc[17]=4;
  memcpy(UART5_data.rev_data,rc,18);
  HAL_UARTEx_RxEventCallback(&huart5,18);
  RLRemoteRx snapshot=rl_remote_rx;
  return rl_remote_command(remote,&DT7_data,&snapshot,now_us,CAR_NONE,CAR_NONE,command);
}
#endif
static void reset(void) {
  huart1=(UART_HandleTypeDef){.hdmarx=&hdma_usart1_rx,.hdmatx=&hdma_usart1_tx};
  hdma_usart1_rx.disabled=hdma_usart1_tx.disabled=0;count=rx_calls=0;start_result=HAL_OK;Uart_Init();
}
static void event(unsigned actual_position,unsigned reported_size) {
  hdma_usart1_rx.remaining=actual_position?UART_BUFFER_SIZE-actual_position:UART_BUFFER_SIZE;
  HAL_UARTEx_RxEventCallback(&huart1,(uint16_t)reported_size);
}
int main(void) {
  reset();assert(!faults&&receive_starts==1&&UART1_data.Uart_status==HAL_OK);
  assert(huart1.clear_calls==1&&huart1.flush_calls==1&&!test_uart_primask);
  huart1.pending_flags=UART_CLEAR_OREF|UART_CLEAR_NEF|UART_CLEAR_PEF|UART_CLEAR_FEF;
#if RL_REMOTE_ENABLED
  huart5.pending_flags=UART_CLEAR_OREF;
#endif
  unsigned startup_faults=faults;Uart_Init();assert(faults==startup_faults&&!huart1.pending_flags);
#if RL_REMOTE_ENABLED
  assert(!huart5.pending_flags&&UART5_data.Uart_status==HAL_OK&&rl_uart_debug.uart5_startup_clears==1);
#endif
  assert(rl_uart_debug.uart1_startup_clears==1&&rl_uart_debug.first_reason==0&&!test_uart_primask);
  assert(UART1_data.huart==&huart1&&UART1_data.hdma_usart_rx==&hdma_usart1_rx&&UART1_data.hdma_usart_tx==&hdma_usart1_tx);
  assert(!hdma_usart1_rx.disabled); /* circular RX HT must remain enabled */
  for(unsigned i=0;i<UART_BUFFER_SIZE;i++)UART1_data.rev_data[i]=(uint8_t)i;
  event(24,24);assert(count==24);event(24,24);assert(count==24); /* duplicate IDLE */
  event(128,128);assert(count==128);event(0,256);assert(count==256);event(20,20);assert(count==276);
  event(20,256);assert(count==276); /* delayed TC after IDLE must not duplicate a cycle */
  event(180,128);assert(count==436); /* delayed HT uses live cursor */
  event(75,256);assert(count==587);
  for(unsigned i=0;i<count;i++)assert(captured[i]==(uint8_t)i);
  UART_HandleTypeDef other={0};unsigned before=rx_calls;
  HAL_UARTEx_RxEventCallback(&other,10);HAL_UART_TxCpltCallback(&other);HAL_UART_ErrorCallback(&other);
  assert(rx_calls==before&&!faults&&!tx_complete);

  /* Commands survive packet splits across circular DMA boundary. */
  reset();uint8_t packet[24]={ 'R','L','C','1',42,0,0,0 };
  uint32_t crc=rl_crc32(packet,20);memcpy(packet+20,&crc,4);
  for(unsigned i=0;i<250;i++)UART1_data.rev_data[i]=0;
  event(128,128);event(250,250);count=0;
  memcpy(UART1_data.rev_data+250,packet,6);event(0,256);
  memcpy(UART1_data.rev_data,packet+6,18);event(18,18);assert(count==24&&!memcmp(captured,packet,24));
  RLLink link={0};RLCommand command={0};unsigned accepted=0;
  for(unsigned i=0;i<count;i++)accepted+=rl_link_byte(&link,captured[i],1234,&command);
  assert(accepted==1&&command.sequence==42&&command.flags==0);

  uint8_t frame[176]={0},second[176]={1};
  assert(UART_SendDataChecked(&UART1_data,frame,sizeof(frame))==HAL_OK);
  assert(dma_owned==frame&&dma_size==176&&hdma_usart1_tx.disabled==DMA_IT_HT);
  assert(UART_SendDataChecked(&UART1_data,second,sizeof(second))==HAL_BUSY&&!faults);
  assert(dma_owned==frame); /* no blocking wait or takeover while DMA owns first frame */
  huart1.gState=HAL_UART_STATE_READY;HAL_UART_TxCpltCallback(&huart1);assert(tx_complete==1);
  assert(UART_SendDataChecked(&UART1_data,second,sizeof(second))==HAL_OK&&dma_owned==second);
  huart1.gState=HAL_UART_STATE_READY;tx_result=HAL_ERROR;
  assert(UART_SendDataChecked(&UART1_data,frame,sizeof(frame))==HAL_ERROR&&faults==expected_board_faults(1));tx_result=HAL_OK;
  HAL_UART_ErrorCallback(&huart1);assert(faults==expected_board_faults(2)&&UART1_data.Uart_status==HAL_ERROR);
  before=count;event(40,40);assert(count==before); /* RX error never silently resumes command acceptance */
  reset();event(0,257);assert(faults==expected_board_faults(3)&&!count);
  reset();hdma_usart1_rx.remaining=257;HAL_UARTEx_RxEventCallback(&huart1,1);assert(faults==expected_board_faults(4)&&!count);
  start_result=HAL_ERROR;Uart_Init();assert(faults==expected_board_faults(5)&&UART1_data.Uart_status==HAL_ERROR);
#if RL_REMOTE_ENABLED
  start_result=HAL_OK;Uart_Init();assert(UART5_data.huart==&huart5&&UART5_data.hdma_usart_rx==&hdma_uart5_rx);
  assert(!UART5_data.hdma_usart_tx&&hdma_uart5_rx.disabled==DMA_IT_HT);
  /* Encode centered channels and switches, using the actual UART5 DMA buffer. */
  uint8_t rc[18]={0};rc[1]=4;rc[2]=32;rc[4]=1;rc[5]=0xD8;rc[17]=4;
  memcpy(UART5_data.rev_data,rc,18);unsigned rs=remote_starts;
  HAL_UARTEx_RxEventCallback(&huart5,18);assert(rl_remote_rx.valid&&DT7_data.rc.ch[0]==0&&remote_starts==rs+1);
  HAL_UARTEx_RxEventCallback(&huart5,17);assert(!rl_remote_rx.valid&&remote_starts==rs+2);
  memcpy(UART5_data.rev_data,rc,18);HAL_UARTEx_RxEventCallback(&huart5,18);assert(rl_remote_rx.valid);
  RLRemoteState remote;RLCommand remote_request;
  rl_remote_init(&remote);
  remote_command(&remote,RC_SW_DOWN,&remote_request);
  now_us+=RL_REMOTE_STOP_HOLD_US;remote_command(&remote,RC_SW_DOWN,&remote_request);
  now_us+=2000;remote_command(&remote,RC_SW_MID,&remote_request);
  assert(remote.active&&remote_request.flags==3);
  for(unsigned repeat=0;repeat<4;repeat++) {
    huart5.ErrorCode=HAL_UART_ERROR_ORE;HAL_UART_ErrorCallback(&huart5);
    assert(!rl_remote_rx.valid&&!faults&&rl_uart_debug.first_port==5&&rl_uart_debug.first_error_code==HAL_UART_ERROR_ORE);
    assert(remote_command(&remote,RC_SW_MID,&remote_request)==CAR_REMOTE_LOST);
    assert(!remote_request.flags&&!remote.active&&rl_remote_debug.last_trip==CAR_REMOTE_LOST);
    unsigned ab=remote_aborts;rs=remote_starts;
    now_us+=49999;UART_ServiceRemoteRx();assert(remote_aborts==ab&&remote_starts==rs);
    now_us++;
    if(!repeat) {
      remote_abort_result=HAL_TIMEOUT;
      UART_ServiceRemoteRx();assert(remote_aborts==ab+1&&remote_starts==rs&&!rl_remote_rx.valid);
      remote_abort_result=HAL_OK;now_us+=50000;
    }
    UART_ServiceRemoteRx();
    assert(remote_starts==rs+1&&!rl_remote_rx.valid&&rl_uart_debug.uart5_rx_restarts==repeat+1);
    now_us+=2000;remote_command(&remote,RC_SW_MID,&remote_request);
    assert(rl_remote_rx.valid&&!remote_request.flags&&!remote.active);
    now_us+=RL_REMOTE_STOP_HOLD_US;remote_command(&remote,RC_SW_MID,&remote_request);
    assert(!remote_request.flags&&!remote.active);
    now_us+=2000;remote_command(&remote,RC_SW_DOWN,&remote_request);
    now_us+=RL_REMOTE_STOP_HOLD_US;remote_command(&remote,RC_SW_DOWN,&remote_request);
    now_us+=2000;remote_command(&remote,RC_SW_MID,&remote_request);
    assert(remote.active&&remote_request.flags==3);
  }
  remote_start_result=HAL_ERROR;Uart_Init();assert(!faults&&!rl_remote_rx.valid);
  puts("UART5 actual BSP tested: four UART failures recover RX; no command until a fresh manual rearm");
#endif
  puts("UART1 transport tests passed: original UART1_data, circular/IDLE/HT/TC ordering, wrap, CRC stream, DMA ownership, nonblocking busy and fault latch");
}
