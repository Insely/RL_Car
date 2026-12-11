/* Two-wheel RL task setup. The former gimbal/shooter/board-link tasks are excluded. */
#include "FreeRTOS.h"
#include "task.h"
#include "cmsis_os2.h"
#include "main.h"
#include "rl_board.h"
static StaticTask_t control_cb,log_cb;
/* CPU-only stack: SPI2 is polled and CAN copies via CPU, never DMA from here. */
static uint32_t control_stack[4096] __attribute__((section(".rl_control_stack"),aligned(32)));
static uint32_t log_stack[1024];
void MX_FREERTOS_Init(void) {
  const osThreadAttr_t control={.name="RL_500Hz",.priority=osPriorityHigh,
    .cb_mem=&control_cb,.cb_size=sizeof(control_cb),.stack_mem=control_stack,.stack_size=sizeof(control_stack)};
  const osThreadAttr_t log={.name="RL_UART1_Log",.priority=osPriorityLow,
    .cb_mem=&log_cb,.cb_size=sizeof(log_cb),.stack_mem=log_stack,.stack_size=sizeof(log_stack)};
  if (!osThreadNew(RLBoard_ControlTask,NULL,&control) || !osThreadNew(RLBoard_LogTask,NULL,&log)) Error_Handler();
}
void vApplicationStackOverflowHook(TaskHandle_t task,char *name) {
  (void)task;(void)name;taskDISABLE_INTERRUPTS();for(;;) {} /* IWDG resets; no auto-arm on reboot. */
}
void vApplicationMallocFailedHook(void) {taskDISABLE_INTERRUPTS();for(;;) {}}
