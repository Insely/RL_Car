#include "Stm32_time.h"
#include "tim.h"
uint32_t Get_SysTime_ms(void) { return HAL_GetTick(); }
uint32_t Get_SysTime_us(void) { return __HAL_TIM_GET_COUNTER(&htim2); }
float Get_SysTime_s(void) { return HAL_GetTick() * 0.001f; }
/* TIM2 is free-running at 1 MHz; no synthetic software tick is accumulated. */
void TIM_Count_100kHz(void) {}
