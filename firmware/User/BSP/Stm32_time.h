#ifndef STM32_TIME_H
#define STM32_TIME_H
#include <stdint.h>
uint32_t Get_SysTime_ms(void);
uint32_t Get_SysTime_us(void);
float Get_SysTime_s(void);
void TIM_Count_100kHz(void);
#endif
