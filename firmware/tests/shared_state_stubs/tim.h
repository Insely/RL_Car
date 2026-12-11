#pragma once
#include "spi.h"
typedef struct { uint32_t CCR4; } TIM_HandleTypeDef;
extern TIM_HandleTypeDef htim3;
#define TIM_CHANNEL_4 4U
#define __HAL_TIM_SET_COMPARE(handle,channel,value) ((handle)->CCR4=(value))
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *handle,uint32_t channel);
