#pragma once
#include "main.h"
typedef struct { unsigned tag; } SPI_HandleTypeDef;
typedef enum { HAL_OK=0, HAL_ERROR=1 } HAL_StatusTypeDef;
extern SPI_HandleTypeDef hspi2;
HAL_StatusTypeDef HAL_SPI_TransmitReceive(SPI_HandleTypeDef *,const uint8_t *,uint8_t *,uint16_t,uint32_t);
