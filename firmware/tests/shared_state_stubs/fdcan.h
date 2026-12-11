#pragma once
#include <stdint.h>
typedef struct { uint32_t tag; } FDCAN_HandleTypeDef;
extern FDCAN_HandleTypeDef hfdcan1,hfdcan2,hfdcan3;
typedef struct { uint32_t dummy; } FDCAN_RxHeaderTypeDef;
