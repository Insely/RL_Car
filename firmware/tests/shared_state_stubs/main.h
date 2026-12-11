#pragma once
#include <stdint.h>
#define ACC_INT_Pin (1U<<10)
#define GYRO_INT_Pin (1U<<12)
static inline uint32_t __get_PRIMASK(void) { return 0; }
static inline void __disable_irq(void) {}
static inline void __set_PRIMASK(uint32_t state) { (void)state; }
#ifndef PACKED_STRUCT
#define PACKED_STRUCT(name) struct __attribute__((packed)) name
#endif
