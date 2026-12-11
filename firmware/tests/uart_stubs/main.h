#pragma once
#include <stdint.h>
#define PACKED_STRUCT(name) struct __attribute__((packed)) name

extern uint32_t test_uart_primask;
static inline uint32_t __get_PRIMASK(void){return test_uart_primask;}
static inline void __disable_irq(void){test_uart_primask=1;}
static inline void __set_PRIMASK(uint32_t value){test_uart_primask=value;}
