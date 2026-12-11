#include "BMI088Middleware.h"
#include "spi.h"
#include "tim.h"
static int transfer_error;
void BMI088_GPIO_init(void) {}
void BMI088_com_init(void) {}
void BMI088_transfer_clear(void) { transfer_error = 0; }
int BMI088_transfer_ok(void) { return !transfer_error; }
void BMI088_delay_us(uint16_t us) {
  uint32_t begin=__HAL_TIM_GET_COUNTER(&htim2);
  while ((uint32_t)(__HAL_TIM_GET_COUNTER(&htim2)-begin)<us) {}

}
void BMI088_delay_ms(uint16_t ms) { while (ms--) BMI088_delay_us(1000); }
void BMI088_ACCEL_NS_L(void) { HAL_GPIO_WritePin(ACC_CS_GPIO_Port, ACC_CS_Pin, GPIO_PIN_RESET); }
void BMI088_ACCEL_NS_H(void) { HAL_GPIO_WritePin(ACC_CS_GPIO_Port, ACC_CS_Pin, GPIO_PIN_SET); }
void BMI088_GYRO_NS_L(void) { HAL_GPIO_WritePin(GYRO_CS_GPIO_Port, GYRO_CS_Pin, GPIO_PIN_RESET); }
void BMI088_GYRO_NS_H(void) { HAL_GPIO_WritePin(GYRO_CS_GPIO_Port, GYRO_CS_Pin, GPIO_PIN_SET); }
uint8_t BMI088_read_write_byte(uint8_t value) {
  uint8_t rx = 0;
  if (HAL_SPI_TransmitReceive(&hspi2, &value, &rx, 1, 1) != HAL_OK) transfer_error = 1;
  return rx;
}
