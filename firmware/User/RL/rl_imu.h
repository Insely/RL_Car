#pragma once
#include "rl_controller.h"
#include "rl_telemetry.h"
int RLImu_Init(void);
int RLImu_Read(RLSensors *sensors);
void RLImu_DataReadyISR(uint16_t pin, uint32_t time_us);
/* Diagnostic snapshot only; does not change control validity or refresh a sample. */
void RLImu_WriteTelemetry(RLTelemetry *telemetry, uint32_t now_us);
