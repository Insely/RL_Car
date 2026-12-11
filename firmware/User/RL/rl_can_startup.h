#pragma once
#include "rl_protocol.h"
#include <stdint.h>

typedef struct {
  volatile uint32_t ready;
  uint32_t cold_start,started_us,stable_since_us,stable,failed;
} RLCanStartup;
void rl_can_startup_init(RLCanStartup *gate,int cold_start,uint32_t now);
/*1=ready,0=still waiting,-1=bounded startup failed. Runtime never auto-recovers. */
int rl_can_startup_poll(RLCanStartup *gate,uint32_t now,const uint32_t feedback_us[2],
                        const uint8_t feedback_ready[2]);
int rl_can_startup_command_allowed(const RLCanStartup *gate,const RLCommand *command);
