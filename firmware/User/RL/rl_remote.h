#pragma once
#include "DT7.h"
#include "rl_protocol.h"
#include <stdint.h>

/* RX metadata accompanies the original DT7_data. Snapshot both under IRQ lock. */
typedef struct {
  uint32_t last_us,valid_frames,bad_frames,discontinuities;
  int valid;
} RLRemoteRx;
extern volatile RLRemoteRx rl_remote_rx;
typedef struct {
  int ready,active,holding_stop,entry_valid;
  uint32_t stop_since,entry_since,last_tick,fault,last_discontinuity;
  float forward,turn;
} RLRemoteState;
/* Public Debug view, written by the control task, not used as a command source. */
typedef struct {
  uint32_t age_us,valid_frames,bad_frames,fault;
  int16_t channels[5];
  uint8_t switches[2];
  int link_ok,ready,active;
  float forward_m_s,turn_rad_s;
  /* entry_fault 是当前启动检查结果，last_trip 保留最近一次非零停机原因。 */
  uint32_t entry_fault,last_trip;
} RLRemoteDebug;
extern volatile RLRemoteDebug rl_remote_debug;
void rl_remote_receive(const uint8_t *bytes,uint32_t length,uint32_t now);
void rl_remote_rx_error(void);
void rl_remote_rx_transport_error(void);
void rl_remote_init(RLRemoteState *state);
/* Returns a latched stop reason (0 for deliberate DISARM). Always initializes cmd. */
uint32_t rl_remote_command(RLRemoteState *state,const DT7_data_s *data,
                          const RLRemoteRx *rx,uint32_t now,uint32_t car_fault,uint32_t entry_fault,
                          RLCommand *cmd);
