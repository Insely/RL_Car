#include "rl_can_startup.h"
#include "rl_config.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  RLCanStartup g;uint32_t t=1000,rx[2]={0,0};uint8_t valid[2]={0,0};
  RLCommand arm={.flags=RL_CMD_ARM|RL_CMD_DEADMAN},stop={0};
  rl_can_startup_init(&g,1,t);assert(!g.ready&&!rl_can_startup_command_allowed(&g,&arm));
  assert(rl_can_startup_command_allowed(&g,&stop));
  assert(rl_can_startup_poll(&g,t+2000,rx,valid)==0&&!g.ready);
  valid[0]=1;rx[0]=rx[1]=t+4000;assert(rl_can_startup_poll(&g,t+4000,rx,valid)==0);
  /* Both peers must be fresh for100ms continuously, not just one packet. */
  valid[1]=1;uint32_t start=t+6000;
  for(unsigned i=0;i<50;i++) {
    rx[0]=rx[1]=start+i*2000;assert(rl_can_startup_poll(&g,rx[0],rx,valid)==0);
    assert(!g.ready&&!rl_can_startup_command_allowed(&g,&arm));
  }
  rx[0]=rx[1]=start+100000;assert(rl_can_startup_poll(&g,rx[0],rx,valid)==1);
  assert(g.ready&&rl_can_startup_command_allowed(&g,&arm));
  /* A runtime dropout cannot be mistaken for startup or clear a runtime fault. */
  valid[0]=0;assert(rl_can_startup_poll(&g,rx[0]+20000,rx,valid)==1);
  /* Freshness break resets the entire stable window. */
  t=100000;rl_can_startup_init(&g,1,t);valid[0]=valid[1]=1;rx[0]=rx[1]=t;
  assert(rl_can_startup_poll(&g,t,rx,valid)==0);
  rx[0]=t+10000;rx[1]=t;assert(rl_can_startup_poll(&g,t+10000,rx,valid)==0&&!g.stable);
  rx[0]=rx[1]=t+12000;assert(rl_can_startup_poll(&g,t+12000,rx,valid)==0);
  for(unsigned i=1;i<=50;i++) {
    rx[0]=rx[1]=t+12000+i*2000;int result=rl_can_startup_poll(&g,rx[0],rx,valid);
    assert(result==(i==50));
  }
  /* Deadline is bounded and cannot recover without reinitialization. */
  rl_can_startup_init(&g,1,t);valid[0]=valid[1]=0;
  assert(rl_can_startup_poll(&g,t+RL_CAN_STARTUP_TIMEOUT_US-1,rx,valid)==0);
  assert(rl_can_startup_poll(&g,t+RL_CAN_STARTUP_TIMEOUT_US,rx,valid)==-1&&!g.ready);
  valid[0]=valid[1]=1;rx[0]=rx[1]=t+RL_CAN_STARTUP_TIMEOUT_US+2000;
  assert(rl_can_startup_poll(&g,rx[0],rx,valid)==-1&&!g.ready);
  /* Reject future timestamp; unsigned timer wrap is supported. */
  rl_can_startup_init(&g,1,t);rx[0]=rx[1]=t+1;assert(rl_can_startup_poll(&g,t,rx,valid)==0&&!g.stable);
  t=0xffff0000U;rl_can_startup_init(&g,1,t);
  for(unsigned i=0;i<=50;i++) {
    uint32_t now=t+i*2000;rx[0]=rx[1]=now;
    assert(rl_can_startup_poll(&g,now,rx,valid)==(i==50));
  }
  /* Warm reset preserves the existing immediate zero-command path. */
  rl_can_startup_init(&g,0,100);assert(g.ready&&rl_can_startup_command_allowed(&g,&arm));
  valid[0]=valid[1]=0;assert(rl_can_startup_poll(&g,100,rx,valid)==1);
  puts("CAN startup tests passed: cold noTX/noARM,dual fresh100ms,reset window,3s timeout latch,wrap/future-time,warm immediate and runtime gate stable");
}
