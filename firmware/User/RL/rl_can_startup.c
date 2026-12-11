#include "rl_can_startup.h"
#include "rl_config.h"
#include <string.h>
/* 冷启动等待两侧电调反馈稳定，暖复位可直接进入常规逐拍反馈检查。 */
void rl_can_startup_init(RLCanStartup *g,int cold,uint32_t now) {
  memset(g,0,sizeof(*g));g->cold_start=cold!=0;g->started_us=now;g->ready=!cold;
}
int rl_can_startup_poll(RLCanStartup *g,uint32_t now,const uint32_t feedback[2],const uint8_t valid[2]) {
  if(g->failed)return -1;
  if(g->ready)return 1;
  if((uint32_t)(now-g->started_us)>=RL_CAN_STARTUP_TIMEOUT_US){g->failed=1;g->stable=0;return -1;}
  for(unsigned i=0;i<2;i++) {
    int32_t age=(int32_t)(now-feedback[i]);
    if(!valid[i]||age<0||(uint32_t)age>RL_SENSOR_TIMEOUT_US){g->stable=0;return 0;}
  }
  /* 任一侧反馈失效都会重新开始稳定计时，两侧需在同一个连续窗口内有效。 */
  if(!g->stable){g->stable=1;g->stable_since_us=now;}
  if((uint32_t)(now-g->stable_since_us)>=RL_CAN_STARTUP_STABLE_US)g->ready=1;
  return g->ready?1:0;
}
int rl_can_startup_command_allowed(const RLCanStartup *g,const RLCommand *command) {
  return g->ready || !(command->flags&RL_CMD_ARM);
}
