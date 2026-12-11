/* Call before enabling motors. The board clock hook only measures inference. */
#include <stdint.h>
#include <string.h>
#include "rl_fast_math.h"
#include "rl_motion_dense.h"
#define ACTOR_MOTION_DENSE0 rl_motion_dense0
#define ACTOR_MOTION_TANHF rl_fast_tanhf
#include "actor.h"
#include "board_selftest_vectors.h"
volatile uint32_t rl_actor_selftest_max_us,rl_actor_selftest_motion_max_us;
__attribute__((weak)) uint32_t actor_selftest_clock(void) {return 0;}
static int timed_predict(const float *input,float *action) {
  uint32_t start=actor_selftest_clock();
  int ok=actor_predict(input,action);uint32_t elapsed=actor_selftest_clock()-start;
  if(elapsed>rl_actor_selftest_max_us)rl_actor_selftest_max_us=elapsed;
  if(fabsf(input[449])>.3f&&elapsed>rl_actor_selftest_motion_max_us)rl_actor_selftest_motion_max_us=elapsed;
  return ok;
}
/* 固定向量校验本机推理结果和导出参考值的差异，自检结果参与后续使能判断。 */
int actor_board_selftest(float *maximum_error) {
  rl_motion_dense_prepare(ACTOR_RES_W0); /* Exclude the one-time startup copy from inference timing. */
  float peak=0, action[2];
  for(int sample=0;sample<BOARD_SELFTEST_CASES;sample++) {
    if(!timed_predict(&BOARD_SELFTEST_INPUT[sample*ACTOR_OBSERVATION_DIM],action)) return 0;
    for(int j=0;j<2;j++) {
      float error=fabsf(action[j]-BOARD_SELFTEST_EXPECTED[sample*2+j]);
      if(!isfinite(error)) return 0;
      if(error>peak) peak=error;
    }
  }
  /* Explicitly execute full-speed ground/recovery/air branches before ARM.
   * These extra inputs profile execution only; equality comes from vectors above. */
  float input[ACTOR_OBSERVATION_DIM];
  for(int direction=-1;direction<=1;direction+=2)for(int recovery=0;recovery<2;recovery++)for(int air=0;air<2;air++) {
    memcpy(input,ACTOR_MEAN,sizeof(input));input[449]=(float)direction;input[450]=1.5f;
    input[455]=(float)recovery;input[459]=(float)air;
    if(!timed_predict(input,action))return 0;
  }
  if(maximum_error) *maximum_error=peak;
  return peak<0.00002f;
}
