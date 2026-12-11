#include "rl_fast_math.h"
#include <math.h>
#include "generated/rl_tanh_table.h"
/* 有限输入先按绝对值查表并线性插值，再恢复符号。表外有限输入饱和至正负一。 */
float rl_fast_tanhf(float x) {
  if(!isfinite(x))return tanhf(x);
  float a=fabsf(x);
  if(a>=10.f)return copysignf(1.f,x);
  float position=a*1024.f;unsigned i=(unsigned)position;
  float fraction=position-(float)i;
  float value=RL_TANH_TABLE[i]+fraction*(RL_TANH_TABLE[i+1]-RL_TANH_TABLE[i]);
  return copysignf(value,x);
}
