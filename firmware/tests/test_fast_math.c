#include "rl_fast_math.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
  float peak=0;
  for(int i=-100000;i<=100000;i++) {
    float x=i*.0001f,error=fabsf(rl_fast_tanhf(x)-tanhf(x));
    if(error>peak)peak=error;
    assert(error<=2.4e-7f);
  }
  assert(signbit(rl_fast_tanhf(-0.f))&&!signbit(rl_fast_tanhf(0.f)));
  assert(rl_fast_tanhf(INFINITY)==1&&rl_fast_tanhf(-INFINITY)==-1&&isnan(rl_fast_tanhf(NAN)));
  printf("motion tanh LUT tests passed:200001points, peak absolute error %.9g, signed zero and nonfinite behavior\n",peak);
}
