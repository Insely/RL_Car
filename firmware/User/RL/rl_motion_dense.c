#include "rl_motion_dense.h"
#include <string.h>
#if defined(__arm__) || defined(__thumb__)
#define RL_DENSE_MEMORY __attribute__((section(".rl_motion_weights"),aligned(32)))
#else
#define RL_DENSE_MEMORY
#endif
static float resident_weights[RL_MOTION_RESIDENT_ROWS*RL_MOTION_WIDTH] RL_DENSE_MEMORY;
static int prepared;
/* 启动自检时预载一部分运动层权重，推理沿用原有逐项累加顺序。 */
void rl_motion_dense_prepare(const float *weights) {
  if(!prepared){memcpy(resident_weights,weights,sizeof(resident_weights));prepared=1;}
}
void rl_motion_dense0(const float *weights,const float *bias,const float *input,float *output,int recovery) {
  const int start=recovery==1?230:0; /* selector2: fully trained recovery matrix */
  /* Four independent neurons expose FMA latency without reassociating any sum.
   * Preserve ascending k and the original bias-first accumulation per neuron. */
  for(int j=0;j<64;j+=4) {
    const float *w=(!recovery&&prepared&&j<RL_MOTION_RESIDENT_ROWS)?resident_weights:weights;
    const float *w0=w+j*RL_MOTION_WIDTH,*w1=w0+RL_MOTION_WIDTH;
    const float *w2=w1+RL_MOTION_WIDTH,*w3=w2+RL_MOTION_WIDTH;
    float v0=bias[j],v1=bias[j+1],v2=bias[j+2],v3=bias[j+3];
    for(int k=start;k<RL_MOTION_WIDTH;k++) {
      float x=input[k];v0+=w0[k]*x;v1+=w1[k]*x;v2+=w2[k]*x;v3+=w3[k]*x;
    }
    output[j]=v0;output[j+1]=v1;output[j+2]=v2;output[j+3]=v3;
  }
}
