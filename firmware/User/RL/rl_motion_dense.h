#pragma once
/* Same FP32 weights/order; CPU-only DTCM cache, never a DMA source. */
#define RL_MOTION_RESIDENT_ROWS 60
#define RL_MOTION_WIDTH 460
void rl_motion_dense_prepare(const float *residual_weights);
void rl_motion_dense0(const float *weights,const float *bias,const float *input,float *output,int recovery);
