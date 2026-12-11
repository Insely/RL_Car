#pragma once
#include <math.h>
#include <stdint.h>
/* Keep the recorded one/two-frame high-speed spikes out of policy history, but
 * admit persistent or gradually changing real wheel motion after at most4ms.
 * The raw overspeed timer and freshness checks remain independent. */
/* accepted 保存最近一次送入策略的轮速，pending 统计尚未接受的连续突变样本。 */
static inline float rl_wheel_measurement(float *accepted,uint8_t *pending,float raw){
 if(fabsf(raw)<=60.f||fabsf(raw-*accepted)<=20.f){*pending=0;*accepted=raw;return raw;}
 if(++*pending<3)return *accepted;
 *pending=0;*accepted=raw;return raw;
}
