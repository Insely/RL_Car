#include "rl_protocol.h"
#include "rl_config.h"
#include <math.h>
#include <string.h>
uint32_t rl_crc32(const uint8_t *data, size_t size) {
  uint32_t crc = 0xffffffffU;
  for (size_t i=0;i<size;i++) {
    crc ^= data[i];
    for (int b=0;b<8;b++) crc=(crc>>1)^((0U-(crc&1U))&0xedb88320U);
  }
  return ~crc;
}
static uint32_t u32(const uint8_t *p) { return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
/* 逐字节解析主机控制帧。只有完整通过校验的帧才提交，超时判断使用实际到达时间。 */
int rl_link_byte(RLLink *link, uint8_t byte, uint32_t arrival_us, RLCommand *out) {
  link->bytes[link->used++] = byte;
  while (link->used >= 4 && memcmp(link->bytes,"RLC1",4)) {
    memmove(link->bytes,link->bytes+1,--link->used);
  }
  if (link->used != RL_COMMAND_BYTES) return 0;
  const uint8_t *p=link->bytes;
  RLCommand c={.sequence=u32(p+4),.flags=u32(p+16),.time_us=arrival_us};
  memcpy(&c.forward,p+8,4); memcpy(&c.turn,p+12,4);
  int valid=rl_crc32(p,20)==u32(p+20) && isfinite(c.forward) && isfinite(c.turn) && !(c.flags&~15U) && (c.flags&12U)!=12U;
  /* 带运行标志的帧必须更新序号。停止帧可以直接进入后续停机流程。 */
  if (valid && c.flags && link->have_sequence && (int32_t)(c.sequence-link->last_sequence)<=0) valid=0;
  if (valid) {
    link->last_sequence=c.sequence;link->have_sequence=1;*out=c;link->used=0;return 1;
  }
  /* Retain the suffix to recover after a corrupted/inserted byte. */
  memmove(link->bytes,link->bytes+1,RL_COMMAND_BYTES-1);link->used=RL_COMMAND_BYTES-1;
  return 0;
}
/* 将左右 C620 电流写到 CAN 0x200 的前两组有符号大端字段，其他通道填零。 */
void rl_pack_currents(const int16_t current[2], uint8_t out[8]) {
  memset(out,0,8);
  for (unsigned i=0;i<2;i++) { uint16_t v=(uint16_t)current[i];out[2*i]=(uint8_t)(v>>8);out[2*i+1]=(uint8_t)v; }
}
int16_t rl_c620_rpm(const uint8_t p[8]) { return (int16_t)(((uint16_t)p[2]<<8)|p[3]); }
void rl_sensor_to_body(const float sensor[3], float body[3]) {
  float x=sensor[0],y=sensor[1],z=sensor[2];body[0]=y;body[1]=-x;body[2]=z;
}

_Static_assert(RL_LEFT_WHEEL_FEEDBACK_SIGN==1 || RL_LEFT_WHEEL_FEEDBACK_SIGN==-1,"invalid left feedback direction");
_Static_assert(RL_RIGHT_WHEEL_FEEDBACK_SIGN==1 || RL_RIGHT_WHEEL_FEEDBACK_SIGN==-1,"invalid right feedback direction");
void rl_wheel_rpm_to_body_rad_s(const int16_t rpm[2], float rad_s[2]) {
  const float rpm_to_rad_s=6.283185307179586f/60.0f;
  rad_s[0]=rpm[0]*rpm_to_rad_s*RL_LEFT_WHEEL_FEEDBACK_SIGN;
  rad_s[1]=rpm[1]*rpm_to_rad_s*RL_RIGHT_WHEEL_FEEDBACK_SIGN;
}
