#pragma once
#include <stddef.h>
#include <stdint.h>
#define RL_COMMAND_BYTES 24U
#define RL_CMD_ARM 1U
#define RL_CMD_DEADMAN 2U
#define RL_CMD_BENCH 4U /* forward/turn fields become raw left/right amperes */
#define RL_CMD_DIAGNOSTIC 8U /* inference only; never a motor enable */
typedef struct { uint32_t sequence, flags, time_us; float forward, turn; } RLCommand;
typedef struct { uint8_t bytes[RL_COMMAND_BYTES]; unsigned used; uint32_t last_sequence; int have_sequence; } RLLink;
uint32_t rl_crc32(const uint8_t *data, size_t size);
int rl_link_byte(RLLink *link, uint8_t byte, uint32_t arrival_us, RLCommand *out);
void rl_pack_currents(const int16_t current[2], uint8_t out[8]);
void rl_sensor_to_body(const float sensor[3], float body[3]);
int16_t rl_c620_rpm(const uint8_t frame[8]);

/* Preserve raw DJI RPM; convert once to policy left/right forward-positive rad/s. */
void rl_wheel_rpm_to_body_rad_s(const int16_t rpm[2], float rad_s[2]);
