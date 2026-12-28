#ifndef QWEN4_BENCH_PACK_H
#define QWEN4_BENCH_PACK_H

#include <stddef.h>
#include <stdint.h>

size_t packed_bytes(int rows, int columns);
void pack_random_rvv(uint8_t *out, int rows, int columns, uint32_t seed);
void pack_random_ime(uint8_t *out, int rows, int columns, uint32_t seed);

#endif
