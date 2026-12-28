#include "pack.h"

enum { GROUP_SIZE = 32, RVV_TILE = 128, IME_TILE = 32 };

size_t packed_bytes(int rows, int columns) {
  return (size_t)rows * columns * 9 / 16;
}

static uint8_t random_pair(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  // The values are already quantized. Reserve -8 for the group's first row
  // so quantize_q4 selects the same positive scale when validating the pack.
  uint8_t byte = (uint8_t)x;
  if ((byte & 0x0f) == 8)
    byte |= 1;
  if ((byte >> 4) == 8)
    byte |= 0x10;
  return byte;
}

static uint8_t *scales(uint8_t *out, int columns) {
  // FP16 0x1c00 is 2^-8. Match the f16 little-endian scales in k3_w4.
  for (int c = 0; c < columns; ++c) {
    *out++ = 0x00;
    *out++ = 0x1c;
  }
  return out;
}

void pack_random_rvv(uint8_t *out, int rows, int columns, uint32_t seed) {
  // k3_w4.pack_tiles: column tile, row group, consecutive row pairs.
  for (int tile = 0; tile < columns / RVV_TILE; ++tile) {
    for (int group = 0; group < rows / GROUP_SIZE; ++group) {
      for (int pair = 0; pair < GROUP_SIZE / 2; ++pair) {
        for (int c = 0; c < RVV_TILE; ++c) {
          uint8_t byte = random_pair(&seed);
          *out++ = pair == 0 ? (byte & 0xf0) | 8 : byte;
        }
      }
      out = scales(out, RVV_TILE);
    }
  }
}

void pack_random_ime(uint8_t *out, int rows, int columns, uint32_t seed) {
  // k3_w4.pack_moe_ime's IME step tiles pair rows j and j + 16.
  // The logical gate/up column order alternates blocks of eight.
  for (int tile = 0; tile < columns / IME_TILE; ++tile) {
    for (int group = 0; group < rows / GROUP_SIZE; ++group) {
      for (int c = 0; c < IME_TILE; ++c) {
        for (int j = 0; j < GROUP_SIZE / 2; ++j) {
          uint8_t byte = random_pair(&seed);
          *out++ = j == 0 ? (byte & 0xf0) | 8 : byte;
        }
      }
      out = scales(out, IME_TILE);
    }
  }
}
