#define _POSIX_C_SOURCE 200809L
#include "pack.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  void *allocated, *data;
  int64_t offset, size, stride;
} M1;
typedef struct {
  float *allocated, *data;
  int64_t offset, size[2], stride[2];
} M2;
typedef struct {
  float *allocated, *data;
  int64_t offset, size[4], stride[4];
} M4;
typedef struct {
  M2 output;
  M4 state;
} GdrResult;
typedef struct {
  M2 qkv, z;
} DenseResult;
typedef void (*MoeFn)(M2 *, M2 *, M1 *, M1 *, M1 *, M1 *);
typedef void (*GdrFn)(GdrResult *, M2 *, M2 *, M2 *, M2 *, M2 *, M4 *, M2 *,
                      M1 *);
typedef void (*DenseFn)(DenseResult *, M2 *, M1 *);
#include "kernels.h"

enum { HIDDEN = 2048, INTER = 512, EXPERTS = 256, TOPK = 8, THREADS = 8 };
enum { WARMUP = 10, SAMPLES = 50, ITERATIONS = WARMUP + SAMPLES };
enum { GDR_HV = 32, GDR_DIM = 128, GDR_STATE = GDR_HV * GDR_DIM * GDR_DIM };
enum { CACHE_TARGET_BYTES = 200000000, COPY_BYTES = 62900000 };
static const int widths[] = {1, 2, 3, 4, 8};
static const int dense_widths[] = {1, 4, 8};
static volatile unsigned checksum;

void buddy_arena_reset(void);

static void *buffer(size_t bytes) {
  void *p = NULL;
  if (posix_memalign(&p, 128, bytes) != 0) {
    fputs("Could not allocate benchmark buffers\n", stderr);
    exit(1);
  }
  return p;
}

static M1 vector(void *p, size_t length) {
  return (M1){p, p, 0, (int64_t)length, 1};
}

static M2 matrix(float *p, int rows, int columns) {
  return (M2){p, p, 0, {rows, columns}, {columns, 1}};
}

static M4 state_view(float *p) {
  return (M4){p,
              p,
              0,
              {1, GDR_HV, GDR_DIM, GDR_DIM},
              {GDR_STATE, GDR_DIM * GDR_DIM, GDR_DIM, 1}};
}

static double now_ms(void) {
  struct timespec value;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0)
    exit(1);
  return (double)value.tv_sec * 1000.0 + (double)value.tv_nsec / 1000000.0;
}

static void sample(const char *kind, int width, int iteration, double start) {
  double elapsed = now_ms() - start;
  if (iteration >= WARMUP)
    printf("%s,%d,%d,%.9f\n", kind, width, iteration - WARMUP + 1, elapsed);
}

static void check_output(float value) {
  if (!isfinite(value)) {
    fputs("Non-finite kernel output\n", stderr);
    exit(1);
  }
}

static void run_moe(void) {
  const size_t gate_size = packed_bytes(HIDDEN, 2 * INTER);
  const size_t down_size = packed_bytes(INTER, HIDDEN);
  const size_t gate_bank = (EXPERTS + 1) * gate_size;
  const size_t down_bank = (EXPERTS + 1) * down_size;
  uint8_t *gate = buffer(2 * gate_bank), *down = buffer(2 * down_bank);
  uint16_t *router = buffer(sizeof(uint16_t) * HIDDEN * EXPERTS);
  float *input = buffer(8 * HIDDEN * sizeof(float));
  float *shared_gate = buffer(HIDDEN * sizeof(float));

  for (int bank = 0; bank < 2; ++bank) {
    for (int e = 0; e <= EXPERTS; ++e) {
      uint32_t seed = (uint32_t)((bank * (EXPERTS + 1) + e + 1) * 79);
      pack_random_ime(gate + bank * gate_bank + e * gate_size, HIDDEN,
                      2 * INTER, seed);
      pack_random_ime(down + bank * down_bank + e * down_size, INTER, HIDDEN,
                      seed + 1);
    }
  }
  memset(router, 0, sizeof(uint16_t) * HIDDEN * EXPERTS);
  for (int e = 0; e < EXPERTS; ++e)
    router[e * EXPERTS + e] = 0x3f80;
  for (int c = 0; c < HIDDEN; ++c)
    shared_gate[c] = 0.0001f * (float)((c % 19) - 9);

  M1 wr = vector(router, 2 * HIDDEN * EXPERTS),
     sg = vector(shared_gate, HIDDEN);
  for (size_t j = 0; j < sizeof(widths) / sizeof(widths[0]); ++j) {
    int width = widths[j], unique = routed_experts[j];
    M2 x = matrix(input, width, HIDDEN);
    for (int i = 0; i < ITERATIONS; ++i) {
      for (int p = 0; p < width * HIDDEN; ++p)
        input[p] = (float)((p * 31 + i * 7) % 59 - 29) * 0.002f;
      for (int row = 0; row < width; ++row) {
        for (int k = 0; k < TOPK; ++k) {
          int slot = (row * TOPK + k) % unique;
          int expert = (i * 23 + slot * 17) % EXPERTS;
          input[row * HIDDEN + expert] = 1.0f;
        }
      }
      M1 gu = vector(gate + (i % 2) * gate_bank, gate_bank);
      M1 dn = vector(down + (i % 2) * down_bank, down_bank);
      M2 output;
      buddy_arena_reset();
      double start = now_ms();
      moe_funcs[j](&output, &x, &wr, &gu, &dn, &sg);
      sample("moe", width, i, start);
      check_output(output.data[output.offset]);
    }
  }
  free(shared_gate);
  free(input);
  free(router);
  free(gate);
  free(down);
}

static void run_gdr(void) {
  const size_t state_bytes = (size_t)GDR_STATE * sizeof(float);
  const int copies = CACHE_TARGET_BYTES / state_bytes + 1;
  float *states = buffer(copies * state_bytes);
  float q[8 * 2048], k[8 * 2048], v[8 * 4096], z[8 * 4096];
  float g[8 * GDR_HV], beta[8 * GDR_HV], norm[GDR_DIM];
  for (size_t i = 0; i < copies * (size_t)GDR_STATE; ++i)
    states[i] = (float)((int)(i % 257) - 128) * 0.00001f;
  for (int i = 0; i < 8 * 2048; ++i) {
    q[i] = (float)((i % 59) - 29) * 0.002f;
    k[i] = (float)((i % 53) - 26) * 0.002f;
  }
  for (int i = 0; i < 8 * 4096; ++i) {
    v[i] = (float)((i % 61) - 30) * 0.001f;
    z[i] = (float)((i % 47) - 23) * 0.001f;
  }
  for (int i = 0; i < 8 * GDR_HV; ++i) {
    g[i] = -0.05f;
    beta[i] = 0.25f;
  }
  for (int i = 0; i < GDR_DIM; ++i)
    norm[i] = 1.0f;
  M1 n = vector(norm, GDR_DIM);
  for (size_t j = 0; j < sizeof(widths) / sizeof(widths[0]); ++j) {
    int w = widths[j];
    M2 Q = matrix(q, w, 2048), K = matrix(k, w, 2048);
    M2 V = matrix(v, w, 4096), Z = matrix(z, w, 4096);
    M2 G = matrix(g, w, GDR_HV), B = matrix(beta, w, GDR_HV);
    for (int i = 0; i < ITERATIONS; ++i) {
      size_t index = (j * ITERATIONS + i) % copies;
      M4 state = state_view(states + index * GDR_STATE);
      GdrResult output;
      buddy_arena_reset();
      double start = now_ms();
      gdr_funcs[j](&output, &Q, &K, &V, &G, &B, &state, &Z, &n);
      sample("gdr", w, i, start);
      check_output(output.output.data[output.output.offset]);
    }
  }
  free(states);
}

static void run_dense(void) {
  const size_t bank_size = packed_bytes(HIDDEN, 8192 + 4096);
  const int copies = CACHE_TARGET_BYTES / bank_size + 1;
  uint8_t *weights = buffer(copies * bank_size);
  for (int i = 0; i < copies; ++i)
    pack_random_rvv(weights + i * bank_size, HIDDEN, 8192 + 4096,
                    (uint32_t)(i + 1) * 5741);
  float input[8 * HIDDEN];
  for (int i = 0; i < 8 * HIDDEN; ++i)
    input[i] = (float)((i % 61) - 30) * 0.02f;
  for (size_t j = 0; j < sizeof(dense_widths) / sizeof(dense_widths[0]); ++j) {
    int width = dense_widths[j];
    M2 x = matrix(input, width, HIDDEN);
    for (int i = 0; i < ITERATIONS; ++i) {
      M1 w = vector(weights + (i % copies) * bank_size, bank_size);
      DenseResult output;
      buddy_arena_reset();
      double start = now_ms();
      dense_funcs[j](&output, &x, &w);
      sample("dense_rvv", width, i, start);
      check_output(output.qkv.data[output.qkv.offset]);
      check_output(output.z.data[output.z.offset]);
    }
  }
  free(weights);
}

static void run_copy(void) {
  const int copies = CACHE_TARGET_BYTES / COPY_BYTES + 1;
  uint8_t *src = buffer((size_t)copies * COPY_BYTES);
  uint8_t *dst = buffer((size_t)copies * COPY_BYTES);
  memset(src, 17, (size_t)copies * COPY_BYTES);
  memset(dst, 0, (size_t)copies * COPY_BYTES);
  for (int i = 0; i < ITERATIONS; ++i) {
    size_t base = (size_t)(i % copies) * COPY_BYTES;
    size_t slice = COPY_BYTES / THREADS;
    buddy_arena_reset();
    double start = now_ms();
#pragma omp parallel for num_threads(THREADS)
    for (uint64_t t = 0; t < THREADS; ++t) {
      size_t offset = base + t * slice;
      memcpy(dst + offset, src + offset, slice);
    }
    sample("copy_ms", 8, i, start);
    checksum += dst[base] + dst[base + COPY_BYTES - 1];
  }
  if (checksum != ITERATIONS * 34)
    exit(1);
  free(dst);
  free(src);
}

int main(void) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  puts("kernel,width,sample,ms");
  run_moe();
  run_gdr();
  run_dense();
  run_copy();
  return 0;
}
