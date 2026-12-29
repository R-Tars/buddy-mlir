#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

enum {
  WARMUP = 10,
  SAMPLES = 50,
  ITERATIONS = WARMUP + SAMPLES,
  CACHE_TARGET_BYTES = 200000000,
  MAX_ROWS = 4,
  HEADS = 16,
  VALUE_HEADS = 32,
  GDR_DIM = 128,
  GDR_K = HEADS * GDR_DIM,
  GDR_V = VALUE_HEADS * GDR_DIM,
  GDR_STATE = GDR_V * GDR_DIM,
  CONV_C = 8192,
  CONV_TAPS = 4,
  ATTN_DIM = 256,
  ATTN_Q = HEADS * ATTN_DIM,
  ATTN_KV_HEADS = 2,
  ATTN_KV = ATTN_KV_HEADS * ATTN_DIM,
  CTX = 2048,
  CACHE = ATTN_KV * CTX,
};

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
  int64_t offset, size[3], stride[3];
} M3;
typedef struct {
  float *allocated, *data;
  int64_t offset, size[4], stride[4];
} M4;
typedef struct {
  M2 out;
  M4 state;
} GdrResult;
typedef struct {
  M2 out;
  M3 lse;
  M4 keys, values;
} AttnResult;
typedef void (*GdrFn)(GdrResult *, M2 *, M2 *, M2 *, M2 *, M2 *, M4 *, M2 *,
                      M1 *);
typedef void (*GdrKeepFn)(M2 *, M2 *, M2 *, M2 *, M2 *, M2 *, M4 *, M2 *, M1 *);
typedef void (*ConvFn)(GdrResult *, M2 *, M4 *, M2 *, M1 *);
typedef void (*ConvKeepFn)(M2 *, M2 *, M4 *, M2 *);
typedef void (*AttnFn)(AttnResult *, M2 *, M2 *, M2 *, M4 *, M4 *, M1 *, M1 *);
typedef struct {
  int dilation;
  ConvFn one;
  ConvKeepFn keep[MAX_ROWS + 1];
} ConvCase;

#include "kernels.h"

void buddy_arena_reset(void);

static float *buffer(size_t count) {
  void *p = NULL;
  if (posix_memalign(&p, 128, count * sizeof(float)) != 0) {
    fputs("Could not allocate benchmark buffers\n", stderr);
    exit(1);
  }
  return p;
}

static M1 vector(void *p, size_t n) { return (M1){p, p, 0, (int64_t)n, 1}; }

static M2 matrix(float *p, int rows, int cols) {
  return (M2){p, p, 0, {rows, cols}, {cols, 1}};
}

static M4 tensor(float *p, int a, int b, int c) {
  return (M4){p, p, 0, {1, a, b, c}, {a * b * c, b * c, c, 1}};
}

static const float *row_at(const M2 *m, int r) {
  return m->data + m->offset + r * m->stride[0];
}

static const float *lse_at(const M3 *m, int h, int r) {
  return m->data + m->offset + h * m->stride[1] + r * m->stride[2];
}

static void finite_output(const M2 *m) {
  if (!isfinite(*row_at(m, 0))) {
    fputs("Non-finite kernel output\n", stderr);
    exit(1);
  }
}

static void compare(const char *label, const float *a, const float *b,
                    size_t count, size_t offset) {
  if (memcmp(a, b, count * sizeof(float)) == 0)
    return;
  for (size_t i = 0; i < count; ++i) {
    uint32_t x, y;
    memcpy(&x, a + i, sizeof(x));
    memcpy(&y, b + i, sizeof(y));
    if (x != y) {
      fprintf(stderr, "%s different at element %zu: %08x != %08x\n", label,
              offset + i, x, y);
      exit(1);
    }
  }
}

static uint32_t rng = 1010;

static void random_fill(float *array, size_t n, float scale) {
  for (size_t i = 0; i < n; ++i) {
    rng = rng * 1664525u + 1013904223u;
    array[i] = (float)((int)(rng >> 16) - 32768) * (scale / 32768.0f);
  }
}

typedef struct {
  float *storage;
  size_t elements, copies, visits;
} Bank;

static Bank bank_create(size_t elements, size_t visits) {
  size_t copies = CACHE_TARGET_BYTES / (elements * sizeof(float)) + 1;
  if (copies < visits)
    copies = visits;
  return (Bank){buffer(copies * elements), elements, copies, visits};
}

static float *bank_at(const Bank *bank, size_t visit) {
  return bank->storage + (visit * bank->copies / bank->visits) * bank->elements;
}

static size_t bank_bytes(const Bank *bank) {
  return bank->copies * bank->elements * sizeof(float);
}

static double now_ms(void) {
  struct timespec value;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0)
    exit(1);
  return (double)value.tv_sec * 1000.0 + (double)value.tv_nsec / 1000000.0;
}

static void sample(const char *kernel, int rows, int param, int iteration,
                   double elapsed, const Bank *bank) {
  if (iteration >= WARMUP)
    printf("%s,%d,%d,%d,%.9f,%zu\n", kernel, rows, param,
           iteration - WARMUP + 1, elapsed, bank_bytes(bank));
}

typedef struct {
  float q[MAX_ROWS * GDR_K], k[MAX_ROWS * GDR_K];
  float v[MAX_ROWS * GDR_V], z[MAX_ROWS * GDR_V];
  float g[MAX_ROWS * VALUE_HEADS], beta[MAX_ROWS * VALUE_HEADS], norm[GDR_DIM];
} GdrInput;

typedef struct {
  M2 q, k, v, z, g, beta;
  M1 norm;
} GdrArgs;

static GdrArgs gdr_args(GdrInput *in, int row, int m) {
  return (GdrArgs){matrix(in->q + row * GDR_K, m, GDR_K),
                   matrix(in->k + row * GDR_K, m, GDR_K),
                   matrix(in->v + row * GDR_V, m, GDR_V),
                   matrix(in->z + row * GDR_V, m, GDR_V),
                   matrix(in->g + row * VALUE_HEADS, m, VALUE_HEADS),
                   matrix(in->beta + row * VALUE_HEADS, m, VALUE_HEADS),
                   vector(in->norm, GDR_DIM)};
}

static void gdr_call(GdrFn call, GdrResult *out, GdrArgs *a, M4 *state) {
  call(out, &a->q, &a->k, &a->v, &a->g, &a->beta, state, &a->z, &a->norm);
}

static void gdr_verify(int w, M2 *out, GdrArgs *a, M4 *state) {
  gdr_keep[w](out, &a->q, &a->k, &a->v, &a->g, &a->beta, state, &a->z,
              &a->norm);
}

static void gdr_accept(GdrArgs *a, M4 *state, int64_t n) {
  M1 valid = vector(&n, 1);
  gdr_commit(&a->k, &a->v, &a->g, &a->beta, state, &valid);
}

static void verify_gdr(void) {
  GdrInput in;
  random_fill(in.q, MAX_ROWS * GDR_K, 0.2f);
  random_fill(in.k, MAX_ROWS * GDR_K, 0.2f);
  random_fill(in.v, MAX_ROWS * GDR_V, 0.2f);
  random_fill(in.z, MAX_ROWS * GDR_V, 0.2f);
  random_fill(in.g, MAX_ROWS * VALUE_HEADS, 0.3f);
  random_fill(in.beta, MAX_ROWS * VALUE_HEADS, 0.3f);
  random_fill(in.norm, GDR_DIM, 0.8f);
  float *initial = buffer(GDR_STATE), *scratch = buffer(GDR_STATE);
  float *prefix = buffer((MAX_ROWS + 1) * (size_t)GDR_STATE);
  float want[MAX_ROWS * GDR_V];
  const size_t bytes = GDR_STATE * sizeof(float);
  random_fill(initial, GDR_STATE, 0.1f);
  for (int i = 0; i < GDR_STATE; i += 13)
    initial[i] = -0.0f;
  memcpy(prefix, initial, bytes);
  memcpy(scratch, initial, bytes);
  M4 state = tensor(scratch, VALUE_HEADS, GDR_DIM, GDR_DIM);
  for (int r = 0; r < MAX_ROWS; ++r) {
    GdrArgs args = gdr_args(&in, r, 1);
    GdrResult out;
    buddy_arena_reset();
    gdr_call(gdr_one, &out, &args, &state);
    finite_output(&out.out);
    memcpy(want + r * GDR_V, row_at(&out.out, 0), GDR_V * sizeof(float));
    memcpy(prefix + (r + 1) * GDR_STATE, scratch, bytes);
  }
  for (int w = 2; w <= MAX_ROWS; ++w) {
    char label[48];
    snprintf(label, sizeof(label), "gdr_keep W=%d", w);
    GdrArgs args = gdr_args(&in, 0, w);
    M2 out;
    memcpy(scratch, initial, bytes);
    buddy_arena_reset();
    gdr_verify(w, &out, &args, &state);
    for (int r = 0; r < w; ++r)
      compare(label, row_at(&out, r), want + r * GDR_V, GDR_V, r * GDR_V);
    compare(label, scratch, initial, GDR_STATE, 0);
    fprintf(stderr, "%s identical\n", label);
  }
  for (int n = 3; n >= 0; --n) {
    char label[48];
    snprintf(label, sizeof(label), "gdrc n=%d", n);
    for (int r = n; r < 3; ++r) {
      for (int i = 0; i < GDR_K; ++i)
        in.k[r * GDR_K + i] = NAN;
      for (int i = 0; i < GDR_V; ++i)
        in.v[r * GDR_V + i] = NAN;
      for (int h = 0; h < VALUE_HEADS; ++h) {
        in.g[r * VALUE_HEADS + h] = NAN;
        in.beta[r * VALUE_HEADS + h] = NAN;
      }
    }
    GdrArgs args = gdr_args(&in, 0, 3);
    memcpy(scratch, initial, bytes);
    buddy_arena_reset();
    gdr_accept(&args, &state, n);
    compare(label, scratch, prefix + n * GDR_STATE, GDR_STATE, 0);
    fprintf(stderr, "%s identical\n", label);
  }
  free(prefix);
  free(scratch);
  free(initial);
}

static void bench_gdr(void) {
  enum { CASES = 6 };
  Bank bank = bank_create(GDR_STATE, ITERATIONS * CASES);
  GdrInput in;
  for (size_t i = 0; i < bank.copies * bank.elements; ++i)
    bank.storage[i] = (float)((int)(i % 257) - 128) * 0.00001f;
  // Same input ranges and coefficients as the task 002 GDR baseline.
  for (int i = 0; i < MAX_ROWS * GDR_K; ++i) {
    in.q[i] = (float)((i % 59) - 29) * 0.002f;
    in.k[i] = (float)((i % 53) - 26) * 0.002f;
  }
  for (int i = 0; i < MAX_ROWS * GDR_V; ++i) {
    in.v[i] = (float)((i % 61) - 30) * 0.001f;
    in.z[i] = (float)((i % 47) - 23) * 0.001f;
  }
  for (int i = 0; i < MAX_ROWS * VALUE_HEADS; ++i) {
    in.g[i] = -0.05f;
    in.beta[i] = 0.25f;
  }
  for (int i = 0; i < GDR_DIM; ++i)
    in.norm[i] = 1.0f;

  for (int i = 0; i < ITERATIONS; ++i) {
    for (int step = 0; step < CASES; ++step) {
      int c = i % 2 == 0 ? step : CASES - 1 - step;
      int w = c == 0 ? 1 : 3;
      GdrArgs args = gdr_args(&in, 0, w);
      M4 state = tensor(bank_at(&bank, i * CASES + step), VALUE_HEADS, GDR_DIM,
                        GDR_DIM);
      buddy_arena_reset();
      if (c < 2) {
        GdrResult out;
        GdrFn call = c == 0 ? gdr_one : gdr_three;
        double start = now_ms();
        gdr_call(call, &out, &args, &state);
        double elapsed = now_ms() - start;
        finite_output(&out.out);
        sample("gdr", w, 0, i, elapsed, &bank);
      } else if (c == 2) {
        M2 out;
        double start = now_ms();
        gdr_verify(w, &out, &args, &state);
        double elapsed = now_ms() - start;
        finite_output(&out);
        sample("gdr_keep", w, 0, i, elapsed, &bank);
      } else {
        int n = c - 2;
        double start = now_ms();
        gdr_accept(&args, &state, n);
        double elapsed = now_ms() - start;
        sample("gdrc", w, n, i, elapsed, &bank);
      }
    }
  }
  free(bank.storage);
}

static void conv_input(float *x, float *wt) {
  random_fill(x, MAX_ROWS * CONV_C, 0.2f);
  random_fill(wt, CONV_TAPS * CONV_C, 0.2f);
}

static void verify_conv(const ConvCase *c) {
  int span = (CONV_TAPS - 1) * c->dilation;
  size_t size = span * CONV_C;
  float *x = buffer(MAX_ROWS * CONV_C), *wt = buffer(CONV_TAPS * CONV_C);
  float *initial = buffer(size), *scratch = buffer(size);
  float *want = buffer(MAX_ROWS * CONV_C);
  conv_input(x, wt);
  random_fill(initial, size, 0.2f);
  memcpy(scratch, initial, size * sizeof(float));
  int64_t n = 1;
  M1 valid = vector(&n, 1);
  M2 weights = matrix(wt, CONV_TAPS, CONV_C);
  M4 state = tensor(scratch, 1, span, CONV_C);
  for (int r = 0; r < MAX_ROWS; ++r) {
    GdrResult out;
    M2 input = matrix(x + r * CONV_C, 1, CONV_C);
    buddy_arena_reset();
    c->one(&out, &input, &state, &weights, &valid);
    finite_output(&out.out);
    memcpy(want + r * CONV_C, row_at(&out.out, 0), CONV_C * sizeof(float));
  }
  for (int w = 2; w <= MAX_ROWS; ++w) {
    char label[48];
    snprintf(label, sizeof(label), "conv_keep d=%d W=%d", c->dilation, w);
    M2 input = matrix(x, w, CONV_C), out;
    memcpy(scratch, initial, size * sizeof(float));
    buddy_arena_reset();
    c->keep[w](&out, &input, &state, &weights);
    for (int r = 0; r < w; ++r)
      compare(label, row_at(&out, r), want + r * CONV_C, CONV_C, r * CONV_C);
    compare(label, scratch, initial, size, 0);
    fprintf(stderr, "%s identical\n", label);
  }
  free(want);
  free(scratch);
  free(initial);
  free(wt);
  free(x);
}

static void bench_conv(const ConvCase *c) {
  int span = (CONV_TAPS - 1) * c->dilation;
  Bank bank = bank_create(span * CONV_C, ITERATIONS * 2);
  float *x = buffer(MAX_ROWS * CONV_C), *wt = buffer(CONV_TAPS * CONV_C);
  conv_input(x, wt);
  random_fill(bank.storage, bank.copies * bank.elements, 0.2f);
  int64_t n = 1;
  M1 valid = vector(&n, 1);
  M2 weights = matrix(wt, CONV_TAPS, CONV_C);
  for (int i = 0; i < ITERATIONS; ++i) {
    for (int step = 0; step < 2; ++step) {
      int w = (step + i) % 2 == 0 ? 1 : 3;
      M2 input = matrix(x, w, CONV_C);
      M4 state = tensor(bank_at(&bank, i * 2 + step), 1, span, CONV_C);
      buddy_arena_reset();
      M2 out;
      double start = now_ms();
      if (w == 1) {
        GdrResult result;
        c->one(&result, &input, &state, &weights, &valid);
        out = result.out;
      } else {
        c->keep[w](&out, &input, &state, &weights);
      }
      double elapsed = now_ms() - start;
      finite_output(&out);
      sample(w == 1 ? "conv" : "conv_keep", w, c->dilation, i, elapsed, &bank);
    }
  }
  free(wt);
  free(x);
  free(bank.storage);
}

typedef struct {
  float q[MAX_ROWS * ATTN_Q], k[MAX_ROWS * ATTN_KV], v[MAX_ROWS * ATTN_KV];
  float inv[ATTN_DIM / 2];
} AttnInput;

static void attn_input(AttnInput *input) {
  random_fill(input->q, MAX_ROWS * ATTN_Q, 0.4f);
  random_fill(input->k, MAX_ROWS * ATTN_KV, 0.4f);
  random_fill(input->v, MAX_ROWS * ATTN_KV, 0.4f);
  memset(input->inv, 0, sizeof(input->inv));
}

typedef struct {
  M2 q, k, v;
  M4 kc, vc;
  M1 positions, inv;
} AttnArgs;

static AttnArgs attn_args(AttnInput *in, float *cache, int64_t *pos, int row,
                          int w) {
  return (AttnArgs){matrix(in->q + row * ATTN_Q, w, ATTN_Q),
                    matrix(in->k + row * ATTN_KV, w, ATTN_KV),
                    matrix(in->v + row * ATTN_KV, w, ATTN_KV),
                    tensor(cache, ATTN_KV_HEADS, CTX, ATTN_DIM),
                    tensor(cache + CACHE, ATTN_KV_HEADS, CTX, ATTN_DIM),
                    vector(pos, w),
                    vector(in->inv, ATTN_DIM / 2)};
}

static void attn_call(int w, AttnResult *out, AttnArgs *a) {
  attn[w](out, &a->q, &a->k, &a->v, &a->kc, &a->vc, &a->positions, &a->inv);
}

static void verify_attention(void) {
  AttnInput in;
  attn_input(&in);
  const size_t elements = 2 * CACHE;
  float *few_cache = buffer(elements), *one_cache = buffer(elements);
  float *few_out = buffer(MAX_ROWS * ATTN_Q), few_lse[HEADS][MAX_ROWS];
  for (int w = 2; w <= MAX_ROWS; ++w) {
    const int starts[] = {0, 5, 13, 15, 16, 100, CTX - w};
    for (size_t i = 0; i < sizeof(starts) / sizeof(starts[0]); ++i) {
      int start = starts[i];
      int64_t pos[MAX_ROWS];
      for (int r = 0; r < w; ++r)
        pos[r] = start + r;
      char label[64], out_label[80], lse_label[80], cache_label[80];
      snprintf(label, sizeof(label), "attn W=%d start=%d", w, start);
      snprintf(out_label, sizeof(out_label), "%s output", label);
      snprintf(lse_label, sizeof(lse_label), "%s LSE", label);
      snprintf(cache_label, sizeof(cache_label), "%s KV cache", label);
      for (int h = 0; h < 2 * ATTN_KV_HEADS; ++h) {
        float *cache = few_cache + h * CTX * ATTN_DIM;
        random_fill(cache, start * ATTN_DIM, 0.4f);
        for (int j = start * ATTN_DIM; j < CTX * ATTN_DIM; ++j)
          cache[j] = NAN;
      }
      memcpy(one_cache, few_cache, elements * sizeof(float));
      AttnArgs args = attn_args(&in, few_cache, pos, 0, w);
      AttnResult few;
      buddy_arena_reset();
      attn_call(w, &few, &args);
      finite_output(&few.out);
      for (int r = 0; r < w; ++r) {
        memcpy(few_out + r * ATTN_Q, row_at(&few.out, r),
               ATTN_Q * sizeof(float));
        for (int h = 0; h < HEADS; ++h)
          few_lse[h][r] = *lse_at(&few.lse, h, r);
      }
      for (int r = 0; r < w; ++r) {
        args = attn_args(&in, one_cache, pos + r, r, 1);
        AttnResult one;
        buddy_arena_reset();
        attn_call(1, &one, &args);
        compare(out_label, few_out + r * ATTN_Q, row_at(&one.out, 0), ATTN_Q,
                r * ATTN_Q);
        for (int h = 0; h < HEADS; ++h)
          compare(lse_label, &few_lse[h][r], lse_at(&one.lse, h, 0), 1,
                  h * w + r);
      }
      compare(cache_label, few_cache, one_cache, elements, 0);
      fprintf(stderr, "%s identical\n", label);
    }
  }
  free(few_out);
  free(one_cache);
  free(few_cache);
}

static void bench_attention(void) {
  AttnInput in;
  attn_input(&in);
  Bank bank = bank_create(2 * CACHE, ITERATIONS * 2);
  const int starts[] = {64, 512, 2000};
  for (size_t s = 0; s < sizeof(starts) / sizeof(starts[0]); ++s) {
    int start = starts[s];
    int64_t pos[3] = {start, start + 1, start + 2};
    random_fill(bank.storage, bank.copies * bank.elements, 0.4f);
    for (int i = 0; i < ITERATIONS; ++i) {
      for (int step = 0; step < 2; ++step) {
        int w = (step + i) % 2 == 0 ? 1 : 3;
        float *cache = bank_at(&bank, i * 2 + step);
        AttnArgs args = attn_args(&in, cache, pos, 0, w);
        AttnResult out;
        buddy_arena_reset();
        double begin = now_ms();
        attn_call(w, &out, &args);
        double elapsed = now_ms() - begin;
        finite_output(&out.out);
        sample("attn", w, start, i, elapsed, &bank);
      }
    }
  }
  free(bank.storage);
}

int main(void) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  verify_gdr();
  verify_attention();
  for (size_t c = 0; c < sizeof(conv_cases) / sizeof(conv_cases[0]); ++c)
    verify_conv(&conv_cases[c]);

  puts("kernel,width,parameter,sample,ms,bank_bytes");
  bench_gdr();
  bench_attention();
  for (size_t c = 0; c < sizeof(conv_cases) / sizeof(conv_cases[0]); ++c)
    bench_conv(&conv_cases[c]);

  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    return 1;
  fprintf(stderr, "peak_rss_kib=%ld\n", usage.ru_maxrss);
  return usage.ru_maxrss > 2 * 1024 * 1024;
}
