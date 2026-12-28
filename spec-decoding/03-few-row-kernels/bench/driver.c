#define _POSIX_C_SOURCE 200809L
#include "pack.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

enum { HIDDEN = 2048, INTER = 512, EXPERTS = 256, TOPK = 8 };
enum { WARMUP = 10, SAMPLES = 50, ITERATIONS = WARMUP + SAMPLES };
enum { CACHE_TARGET_BYTES = 200000000, MOE_WIDTHS = 5, DENSE_WIDTHS = 4 };
static const int moe_widths[MOE_WIDTHS] = {1, 2, 3, 4, 8};

typedef struct {
  void *allocated, *data;
  int64_t offset, size, stride;
} M1;
typedef struct {
  float *allocated, *data;
  int64_t offset, size[2], stride[2];
} M2;
typedef struct {
  M2 outputs[2];
} DenseResult;

typedef void (*MoeFn)(M2 *, M2 *, M1 *, M1 *, M1 *, M1 *);
typedef struct {
  int threads;
  MoeFn widths[MOE_WIDTHS];
} MoeCase;

typedef union {
  void (*multi)(DenseResult *, M2 *, M1 *);
  void (*plain)(M2 *, M2 *, M1 *);
} DenseFn;
typedef struct {
  const char *name;
  int threads, input, columns[2];
  DenseFn widths[DENSE_WIDTHS];
} DenseCase;

#include "kernels.h"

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

static const float *row_at(const M2 *m, int row, int columns) {
  if (row >= m->size[0] || m->size[1] != columns || m->stride[1] != 1) {
    fputs("Unexpected kernel output layout\n", stderr);
    exit(1);
  }
  const float *p = m->data + m->offset + row * m->stride[0];
  if (!isfinite(*p)) {
    fputs("Non-finite kernel output\n", stderr);
    exit(1);
  }
  return p;
}

static void compare(const char *name, int threads, int width, int row,
                    int group, int columns, const float *few,
                    const float *one) {
  if (memcmp(few, one, columns * sizeof(*one)) == 0)
    return;
  for (int col = 0; col < columns; ++col) {
    uint32_t a, b;
    memcpy(&a, &few[col], sizeof(a));
    memcpy(&b, &one[col], sizeof(b));
    if (a != b) {
      fprintf(stderr,
              "%s threads=%d W=%d output=%d row=%d column=%d "
              "different: few=%08x one=%08x\n",
              name, threads, width, group, row, col, a, b);
      exit(1);
    }
  }
}

static double now_ms(void) {
  struct timespec value;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0)
    exit(1);
  return (double)value.tv_sec * 1000.0 + (double)value.tv_nsec / 1000000.0;
}

static void sample(const char *kind, int threads, int width, int iteration,
                   double elapsed, size_t weights) {
  if (iteration >= WARMUP)
    printf("%s,%d,%d,%d,%.9f,%zu\n", kind, threads, width,
           iteration - WARMUP + 1, elapsed, weights);
}

static void moe_input(float *input, int width, int unique, int step) {
  for (int p = 0; p < width * HIDDEN; ++p)
    input[p] = (float)((p * 31 + step * 7) % 59 - 29) * 0.002f;
  for (int r = 0; r < width; ++r) {
    for (int j = 0; j < TOPK; ++j) {
      int slot = (r * TOPK + j) % unique;
      int expert = (step * 23 + slot * 17) % EXPERTS;
      input[r * HIDDEN + expert] = 1.0f;
    }
  }
}

static void check_moe(const MoeCase *c, float *input, M1 *wr, M1 *gu, M1 *dn,
                      M1 *sg) {
  float *copy = buffer(8 * HIDDEN * sizeof(*copy));
  for (int j = 1; j < MOE_WIDTHS; ++j) {
    int width = moe_widths[j];
    moe_input(input, width, routed_experts[j], 11);
    M2 x = matrix(input, width, HIDDEN), many;
    buddy_arena_reset();
    c->widths[j](&many, &x, wr, gu, dn, sg);
    for (int r = 0; r < width; ++r)
      memcpy(copy + r * HIDDEN, row_at(&many, r, HIDDEN),
             HIDDEN * sizeof(*copy));
    for (int r = 0; r < width; ++r) {
      M2 xr = matrix(input + r * HIDDEN, 1, HIDDEN), one;
      buddy_arena_reset();
      c->widths[0](&one, &xr, wr, gu, dn, sg);
      compare("moe", c->threads, width, r, 0, HIDDEN, copy + r * HIDDEN,
              row_at(&one, 0, HIDDEN));
    }
    fprintf(stderr, "moe threads=%d W=%d identical\n", c->threads, width);
  }
  free(copy);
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

  const size_t router_bytes = 2 * HIDDEN * EXPERTS;
  memset(router, 0, router_bytes);
  for (int e = 0; e < EXPERTS; ++e)
    router[e * EXPERTS + e] = 0x3f80;
  for (int c = 0; c < HIDDEN; ++c)
    shared_gate[c] = 0.0001f * (float)((c % 19) - 9);
  M1 wr = vector(router, router_bytes), sg = vector(shared_gate, HIDDEN);
  M1 gu = vector(gate, gate_bank), dn = vector(down, down_bank);

  for (size_t n = 0; n < sizeof(moe_cases) / sizeof(moe_cases[0]); ++n) {
    const MoeCase *c = &moe_cases[n];
    check_moe(c, input, &wr, &gu, &dn, &sg);
    for (int i = 0; i < ITERATIONS; ++i) {
      for (int step = 0; step < MOE_WIDTHS; ++step) {
        int j = i % 2 == 0 ? step : MOE_WIDTHS - 1 - step;
        int width = moe_widths[j], unique = routed_experts[j];
        int bank = (i + j) % 2;
        moe_input(input, width, unique, i + 13 * j);
        M1 g = vector(gate + bank * gate_bank, gate_bank);
        M1 d = vector(down + bank * down_bank, down_bank);
        M2 x = matrix(input, width, HIDDEN), output;
        buddy_arena_reset();
        double start = now_ms();
        c->widths[j](&output, &x, &wr, &g, &d, &sg);
        double elapsed = now_ms() - start;
        row_at(&output, 0, HIDDEN);
        size_t bytes = (unique + 1) * (gate_size + down_size) + router_bytes;
        sample("moe", c->threads, width, i, elapsed, bytes);
      }
    }
  }

  free(shared_gate);
  free(input);
  free(router);
  free(gate);
  free(down);
}

static void dense_call(const DenseCase *c, int w, DenseResult *output, M2 *x,
                       M1 *weights) {
  if (c->columns[1])
    c->widths[w - 1].multi(output, x, weights);
  else
    c->widths[w - 1].plain(&output->outputs[0], x, weights);
}

static void check_dense(const DenseCase *c, float *input, M1 *rvv, M1 *many_w) {
  int total = c->columns[0] + c->columns[1];
  float *copy = buffer(DENSE_WIDTHS * (size_t)total * sizeof(*copy));
  int groups = c->columns[1] ? 2 : 1;
  for (int w = 2; w <= DENSE_WIDTHS; ++w) {
    DenseResult many, one;
    M2 x = matrix(input, w, c->input);
    buddy_arena_reset();
    dense_call(c, w, &many, &x, many_w);
    for (int r = 0; r < w; ++r) {
      float *at = copy + r * total;
      for (int g = 0; g < groups; ++g) {
        int cols = c->columns[g];
        memcpy(at, row_at(&many.outputs[g], r, cols), cols * sizeof(*at));
        at += cols;
      }
    }
    float difference = 0.0f, reference = 0.0f;
    for (int r = 0; r < w; ++r) {
      M2 xr = matrix(input + r * c->input, 1, c->input);
      buddy_arena_reset();
      dense_call(c, 1, &one, &xr, rvv);
      const float *at = copy + r * total;
      for (int g = 0; g < groups; ++g) {
        int cols = c->columns[g];
        const float *one_row = row_at(&one.outputs[g], 0, cols);
        if (BENCH_IME_DENSE) {
          for (int col = 0; col < cols; ++col) {
            if (!isfinite(at[col]) || !isfinite(one_row[col])) {
              fputs("Non-finite dense kernel output\n", stderr);
              exit(1);
            }
            difference = fmaxf(difference, fabsf(at[col] - one_row[col]));
            reference = fmaxf(reference, fabsf(one_row[col]));
          }
        } else {
          compare(c->name, c->threads, w, r, g, cols, at, one_row);
        }
        at += cols;
      }
    }
    if (BENCH_IME_DENSE) {
      float relative = difference / reference;
      fprintf(stderr, "%s threads=%d W=%d relative_error %.9g\n", c->name,
              c->threads, w, relative);
      if (!isfinite(relative) || relative >= 0.01f)
        exit(1);
    } else {
      fprintf(stderr, "%s threads=%d W=%d identical\n", c->name, c->threads, w);
    }
  }
  free(copy);
}

/* Convert the same weights from pack_tiles to the existing pack_ime layout. */
static void pack_dense_ime(uint8_t *out, const uint8_t *rvv, int k, int n) {
  const int groups = k / 32, rvv_width = 128, ime_width = 8;
  const size_t rvv_group = 18 * rvv_width;
  for (int base = 0; base < n; base += ime_width) {
    const int first_col = base % rvv_width;
    const uint8_t *tile = rvv + (base / rvv_width) * groups * rvv_group;
    for (int g = 0; g < groups; ++g) {
      const uint8_t *group = tile + g * rvv_group;
      for (int c = first_col; c < first_col + ime_width; ++c) {
        for (int r = 0; r < 16; ++r) {
          int at = (r / 2) * rvv_width + c, shift = (r % 2) * 4;
          uint8_t low = (group[at] >> shift) & 15;
          uint8_t high = (group[at + 8 * rvv_width] >> shift) & 15;
          *out++ = low | (high << 4);
        }
      }
      memcpy(out, group + 16 * rvv_width + 2 * first_col, 2 * ime_width);
      out += 2 * ime_width;
    }
  }
}

static void run_dense(const DenseCase *c) {
  int total = c->columns[0] + c->columns[1];
  size_t bank_size = packed_bytes(c->input, total);
  size_t copies = (CACHE_TARGET_BYTES + bank_size - 1) / bank_size;
  uint8_t *weights = buffer(copies * bank_size);
  uint8_t *ime = BENCH_IME_DENSE ? buffer(copies * bank_size) : NULL;
  for (size_t i = 0; i < copies; ++i) {
    pack_random_rvv(weights + i * bank_size, c->input, total,
                    (uint32_t)(i + 1) * 5741);
    if (BENCH_IME_DENSE)
      pack_dense_ime(ime + i * bank_size, weights + i * bank_size, c->input,
                     total);
  }
  int length = c->input * DENSE_WIDTHS;
  float *input = buffer(length * sizeof(*input));
  for (int i = 0; i < length; ++i)
    input[i] = (float)((i % 61) - 30) * 0.02f;

  M1 first = vector(weights, bank_size);
  M1 many = vector(BENCH_IME_DENSE ? ime : weights, bank_size);
  check_dense(c, input, &first, &many);
  for (int i = 0; i < ITERATIONS; ++i) {
    for (int step = 0; step < DENSE_WIDTHS; ++step) {
      int w = i % 2 == 0 ? step + 1 : DENSE_WIDTHS - step;
      size_t bank = (i * DENSE_WIDTHS + step) % copies;
      uint8_t *bank_base = BENCH_IME_DENSE && w > 1 ? ime : weights;
      M1 weight = vector(bank_base + bank * bank_size, bank_size);
      DenseResult out;
      M2 x = matrix(input, w, c->input);
      buddy_arena_reset();
      double start = now_ms();
      dense_call(c, w, &out, &x, &weight);
      double elapsed = now_ms() - start;
      row_at(&out.outputs[0], 0, c->columns[0]);
      if (c->columns[1])
        row_at(&out.outputs[1], 0, c->columns[1]);
      sample(c->name, c->threads, w, i, elapsed, bank_size);
    }
  }
  free(input);
  free(ime);
  free(weights);
}

int main(void) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  puts("kernel,threads,width,sample,ms,weight_bytes");
  if (sizeof(moe_cases) != 0)
    run_moe();
  for (size_t i = 0; i < sizeof(dense_cases) / sizeof(dense_cases[0]); ++i)
    run_dense(&dense_cases[i]);
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    return 1;
  fprintf(stderr, "peak_rss_kib=%ld\n", usage.ru_maxrss);
  return usage.ru_maxrss > 2 * 1024 * 1024;
}
