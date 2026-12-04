// Small test helpers for the ML-KEM RVV kernels.
//
// Include this AFTER kernel/ntt.c, kernel/reduce.c and kernel/ntt_rvv.c
// (it uses fqmul, barrett_reduce, fqmul_vv, fqmul_vx and fq_barrett).
//
//   test_helpers();                                   // lane-wise RVV helpers
//   test_kernel("intt_rvv", invntt, intt_rvv, zt, 1, 1);  // whole kernel
//   print_poly("my poly", p);                         // dump 256 coeffs

#pragma once

#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>

// Where test buffers come from. On Spatz they must be in L1 (the vector unit
// only reaches L1); the spike build overrides this with malloc.
#ifndef TEST_ALLOC
#include <snrt.h>
#define TEST_ALLOC(bytes) snrt_l1alloc(bytes)
#endif

#include "kernel/params.h"

#define TEST_N 256

typedef void (*ref_kernel_fn)(int16_t *);
typedef void (*vec_kernel_fn)(int16_t *, const int16_t *);

// ---------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------

// Print a 256-coefficient polynomial, 16 per row, with the row's start index.
static void print_poly(const char *name, const int16_t *p) {
  printf("%s:\n", name);
  for (int i = 0; i < TEST_N; i += 16) {
    printf("  [%3d]", i);
    for (int j = 0; j < 16; j++)
      printf(" %5d", p[i + j]);
    printf("\n");
  }
}

// Print only the rows where ref and out differ, marking bad lanes with '*'.
static void print_diff(const int16_t *ref, const int16_t *out) {
  for (int i = 0; i < TEST_N; i += 16) {
    int row_bad = 0;
    for (int j = 0; j < 16; j++)
      row_bad |= ref[i + j] != out[i + j];
    if (!row_bad)
      continue;
    printf("  ref [%3d]", i);
    for (int j = 0; j < 16; j++)
      printf(" %5d", ref[i + j]);
    printf("\n  out [%3d]", i);
    for (int j = 0; j < 16; j++)
      printf(" %5d", out[i + j]);
    printf("\n           ");
    for (int j = 0; j < 16; j++)
      printf("     %c", ref[i + j] != out[i + j] ? '*' : ' ');
    printf("\n");
  }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

// seed == 0: ramp 0,1,2,...  (easy to read when printing)
// seed != 0: pseudo-random coefficients in [-(q-1), q-1]  (catches more bugs)
static void fill_poly(int16_t *p, uint32_t seed) {
  for (int i = 0; i < TEST_N; i++) {
    if (seed == 0) {
      p[i] = (int16_t)i;
    } else {
      seed = seed * 1664525u + 1013904223u; // LCG
      p[i] = (int16_t)((int32_t)((seed >> 16) % (2 * KYBER_Q - 1)) -
                       (KYBER_Q - 1));
    }
  }
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

static inline int mod_q(int x) {
  x %= KYBER_Q;
  return x < 0 ? x + KYBER_Q : x;
}

// Returns the number of coefficients that are wrong mod q.
// Coefficients that differ bit-wise but are congruent mod q (a different
// representative, e.g. 5 vs 5-3329) are reported separately as warnings:
// they are mathematically fine but not bit-identical to the reference.
static int compare_poly(const char *name, const int16_t *ref,
                        const int16_t *out, int verbose) {
  int wrong = 0, repr = 0;
  for (int i = 0; i < TEST_N; i++) {
    if (ref[i] == out[i])
      continue;
    if (mod_q(ref[i]) != mod_q(out[i])) {
      if (wrong < 10)
        printf("  %s: [%3d] ref %5d, got %5d (wrong mod q)\n", name, i, ref[i],
               out[i]);
      wrong++;
    } else {
      repr++;
    }
  }

  if (wrong)
    printf("%s FAIL: %d wrong mod q, %d only a different representative\n",
           name, wrong, repr);
  else if (repr)
    printf("%s PASS mod q (%d coeffs are a different representative)\n", name,
           repr);
  else
    printf("%s PASS: bit-identical to the reference\n", name);

  if (verbose && (wrong || repr)) {
    printf("%s differing rows:\n", name);
    print_diff(ref, out);
  }
  return wrong;
}

// ---------------------------------------------------------------------------
// Whole-kernel test: run the scalar reference and the vector kernel on the
// same input, print the cycle count of both, and compare the results.
// Needs benchmark_get_cycle(). Keep printf out of the kernels: it would be
// counted too.
//   seed    : 0 = ramp input, anything else = random input (see fill_poly)
//   verbose : 1 = also print the input and the differing rows
// The buffers live in L1 because the vector unit can only reach L1.
// ---------------------------------------------------------------------------

static int16_t *test_buf_in, *test_buf_ref, *test_buf_out;

static int test_kernel(const char *name, ref_kernel_fn ref_fn,
                       vec_kernel_fn vec_fn, const int16_t *zeta_tab,
                       uint32_t seed, int verbose) {
  if (!test_buf_in) {
    test_buf_in = (int16_t *)TEST_ALLOC(TEST_N * sizeof(int16_t));
    test_buf_ref = (int16_t *)TEST_ALLOC(TEST_N * sizeof(int16_t));
    test_buf_out = (int16_t *)TEST_ALLOC(TEST_N * sizeof(int16_t));
  }

  fill_poly(test_buf_in, seed);
  for (int i = 0; i < TEST_N; i++)
    test_buf_ref[i] = test_buf_out[i] = test_buf_in[i];

  if (verbose)
    print_poly("input", test_buf_in);

  // First run is untimed: it only warms up the instruction cache.
  ref_fn(test_buf_ref);
  vec_fn(test_buf_out, zeta_tab);

  // Restore the input (the kernels work in place), then time the second run.
  for (int i = 0; i < TEST_N; i++)
    test_buf_ref[i] = test_buf_out[i] = test_buf_in[i];

  unsigned int t_ref = benchmark_get_cycle();
  ref_fn(test_buf_ref);
  t_ref = benchmark_get_cycle() - t_ref;

  unsigned int t_vec = benchmark_get_cycle();
  vec_fn(test_buf_out, zeta_tab);
  // The last vector stores may still be running when the kernel returns. A
  // scalar load waits for them, so they are included in the count.
  (void)*(volatile int16_t *)test_buf_out;
  t_vec = benchmark_get_cycle() - t_vec;

  unsigned int speedup = t_vec ? t_ref * 100 / t_vec : 0; // x100, no floats
  printf("%s: scalar %u cycles, vector %u cycles, speedup %u.%02ux\n", name,
         t_ref, t_vec, speedup / 100, speedup % 100);

  return compare_poly(name, test_buf_ref, test_buf_out, verbose);
}

// ---------------------------------------------------------------------------
// Lane-wise test of the RVV helpers (fqmul_vv, fqmul_vx, fq_barrett) against
// the scalar fqmul / barrett_reduce. Every lane must be bit-identical.
// If one of these fails, every kernel built on it will fail too.
// ---------------------------------------------------------------------------

static int test_helpers(void) {
  const size_t n = 64;
  int16_t *a = (int16_t *)TEST_ALLOC(n * sizeof(int16_t));
  int16_t *b = (int16_t *)TEST_ALLOC(n * sizeof(int16_t));
  int16_t *o = (int16_t *)TEST_ALLOC(n * sizeof(int16_t));
  int err_vv = 0, err_vx = 0, err_bar = 0;

  // a covers the full int16 range (barrett must handle it), b is a zeta-sized
  // value like the kernels use.
  uint32_t s = 12345;
  for (size_t i = 0; i < n; i++) {
    s = s * 1664525u + 1013904223u;
    a[i] = (int16_t)(s >> 16);
    s = s * 1664525u + 1013904223u;
    b[i] = (int16_t)((int32_t)((s >> 16) % (2 * KYBER_Q - 1)) - (KYBER_Q - 1));
  }
  a[0] = INT16_MIN;
  a[1] = INT16_MAX;
  a[2] = 0;
  a[3] = KYBER_Q;
  a[4] = -KYBER_Q;
  const int16_t zeta = b[0];

  size_t vl;
  // fqmul_vv
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e16m1(n - i);
    vint16m1_t va = __riscv_vle16_v_i16m1(a + i, vl);
    vint16m1_t vb = __riscv_vle16_v_i16m1(b + i, vl);
    __riscv_vse16_v_i16m1(o + i, fqmul_vv(va, vb, vl), vl);
  }
  for (size_t i = 0; i < n; i++)
    if (o[i] != fqmul(a[i], b[i])) {
      if (err_vv++ < 5)
        printf("  fqmul_vv  [%2d] fqmul(%d,%d): ref %d, got %d\n", (int)i,
               a[i], b[i], fqmul(a[i], b[i]), o[i]);
    }

  // fqmul_vx
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e16m1(n - i);
    vint16m1_t va = __riscv_vle16_v_i16m1(a + i, vl);
    __riscv_vse16_v_i16m1(o + i, fqmul_vx(va, zeta, vl), vl);
  }
  for (size_t i = 0; i < n; i++)
    if (o[i] != fqmul(a[i], zeta)) {
      if (err_vx++ < 5)
        printf("  fqmul_vx  [%2d] fqmul(%d,%d): ref %d, got %d\n", (int)i,
               a[i], zeta, fqmul(a[i], zeta), o[i]);
    }

  // fq_barrett
  for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e16m1(n - i);
    vint16m1_t va = __riscv_vle16_v_i16m1(a + i, vl);
    __riscv_vse16_v_i16m1(o + i, fq_barrett(va, vl), vl);
  }
  for (size_t i = 0; i < n; i++)
    if (o[i] != barrett_reduce(a[i])) {
      if (err_bar++ < 5)
        printf("  fq_barrett[%2d] barrett(%d): ref %d, got %d\n", (int)i, a[i],
               barrett_reduce(a[i]), o[i]);
    }

  printf("helpers: fqmul_vv %s, fqmul_vx %s, fq_barrett %s\n",
         err_vv ? "FAIL" : "ok", err_vx ? "FAIL" : "ok",
         err_bar ? "FAIL" : "ok");
  return err_vv + err_vx + err_bar;
}
