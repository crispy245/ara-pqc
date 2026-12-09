// Small test helpers for the ML-KEM RVV kernels.
//
// Include this AFTER kernel/ntt.c, kernel/reduce.c and kernel/ntt_rvv.c
// (it uses fqmul, barrett_reduce, fqmul_vv, fqmul_vx and fq_barrett).
//
//   test_helpers();                                   // lane-wise RVV helpers
//   test_ref("ntt", ntt, 1);                          // scalar, once
//   test_kernel("ntt_rvv", ntt_rvv, zt);              // vector kernel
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
// Kernel tests: one table row per kernel
//
//   test_ref("ntt", ntt, 1);                 // scalar, runs once (seed 1)
//   test_kernel("ntt_rvv", ntt_rvv, zt);     // compared with the last test_ref
//   test_kernel("ntt_rvv_regs", ntt_rvv_regs, zt);
//
// Without test_ref, test_kernel only prints cycles (no speedup, no check).
//   wrong : coefficients that are wrong mod q (must be 0)
//   repr  : correct mod q, but not the same number as the reference (fine)
// To see where a kernel fails: print_diff(test_ref_out, test_out).
// ---------------------------------------------------------------------------

static int16_t *test_in, *test_ref_out, *test_out; // in L1
static unsigned int test_ref_cycles;               // 0 = no reference yet

static void test_init(uint32_t seed) {
  if (!test_in) {
    test_in = (int16_t *)TEST_ALLOC(TEST_N * sizeof(int16_t));
    test_ref_out = (int16_t *)TEST_ALLOC(TEST_N * sizeof(int16_t));
    test_out = (int16_t *)TEST_ALLOC(TEST_N * sizeof(int16_t));
    printf("%-36s %8s %8s %6s %6s\n", "kernel", "cycles", "speedup", "wrong", "repr");
  }
  fill_poly(test_in, seed);
}

static void copy_poly(int16_t *dst, const int16_t *src) {
  for (int i = 0; i < TEST_N; i++)
    dst[i] = src[i];
}

static inline int mod_q(int x) {
  x %= KYBER_Q;
  return x < 0 ? x + KYBER_Q : x;
}

static void test_ref(const char *name, ref_kernel_fn fn, uint32_t seed) {
  test_init(seed);
  copy_poly(test_ref_out, test_in);

  unsigned int t = benchmark_get_cycle();
  fn(test_ref_out);
  test_ref_cycles = benchmark_get_cycle() - t;

  printf("%-36s %8u    1.00x\n", name, test_ref_cycles);
}

// Returns the number of wrong coefficients.
static int test_kernel(const char *name, vec_kernel_fn fn,
                       const int16_t *zeta_tab) {
  if (!test_in)
    test_init(1);

  unsigned int t = 0;
  for (int run = 0; run < 2; run++) { // run 0 only warms up the icache
    copy_poly(test_out, test_in);
    t = benchmark_get_cycle();
    fn(test_out, zeta_tab);
    (void)*(volatile int16_t *)test_out; // wait for the last vector stores
    t = benchmark_get_cycle() - t;
  }

  if (!test_ref_cycles) {
    printf("%-36s %8u\n", name, t);
    return 0;
  }

  int wrong = 0, repr = 0;
  for (int i = 0; i < TEST_N; i++) {
    if (mod_q(test_out[i]) != mod_q(test_ref_out[i]))
      wrong++;
    else if (test_out[i] != test_ref_out[i])
      repr++;
  }

  unsigned int x100 = t ? test_ref_cycles * 100 / t : 0; // no floats
  printf("%-36s %8u %4u.%02ux %6d %6d\n", name, t, x100 / 100, x100 % 100, wrong, repr);
  return wrong;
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
