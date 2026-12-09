// Test helpers for the ML-KEM poly kernels: scalar vs RVV, same input.
//
//   test_poly1("poly_reduce", poly_reduce_scalar, poly_reduce_rvv, INT16_MAX);
//   test_poly3("poly_add",    poly_add_scalar,    poly_add_rvv,    KYBER_Q);
//
// Prints one row per kernel; on a mismatch it also prints the bad rows.
//   wrong : coefficients that differ mod q        (must be 0)
//   repr  : same mod q, different representative  (ok unless exact is needed)
// `lim`: inputs are random in [-lim, lim] (use what the scalar code expects).

#pragma once

#include <benchmark.h>
#include <snrt.h>
#include <stdint.h>
#include <stdio.h>

#include "kernel/ref/params.h"
#include "kernel/ref/poly.h"

typedef void (*poly1_fn)(poly *);                             // in place
typedef void (*poly3_fn)(poly *, const poly *, const poly *); // r = f(a, b)

// ---------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------

static void print_poly(const char *name, const poly *p) {
  printf("%s:\n", name);
  for (int i = 0; i < KYBER_N; i += 16) {
    printf("  [%3d]", i);
    for (int j = 0; j < 16; j++)
      printf(" %6d", p->coeffs[i + j]);
    printf("\n");
  }
}

// Only the rows where ref and out differ, bad lanes marked with '*'.
static void print_diff(const poly *ref, const poly *out) {
  for (int i = 0; i < KYBER_N; i += 16) {
    int bad = 0;
    for (int j = 0; j < 16; j++)
      bad |= ref->coeffs[i + j] != out->coeffs[i + j];
    if (!bad)
      continue;
    printf("  ref [%3d]", i);
    for (int j = 0; j < 16; j++) printf(" %6d", ref->coeffs[i + j]);
    printf("\n  out [%3d]", i);
    for (int j = 0; j < 16; j++) printf(" %6d", out->coeffs[i + j]);
    printf("\n           ");
    for (int j = 0; j < 16; j++)
      printf("      %c", ref->coeffs[i + j] != out->coeffs[i + j] ? '*' : ' ');
    printf("\n");
  }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

static uint32_t test_seed = 1;

// Random coefficients in [-lim, lim]; the first ones hit the edges.
static void fill_poly(poly *p, int32_t lim) {
  for (int i = 0; i < KYBER_N; i++) {
    test_seed = test_seed * 1664525u + 1013904223u; // LCG
    p->coeffs[i] = (int16_t)((int32_t)((test_seed >> 8) % (2 * lim + 1)) - lim);
  }
  p->coeffs[0] = (int16_t)-lim;
  p->coeffs[1] = (int16_t)lim;
  p->coeffs[2] = 0;
}

// ---------------------------------------------------------------------------
// Compare + report
// ---------------------------------------------------------------------------

static poly *t_a, *t_b, *t_ref, *t_out; // in L1 (the vector unit only sees L1)

static void test_alloc(void) {
  if (t_a)
    return;
  t_a = snrt_l1alloc(sizeof(poly));
  t_b = snrt_l1alloc(sizeof(poly));
  t_ref = snrt_l1alloc(sizeof(poly));
  t_out = snrt_l1alloc(sizeof(poly));
  printf("%-24s %8s %8s %8s %6s %6s\n", "kernel", "scalar", "rvv", "speedup",
         "wrong", "repr");
}

static inline int mod_q(int x) {
  x %= KYBER_Q;
  return x < 0 ? x + KYBER_Q : x;
}

static int test_report(const char *name, unsigned t_s, unsigned t_v) {
  int wrong = 0, repr = 0;
  for (int i = 0; i < KYBER_N; i++) {
    if (mod_q(t_out->coeffs[i]) != mod_q(t_ref->coeffs[i]))
      wrong++;
    else if (t_out->coeffs[i] != t_ref->coeffs[i])
      repr++;
  }
  unsigned x100 = t_v ? t_s * 100 / t_v : 0; // no floats
  printf("%-24s %8u %8u %5u.%02ux %6d %6d\n", name, t_s, t_v, x100 / 100,
         x100 % 100, wrong, repr);
  if (wrong)
    print_diff(t_ref, t_out);
  return wrong;
}

// Each kernel runs twice; run 0 only warms up the icache.
#define TEST_TIME(t, setup, call)                                            \
  for (int run_ = 0; run_ < 2; run_++) {                                     \
    setup;                                                                   \
    t = benchmark_get_cycle();                                               \
    call;                                                                    \
    (void)*(volatile int16_t *)t_out->coeffs; /* wait for vector stores */   \
    t = benchmark_get_cycle() - t;                                           \
  }

// In-place kernels: poly_reduce, poly_tomont, poly_ntt, ...
static int test_poly1(const char *name, poly1_fn ref, poly1_fn fn, int32_t lim) {
  unsigned t_s = 0, t_v = 0;
  test_alloc();
  fill_poly(t_a, lim);
  TEST_TIME(t_s, *t_ref = *t_a, ref(t_ref));
  TEST_TIME(t_v, *t_out = *t_a, fn(t_out));
  return test_report(name, t_s, t_v);
}

// r = f(a, b) kernels: poly_add, poly_sub, poly_basemul_montgomery, ...
static int test_poly3(const char *name, poly3_fn ref, poly3_fn fn, int32_t lim) {
  unsigned t_s = 0, t_v = 0;
  test_alloc();
  fill_poly(t_a, lim);
  fill_poly(t_b, lim);
  TEST_TIME(t_s, , ref(t_ref, t_a, t_b));
  TEST_TIME(t_v, , fn(t_out, t_a, t_b));
  return test_report(name, t_s, t_v);
}
