

#include <benchmark.h>
#include <debug.h>
#include <snrt.h>
#include <stdio.h>
#include <string.h>

#include "kernel/ntt.c"
#include "kernel/reduce.c"
#include "kernel/ntt_rvv.c"
#include "test_utils.h"

#define NTT_N 256

// The cycle count doesn't depend on the input
static void init_poly(int16_t *poly) {
  for (int i = 0; i < NTT_N; i++)
    poly[i] = i;
}

// Each NTT runs once untimed, then once timed.
static unsigned int scalar_ntt(int16_t *poly) {
  init_poly(poly);
  ntt(poly);
  
  init_poly(poly);
  unsigned int timer = benchmark_get_cycle();
  ntt(poly);
  return benchmark_get_cycle() - timer;
}

typedef void (*vec_ntt_fn)(int16_t *, const int16_t *);

static unsigned int vector_ntt(vec_ntt_fn fn, int16_t *poly,
                               const int16_t *zeta_tab) {
  init_poly(poly);
  fn(poly, zeta_tab);

  init_poly(poly);
  unsigned int timer = benchmark_get_cycle();
  fn(poly, zeta_tab);
  return benchmark_get_cycle() - timer;
}


int main() {
  const unsigned int cid = snrt_cluster_core_idx();
  int errors = 0;

  if (cid == 0) {
    printf("hola!");
    int16_t *poly_ref = (int16_t *)snrt_l1alloc(NTT_N * sizeof(int16_t));
    int16_t *poly_vec = (int16_t *)snrt_l1alloc(NTT_N * sizeof(int16_t));
    int16_t *poly_regs = (int16_t *)snrt_l1alloc(NTT_N * sizeof(int16_t));
    int16_t *zeta_tab = (int16_t *)snrt_l1alloc(128 * sizeof(int16_t));
    zeta_pairs = (int16_t *)snrt_l1alloc(7 * 32 * sizeof(int16_t));
    snrt_dma_start_1d(zeta_tab, zetas, 128 * sizeof(int16_t));
    snrt_dma_wait_all();
    build_zeta_pairs(zeta_pairs, zeta_tab);

    unsigned int vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    PRINTF("ML-KEM NTT, VLEN = %u bits\n", vlenb * 8);


    // test_ref("ntt", ntt, 1); // scalar reference, runs once
    // errors += test_kernel("ntt_rvv", ntt_rvv, zeta_tab);
    // errors += test_kernel("ntt_rvv_precomp_zq", ntt_rvv_precomp_zq, zeta_tab);
    // errors += test_kernel("ntt_rvv_regs", ntt_rvv_regs, zeta_tab);
    // errors += test_kernel("ntt_rvv_regs_precomp_zq", ntt_rvv_regs_precomp_zq, zeta_tab);
    // errors += test_kernel("ntt_rvv_regs_narrow_too_precomp_zq", ntt_rvv_regs_narrow_too_precomp_zq, zeta_tab);

    test_ref("invntt", invntt, 1);
    errors += test_kernel("intt_rvv", intt_rvv, zeta_tab);
    errors += test_kernel("intt_rvv_regs_narrow_too_precomp_zq", intt_rvv_regs_narrow_too_precomp_zq, zeta_tab);
  }
  snrt_cluster_hw_barrier();

  return errors;
}
