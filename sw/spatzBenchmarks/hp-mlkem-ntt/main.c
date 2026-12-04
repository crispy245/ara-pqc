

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
    snrt_dma_start_1d(zeta_tab, zetas, 128 * sizeof(int16_t));
    snrt_dma_wait_all();

    unsigned int vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    PRINTF("ML-KEM NTT, VLEN = %u bits\n", vlenb * 8);

    // unsigned int t_scalar = scalar_ntt(poly_ref);
    // unsigned int t_vec = vector_ntt(ntt_rvv, poly_vec, zeta_tab);
    // unsigned int t_regs = vector_ntt(ntt_rvv_regs, poly_regs, zeta_tab);
    // PRINTF("Scalar NTT:            %u cycles\n", t_scalar);
    // PRINTF("Vector NTT (ntt_rvv):  %u cycles\n", t_vec);
    // PRINTF("Vector NTT (rvv_regs): %u cycles\n", t_regs);

    // errors += compare_poly("ntt_rvv", poly_ref, poly_vec, 0);
    // errors += compare_poly("ntt_rvv_regs", poly_ref, poly_regs, 0);

    // --- correctness tests -------------------------------------------------
    // test_kernel(name, scalar_ref, vector_kernel, zetas, seed, verbose)
    //   seed 0 = ramp input (readable), seed != 0 = random input
    //   verbose 1 = print the input and the rows that differ
    // Printing is slow in simulation: keep verbose = 0 unless debugging.
    errors += test_helpers();
    errors += test_kernel("ntt_rvv", ntt, ntt_rvv, zeta_tab, 1, 0);
    errors += test_kernel("ntt_rvv_regs", ntt, ntt_rvv_regs, zeta_tab, 1, 0);
    errors += test_kernel("intt_rvv", invntt, intt_rvv, zeta_tab, 0, 0);
  }
  snrt_cluster_hw_barrier();

  return errors;
}
