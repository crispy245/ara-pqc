

#include <benchmark.h>
#include <debug.h>
#include <snrt.h>
#include <stdio.h>
#include <string.h>

#include "kernel/ntt.c"
#include "kernel/reduce.c"
#include "kernel/ntt_rvv.c"

#define NTT_N 256

// The cycle count doesn't depend on the input
static void init_poly(int16_t *poly) {
  for (int i = 0; i < NTT_N; i++)
    poly[i] = i;
}

// Each NTT runs once untimed to warm up the I-cache, then once timed.
static unsigned int scalar_ntt(int16_t *poly) {
  init_poly(poly);
  ntt(poly);

  init_poly(poly);
  unsigned int timer = benchmark_get_cycle();
  ntt(poly);
  return benchmark_get_cycle() - timer;
}

static unsigned int vector_ntt(int16_t *poly, const int16_t *zeta_tab) {
  init_poly(poly);
  ntt_rvv(poly, zeta_tab);

  init_poly(poly);
  unsigned int timer = benchmark_get_cycle();
  ntt_rvv(poly, zeta_tab);
  return benchmark_get_cycle() - timer;
}

int main() {
  const unsigned int cid = snrt_cluster_core_idx();
  int errors = 0;

  if (cid == 0) {
    // The vector unit only reaches L1, so the polynomials and the zeta
    // table live there (the global zetas[] is in DRAM).
    int16_t *poly_ref = (int16_t *)snrt_l1alloc(NTT_N * sizeof(int16_t));
    int16_t *poly_vec = (int16_t *)snrt_l1alloc(NTT_N * sizeof(int16_t));
    int16_t *zeta_tab = (int16_t *)snrt_l1alloc(128 * sizeof(int16_t));
    snrt_dma_start_1d(zeta_tab, zetas, 128 * sizeof(int16_t));
    snrt_dma_wait_all();

    unsigned int vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    PRINTF("ML-KEM NTT, VLEN = %u bits\n", vlenb * 8);

    unsigned int t_scalar = scalar_ntt(poly_ref);
    unsigned int t_vector = vector_ntt(poly_vec, zeta_tab);
    PRINTF("Scalar NTT: %u cycles\n", t_scalar);
    PRINTF("Vector NTT: %u cycles\n", t_vector);

    for (int i = 0; i < NTT_N; i++) {
      if (poly_ref[i] != poly_vec[i]) {
        if (errors < 10)
          PRINTF("Mismatch at %d: scalar %d, vector %d\n", i, poly_ref[i],
                 poly_vec[i]);
        errors++;
      }
    }
    if (errors)
      PRINTF("FAIL: %d mismatches\n", errors);
    else
      PRINTF("PASS: vector NTT matches the scalar reference\n");
  }
  snrt_cluster_hw_barrier();

  return errors;
}
