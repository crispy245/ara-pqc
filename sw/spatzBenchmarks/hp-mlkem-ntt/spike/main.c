// Spike build of the ML-KEM RVV kernels: correctness only, any VLEN.
// The kernels and test_utils.h are shared with the Spatz build (../).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Shims for what the Spatz runtime normally provides.
#define TEST_ALLOC(bytes) malloc(bytes)
static inline unsigned int benchmark_get_cycle(void) {
  unsigned int c;
  asm volatile("csrr %0, mcycle" : "=r"(c)); // on spike this is ~instret
  return c;
}

#include "../kernel/ntt.c"
#include "../kernel/reduce.c"
#include "../kernel/ntt_rvv.c"
#include "../test_utils.h"

int main(void) {
  int errors = 0;
  unsigned int vlenb;
  asm volatile("csrr %0, vlenb" : "=r"(vlenb));
  printf("spike: VLEN = %u bits\n", vlenb * 8);

  int16_t *zeta_tab = malloc(128 * sizeof(int16_t));
  for (int i = 0; i < 128; i++)
    zeta_tab[i] = zetas[i];

  // test_kernel(name, scalar_ref, vector_kernel, zetas, seed, verbose)
  errors += test_helpers();
  errors += test_kernel("ntt_rvv", ntt, ntt_rvv, zeta_tab, 1, 0);
  if (vlenb * 8 >= 256) // ntt_rvv_regs hard-codes vl = 16 (needs VLEN >= 256)
    errors += test_kernel("ntt_rvv_regs", ntt, ntt_rvv_regs, zeta_tab, 1, 0);
  errors += test_kernel("intt_rvv", invntt, intt_rvv, zeta_tab, 0, 0);

  printf("%s (%d errors)\n", errors ? "FAILED" : "ALL PASSED", errors);
  return errors;
}
