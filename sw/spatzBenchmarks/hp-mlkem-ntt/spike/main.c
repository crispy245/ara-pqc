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


void narrow_test(int16_t r[256])
{
  size_t vp = __riscv_vsetvl_e32m2(16);   // how many pairs
  size_t vl = 2 * vp;                     // how many coefficients

  int32_t *p = (int32_t *)r;              // p[0] is coeffs 0,1   p[1] is coeffs 2,3 ...

  // 32 = stride in bytes = 16 coefficients = jump to the next block
  vint32m2_t x0 = __riscv_vlse32_v_i32m2(p+0, 32, vp);
  vint16m2_t c0 = __riscv_vreinterpret_v_i32m2_i16m2(x0);

  vint32m2_t x1 = __riscv_vlse32_v_i32m2(p+7, 32, vp);
  vint16m2_t c1 = __riscv_vreinterpret_v_i32m2_i16m2(x1);

  vint16m2_t add = __riscv_vadd_vv_i16m2(c0,c1,vl);

  printf("c0 : \n");
  print_vec(c0,vl);
  printf("c1 : \n");
  print_vec(c1,vl);
  printf("addition : \n");
  print_vec(add,vl);

  vint32m2_t add_re_int = __riscv_vreinterpret_v_i16m2_i32m2(add);
  print_vec(add_re_int,vp);


  // your turn: load c4, the register that starts at coefficient 8
}



int main(void) {
  int errors = 0;
  unsigned int vlenb;
  asm volatile("csrr %0, vlenb" : "=r"(vlenb));
  printf("spike: VLEN = %u bits\n", vlenb * 8);

  int16_t *zeta_tab = malloc(128 * sizeof(int16_t));
  for (int i = 0; i < 128; i++)
    zeta_tab[i] = zetas[i];

  zeta_pairs = malloc(7 * 32 * sizeof(int16_t));
  build_zeta_pairs(zeta_pairs, zeta_tab);

  test_ref("ntt", ntt, 1); // scalar reference, runs once
  // errors += test_kernel("ntt_rvv", ntt_rvv, zeta_tab);
  // errors += test_kernel("ntt_rvv_precomp_zq", ntt_rvv_precomp_zq, zeta_tab);
  errors += test_kernel("ntt_rvv_regs", ntt_rvv_regs, zeta_tab);
  errors += test_kernel("ntt_rvv_regs_precomp_zq", ntt_rvv_regs_precomp_zq, zeta_tab);
  errors += test_kernel("ntt_rvv_regs_narrow_too_precomp_zq", ntt_rvv_regs_narrow_too_precomp_zq, zeta_tab);

  test_ref("invntt", invntt, 1);
  errors += test_kernel("intt_rvv", intt_rvv, zeta_tab);
  errors += test_kernel("intt_rvv_regs_narrow_too_precomp_zq", intt_rvv_regs_narrow_too_precomp_zq, zeta_tab);

  int16_t r[256];
  fill_poly(r,0);
  // narrow_test(r);
  // ntt_rvv_regs_narrow_too_precomp_zq(r,zeta_tab);
  // printf("%s (%d errors)\n", errors ? "FAILED" : "ALL PASSED", errors);
  return errors;
}
