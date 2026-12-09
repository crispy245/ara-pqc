#include <stdint.h>
#include <riscv_vector.h>
#include <snrt.h>
#include "params.h"
#include "poly.h"
#include "ntt.h"       /* zetas */
#include "rvv_arith.h"

/* Zeta of each coefficient pair for basemul, in L1 (the vector unit only sees
 * L1): pair j uses +zetas[64 + j/2] if j is even, -zetas[64 + j/2] if odd. */
static int16_t *basemul_zetas;

void poly_rvv_init(void)
{
  basemul_zetas = (int16_t *)snrt_l1alloc(KYBER_N / 2 * sizeof(int16_t));
  for (int j = 0; j < KYBER_N / 2; j++)
    basemul_zetas[j] = (j & 1) ? -zetas[64 + j / 2] : zetas[64 + j / 2];
}

void poly_reduce_rvv(poly *r)
{
  size_t vl;
  for (size_t i = 0; i < KYBER_N; i += vl) {
    vl = __riscv_vsetvl_e16m1(KYBER_N - i);
    vint16m1_t v = __riscv_vle16_v_i16m1(&r->coeffs[i], vl);
    v = fq_barrett(v, vl);
    __riscv_vse16_v_i16m1(&r->coeffs[i], v, vl);
  }
}

void poly_tomont_rvv(poly *r)
{
  const int16_t f = (1ULL << 32) % KYBER_Q;
  size_t vl;
  for (size_t i = 0; i < KYBER_N; i += vl) {
    vl = __riscv_vsetvl_e16m1(KYBER_N - i);
    vint16m1_t v = __riscv_vle16_v_i16m1(&r->coeffs[i], vl);
    v = fqmul_vx(v, f, vl);
    __riscv_vse16_v_i16m1(&r->coeffs[i], v, vl);
  }
}

void poly_add_rvv(poly *r, const poly *a, const poly *b)
{
  size_t vl;
  for (size_t i = 0; i < KYBER_N; i += vl) {
    vl = __riscv_vsetvl_e16m1(KYBER_N - i);
    vint16m1_t va = __riscv_vle16_v_i16m1(&a->coeffs[i], vl);
    vint16m1_t vb = __riscv_vle16_v_i16m1(&b->coeffs[i], vl);
    __riscv_vse16_v_i16m1(&r->coeffs[i], __riscv_vadd_vv_i16m1(va, vb, vl), vl);
  }
}

void poly_sub_rvv(poly *r, const poly *a, const poly *b)
{
  size_t vl;
  for (size_t i = 0; i < KYBER_N; i += vl) {
    vl = __riscv_vsetvl_e16m1(KYBER_N - i);
    vint16m1_t va = __riscv_vle16_v_i16m1(&a->coeffs[i], vl);
    vint16m1_t vb = __riscv_vle16_v_i16m1(&b->coeffs[i], vl);
    __riscv_vse16_v_i16m1(&r->coeffs[i], __riscv_vsub_vv_i16m1(va, vb, vl), vl);
  }
}

/* 128 independent products in Zq[X]/(X^2 - zeta), one pair per lane:
 *   r0 = a1*b1*zeta + a0*b0
 *   r1 = a0*b1 + a1*b0
 * Even/odd coefficients are split with stride-4-byte loads/stores. */
void poly_basemul_montgomery_rvv(poly *r, const poly *a, const poly *b)
{
  const ptrdiff_t s = 2 * sizeof(int16_t); /* one pair */
  size_t vl;
  for (size_t j = 0; j < KYBER_N / 2; j += vl) {
    vl = __riscv_vsetvl_e16m1(KYBER_N / 2 - j);
    vint16m1_t a0 = __riscv_vlse16_v_i16m1(&a->coeffs[2 * j],     s, vl);
    vint16m1_t a1 = __riscv_vlse16_v_i16m1(&a->coeffs[2 * j + 1], s, vl);
    vint16m1_t b0 = __riscv_vlse16_v_i16m1(&b->coeffs[2 * j],     s, vl);
    vint16m1_t b1 = __riscv_vlse16_v_i16m1(&b->coeffs[2 * j + 1], s, vl);
    vint16m1_t z  = __riscv_vle16_v_i16m1(&basemul_zetas[j], vl);

    vint16m1_t r0 = fqmul_vv(fqmul_vv(a1, b1, vl), z, vl);
    r0 = __riscv_vadd_vv_i16m1(r0, fqmul_vv(a0, b0, vl), vl);
    vint16m1_t r1 = __riscv_vadd_vv_i16m1(fqmul_vv(a0, b1, vl),
                                          fqmul_vv(a1, b0, vl), vl);

    __riscv_vsse16_v_i16m1(&r->coeffs[2 * j],     s, r0, vl);
    __riscv_vsse16_v_i16m1(&r->coeffs[2 * j + 1], s, r1, vl);
  }
}
