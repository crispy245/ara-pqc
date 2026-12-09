#ifndef RVV_ARITH_H
#define RVV_ARITH_H
/* Lane-wise mod-q helpers shared by the RVV kernels (ntt_rvv.c, poly_rvv.c) */

#include <riscv_vector.h>
#include <stdint.h>
#include "params.h" /* KYBER_Q */
#include "reduce.h" /* QINV */

// Based upon mlkem-native 
/* Montgomery multiply a*b*2^-16 mod q, lane-wise. Bit-identical to
 * montgomery_reduce((int32_t)a * b). */
static inline vint16m1_t fqmul_vx(vint16m1_t a, int16_t b, size_t vl)
{
  vint16m1_t hi = __riscv_vmulh_vx_i16m1(a, b, vl); /* (a*b) >> 16    */
  vint16m1_t lo = __riscv_vmul_vx_i16m1(a, b, vl);  /* (a*b) & 0xffff */
  vint16m1_t t = __riscv_vmul_vx_i16m1(lo, QINV, vl);
  t = __riscv_vmulh_vx_i16m1(t, KYBER_Q, vl);
  return __riscv_vsub_vv_i16m1(hi, t, vl);
}  


static inline vint16m1_t fqmul_vx_precomp_zq(vint16m1_t a, int16_t z, int16_t zq, size_t vl)
{
  vint16m1_t hi = __riscv_vmulh_vx_i16m1(a, z, vl);
  vint16m1_t t  = __riscv_vmul_vx_i16m1(a, zq, vl);   // replaces 2 multiplies, zq must be zeta*QINV
  t = __riscv_vmulh_vx_i16m1(t, KYBER_Q, vl);
  return __riscv_vsub_vv_i16m1(hi, t, vl);
}  

// Based upon mlkem-native 
static inline vint16m1_t fqmul_vv(vint16m1_t a, vint16m1_t b, size_t vl)
{
  vint16m1_t hi = __riscv_vmulh_vv_i16m1(a, b, vl);
  vint16m1_t lo = __riscv_vmul_vv_i16m1(a, b, vl);
  vint16m1_t t = __riscv_vmul_vx_i16m1(lo, QINV, vl);
  t = __riscv_vmulh_vx_i16m1(t, KYBER_Q, vl);
  return __riscv_vsub_vv_i16m1(hi, t, vl);
}  

static inline vint16m1_t fqmul_vv_precomp_zq(vint16m1_t a, vint16m1_t z, vint16m1_t zq, size_t vl)
{
  vint16m1_t hi = __riscv_vmulh_vv_i16m1(a, z, vl);
  vint16m1_t t  = __riscv_vmul_vv_i16m1(a, zq, vl);   // zq must be zeta*QINV
  t = __riscv_vmulh_vx_i16m1(t, KYBER_Q, vl);
  return __riscv_vsub_vv_i16m1(hi, t, vl);
}  

static inline vint16m2_t fqmul_vv_precomp_zq_m2(vint16m2_t a, vint16m2_t z, vint16m2_t zq, size_t vl)
{
  vint16m2_t hi = __riscv_vmulh_vv_i16m2(a, z, vl);
  vint16m2_t t  = __riscv_vmul_vv_i16m2(a, zq, vl);   // zq must be zeta*QINV
  t = __riscv_vmulh_vx_i16m2(t, KYBER_Q, vl);
  return __riscv_vsub_vv_i16m2(hi, t, vl);
}  

static inline vint16m2_t fqmul_vv_m2(vint16m2_t a, vint16m2_t b, size_t vl)
{
  vint16m2_t hi = __riscv_vmulh_vv_i16m2(a, b, vl);
  vint16m2_t lo = __riscv_vmul_vv_i16m2(a, b, vl);
  vint16m2_t t  = __riscv_vmul_vx_i16m2(lo, QINV, vl);
  t = __riscv_vmulh_vx_i16m2(t, KYBER_Q, vl);
  return __riscv_vsub_vv_i16m2(hi, t, vl);
}  

// Based upon mlkem-native 
static inline vint16m1_t fq_barrett(vint16m1_t a, size_t vl)
{
  vint16m1_t t;
  const int16_t v = ((1 << 26) + KYBER_Q / 2) / KYBER_Q;

  t = __riscv_vmulh_vx_i16m1(a, v, vl);
  t = __riscv_vadd_vx_i16m1(t, 1 << (25 - 16), vl);
  t = __riscv_vsra_vx_i16m1(t, 26 - 16, vl);
  // t = __riscv_vmul_vx_i16m1(t, KYBER_Q, vl);
  // t = __riscv_vsub_vv_i16m1(a, t, vl);
  t = __riscv_vnmsac_vx_i16m1(a,KYBER_Q,t,vl);
  return t;
}

static inline vint16m2_t fq_barrett_m2(vint16m2_t a, size_t vl)
{
  const int16_t v = ((1 << 26) + KYBER_Q / 2) / KYBER_Q;
  vint16m2_t t = __riscv_vmulh_vx_i16m2(a, v, vl);
  t = __riscv_vadd_vx_i16m2(t, 1 << (25 - 16), vl);
  t = __riscv_vsra_vx_i16m2(t, 26 - 16, vl);
  return __riscv_vnmsac_vx_i16m2(a, KYBER_Q, t, vl);
}

#endif
