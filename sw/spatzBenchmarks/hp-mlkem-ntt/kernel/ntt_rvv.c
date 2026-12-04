/*
 * Copyright (c) The mlkem-native project authors
 * SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
 * some of the code is based off mlkem-native
 * https://github.com/pq-code-package/mlkem-native
 */

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#include "params.h" /* KYBER_Q */
#include "reduce.h" /* QINV */
#include "helper.h"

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


#define MLK_RVV_CT_BFLY_FX(u0, u1, ut, uc, vl)                   \
{                                                                \
                                                                 \
    ut = fqmul_vx(u1, uc, vl);                                   \
                                                                 \
    u1 = __riscv_vsub_vv_i16m1(u0, ut, vl);                      \
    u0 = __riscv_vadd_vv_i16m1(u0, ut, vl);                      \
}


void ntt_rvv(int16_t r[256], const int16_t zeta_tab[128])
{
  unsigned int delta_time = 0;
  unsigned int timer_wide = 0;
  unsigned int timer_narrow = 0;
  for (unsigned len = 128; len >= 2; len >>= 1)
  {
    const unsigned nblocks = 128 / len; /* also the first zeta index */
    const int16_t *z = &zeta_tab[nblocks];

    if (len >= nblocks)
    {
      delta_time = benchmark_get_cycle();
      /* Wide layer: unit-stride halves, scalar zeta per block. */
      for (unsigned b = 0; b < nblocks; b++)
      {
        // its times two sinc we want to jump that WHOLE len
        int16_t *top = &r[2 * len * b];
        int16_t *bot = top + len;
        const int16_t zeta = z[b];
        const int16_t zetaq = z[b]*QINV;
        size_t vl;
        for (size_t j = 0; j < len; j += vl)
        {
          vl = __riscv_vsetvl_e16m1(len - j);
          vint16m1_t u = __riscv_vle16_v_i16m1(top + j, vl);
          vint16m1_t v = __riscv_vle16_v_i16m1(bot + j, vl);
          vint16m1_t t = fqmul_vx_precomp_zq(v, zeta, zetaq,vl);
          vint16m1_t u_plus_t = __riscv_vadd_vv_i16m1(u, t, vl);
          vint16m1_t u_minus_t = __riscv_vsub_vv_i16m1(u, t, vl);
          __riscv_vse16_v_i16m1(bot + j, u_minus_t, vl);
          __riscv_vse16_v_i16m1(top + j, u_plus_t, vl);
        }
      }
      timer_wide += benchmark_get_cycle() - delta_time;
    }
    else
    {
      /* Narrow layer: strided across blocks, vector of zetas. */
      delta_time = benchmark_get_cycle();
      const ptrdiff_t stride = (ptrdiff_t)(2 * len * sizeof(int16_t));
      size_t vl;
      for (size_t b = 0; b < nblocks; b += vl)
      {
        vl = __riscv_vsetvl_e16m1(nblocks - b);
        vint16m1_t zv = __riscv_vle16_v_i16m1(&z[b], vl);
        for (unsigned j = 0; j < len; j++)
        {
          int16_t *top = &r[2 * len * b + j];
          int16_t *bot = top + len;
          vint16m1_t u = __riscv_vlse16_v_i16m1(top, stride, vl);
          vint16m1_t v = __riscv_vlse16_v_i16m1(bot, stride, vl);
          vint16m1_t t = fqmul_vv(v, zv, vl);
          __riscv_vsse16_v_i16m1(bot, stride, __riscv_vsub_vv_i16m1(u, t, vl), vl);
          __riscv_vsse16_v_i16m1(top, stride, __riscv_vadd_vv_i16m1(u, t, vl), vl);
        }
      }
      timer_narrow += benchmark_get_cycle() - delta_time;
    }
  }
  // printf("ntt_rvv: Wide cycles : %d, Narrow cycles : %d \n",timer_wide,timer_narrow);
}


void intt_rvv(int16_t r[256], const int16_t zeta_tab[128])
{
  unsigned int delta_time = 0;
  unsigned int timer_wide = 0;
  unsigned int timer_narrow = 0;
  const int16_t f = 1441; // mont^2/128
  for (unsigned len = 2; len <= 128; len <<= 1)
  {
    const unsigned nblocks = 128 / len;
    const int16_t *z = &zeta_tab[nblocks];

    if (len >= nblocks)
    {
      delta_time = benchmark_get_cycle();
      /* Wide layer: unit-stride halves, scalar zeta per block. */
      for (unsigned b = 0; b < nblocks; b++)
      {
        // its times two sinc we want to jump that WHOLE len
        int16_t *top = &r[2 * len * b];
        int16_t *bot = top + len;
        const int16_t zeta = z[nblocks-b-1];
        size_t vl;
        for (size_t j = 0; j < len; j += vl)
        {
          vl = __riscv_vsetvl_e16m1(len - j);
          vint16m1_t u = __riscv_vle16_v_i16m1(top + j, vl);
          vint16m1_t v = __riscv_vle16_v_i16m1(bot + j, vl);
          vint16m1_t u_plus_v = __riscv_vadd_vv_i16m1(u,v,vl);
          vint16m1_t u_plus_v_red = fq_barrett(u_plus_v,vl);
          vint16m1_t v_minus_u_red = __riscv_vsub_vv_i16m1(v,u,vl);
          vint16m1_t t = fqmul_vx(v_minus_u_red, zeta, vl);
          __riscv_vse16_v_i16m1(bot+j, t, vl);
          __riscv_vse16_v_i16m1(top+j, u_plus_v_red, vl);
        }
      }
      timer_wide += benchmark_get_cycle() - delta_time;
    }
    else
    {
      /* Narrow layer: strided across blocks, vector of zetas. */
      delta_time = benchmark_get_cycle();
      const ptrdiff_t stride = (ptrdiff_t)(2 * len * sizeof(int16_t));
      size_t vl;
      for (size_t b = 0; b < nblocks; b += vl)
      {
        vl = __riscv_vsetvl_e16m1(nblocks - b);
        vint16m1_t zv = __riscv_vlse16_v_i16m1(&z[nblocks - 1 - b], -(ptrdiff_t)sizeof(int16_t), vl);        
        for (unsigned j = 0; j < len; j++)
        {
          uint16_t *top = &r[2 * len * b + j];
          int16_t *bot = top + len;
          //t = r[j];
          vint16m1_t u = __riscv_vlse16_v_i16m1(top, stride, vl);

          vint16m1_t v = __riscv_vlse16_v_i16m1(bot, stride, vl);

          //barrett_reduce(t + r[j + len]);
          vint16m1_t u_plus_v = __riscv_vadd_vv_i16m1(u,v,vl);
          vint16m1_t u_plus_v_red = fq_barrett(u_plus_v,vl);

          // printf("Vector r[j] = t + r[j+len]  \n");
          // print_vec(u_plus_v_red,vl);
          // printf("Vector  t   \n");
          // print_vec(u,vl);
          // printf("Vector  r[j+len]   \n");
          // print_vec(v,vl);
          // return;
          vint16m1_t v_minus_u_red = __riscv_vsub_vv_i16m1(v,u,vl);
          vint16m1_t t = fqmul_vv(v_minus_u_red, zv, vl);
          __riscv_vsse16_v_i16m1(bot, stride, t, vl);
          __riscv_vsse16_v_i16m1(top, stride, u_plus_v_red, vl);
        }
      }
      timer_narrow += benchmark_get_cycle() - delta_time;
    }

    
  }    
  // printf("\n\n\n\nVector final result: \n");
  // for (size_t i = 0; i < 256; i++)
  // {
  //   // printf("[%d] ",r[i]);
  // }
  // printf("done!\n");
  size_t vl = 0;
  for (size_t i = 0; i < 256; i += vl)
  {
    vl = __riscv_vsetvl_e16m1(256-i);
    // printf("i is = %d \n",i);
    int16_t *r_pointer = &r[i];
    // printf("vl is now %d: ",vl);
    vint16m1_t u = __riscv_vle16_v_i16m1(r_pointer, vl);
    vint16m1_t fqmul = fqmul_vx(u,f,vl);
    __riscv_vse16_v_i16m1(r_pointer,fqmul,vl);
    r_pointer += vl;
  }
  
  // printf("Wide cycles : %d, Narrow cycles : %d \n",timer_wide,timer_narrow);
}



void ntt_rvv_regs(int16_t r[256], const int16_t zeta_tab[128])
{

  unsigned int timer = benchmark_get_cycle();
  size_t vl = 16;
  
  vint16m1_t vt;
  vint16m1_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf;
  
  v0 = __riscv_vle16_v_i16m1(&r[0x00], vl);
  v1 = __riscv_vle16_v_i16m1(&r[0x10], vl);
  v2 = __riscv_vle16_v_i16m1(&r[0x20], vl);
  v3 = __riscv_vle16_v_i16m1(&r[0x30], vl);
  v4 = __riscv_vle16_v_i16m1(&r[0x40], vl);
  v5 = __riscv_vle16_v_i16m1(&r[0x50], vl);
  v6 = __riscv_vle16_v_i16m1(&r[0x60], vl);
  v7 = __riscv_vle16_v_i16m1(&r[0x70], vl);
  v8 = __riscv_vle16_v_i16m1(&r[0x80], vl);
  v9 = __riscv_vle16_v_i16m1(&r[0x90], vl);
  va = __riscv_vle16_v_i16m1(&r[0xa0], vl);
  vb = __riscv_vle16_v_i16m1(&r[0xb0], vl);
  vc = __riscv_vle16_v_i16m1(&r[0xc0], vl);
  vd = __riscv_vle16_v_i16m1(&r[0xd0], vl);
  ve = __riscv_vle16_v_i16m1(&r[0xe0], vl);
  vf = __riscv_vle16_v_i16m1(&r[0xf0], vl);
  
  /* len = 128: 1 block, zeta_tab[1] */
  MLK_RVV_CT_BFLY_FX(v0, v8, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v1, v9, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v2, va, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v3, vb, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v4, vc, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v5, vd, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v6, ve, vt, zeta_tab[1], vl);
  MLK_RVV_CT_BFLY_FX(v7, vf, vt, zeta_tab[1], vl);

  /* len = 64: 2 blocks, zeta_tab[2..3] */
  MLK_RVV_CT_BFLY_FX(v0, v4, vt, zeta_tab[2], vl);
  MLK_RVV_CT_BFLY_FX(v1, v5, vt, zeta_tab[2], vl);
  MLK_RVV_CT_BFLY_FX(v2, v6, vt, zeta_tab[2], vl);
  MLK_RVV_CT_BFLY_FX(v3, v7, vt, zeta_tab[2], vl);
  MLK_RVV_CT_BFLY_FX(v8, vc, vt, zeta_tab[3], vl);
  MLK_RVV_CT_BFLY_FX(v9, vd, vt, zeta_tab[3], vl);
  MLK_RVV_CT_BFLY_FX(va, ve, vt, zeta_tab[3], vl);
  MLK_RVV_CT_BFLY_FX(vb, vf, vt, zeta_tab[3], vl);

  /* len = 32: 4 blocks, zeta_tab[4..7] */
  MLK_RVV_CT_BFLY_FX(v0, v2, vt, zeta_tab[4], vl);
  MLK_RVV_CT_BFLY_FX(v1, v3, vt, zeta_tab[4], vl);
  MLK_RVV_CT_BFLY_FX(v4, v6, vt, zeta_tab[5], vl);
  MLK_RVV_CT_BFLY_FX(v5, v7, vt, zeta_tab[5], vl);
  MLK_RVV_CT_BFLY_FX(v8, va, vt, zeta_tab[6], vl);
  MLK_RVV_CT_BFLY_FX(v9, vb, vt, zeta_tab[6], vl);
  MLK_RVV_CT_BFLY_FX(vc, ve, vt, zeta_tab[7], vl);
  MLK_RVV_CT_BFLY_FX(vd, vf, vt, zeta_tab[7], vl);

  /* len = 16: 8 blocks, zeta_tab[8..15] */
  MLK_RVV_CT_BFLY_FX(v0, v1, vt, zeta_tab[8], vl);
  MLK_RVV_CT_BFLY_FX(v2, v3, vt, zeta_tab[9], vl);
  MLK_RVV_CT_BFLY_FX(v4, v5, vt, zeta_tab[10], vl);
  MLK_RVV_CT_BFLY_FX(v6, v7, vt, zeta_tab[11], vl);
  MLK_RVV_CT_BFLY_FX(v8, v9, vt, zeta_tab[12], vl);
  MLK_RVV_CT_BFLY_FX(va, vb, vt, zeta_tab[13], vl);
  MLK_RVV_CT_BFLY_FX(vc, vd, vt, zeta_tab[14], vl);
  MLK_RVV_CT_BFLY_FX(ve, vf, vt, zeta_tab[15], vl);

  __riscv_vse16_v_i16m1(&r[0x00], v0, vl);
  __riscv_vse16_v_i16m1(&r[0x10], v1, vl);
  __riscv_vse16_v_i16m1(&r[0x20], v2, vl);
  __riscv_vse16_v_i16m1(&r[0x30], v3, vl);
  __riscv_vse16_v_i16m1(&r[0x40], v4, vl);
  __riscv_vse16_v_i16m1(&r[0x50], v5, vl);
  __riscv_vse16_v_i16m1(&r[0x60], v6, vl);
  __riscv_vse16_v_i16m1(&r[0x70], v7, vl);
  __riscv_vse16_v_i16m1(&r[0x80], v8, vl);
  __riscv_vse16_v_i16m1(&r[0x90], v9, vl);
  __riscv_vse16_v_i16m1(&r[0xa0], va, vl);
  __riscv_vse16_v_i16m1(&r[0xb0], vb, vl);
  __riscv_vse16_v_i16m1(&r[0xc0], vc, vl);
  __riscv_vse16_v_i16m1(&r[0xd0], vd, vl);
  __riscv_vse16_v_i16m1(&r[0xe0], ve, vl);
  __riscv_vse16_v_i16m1(&r[0xf0], vf, vl);
  timer = benchmark_get_cycle() - timer;

  // printf("Wide part took %d: cycles\n",timer);
  
  timer =  benchmark_get_cycle();
  /* Narrow layers: same code as the narrow branch of ntt_rvv. */
  for (unsigned len = 8; len >= 2; len >>= 1)
  {
    const unsigned nblocks = 128 / len;
    const int16_t *z = &zeta_tab[nblocks];
    const ptrdiff_t stride = (ptrdiff_t)(2 * len * sizeof(int16_t));
    for (size_t b = 0; b < nblocks; b += vl)
    {
      vl = __riscv_vsetvl_e16m1(nblocks - b);
      vint16m1_t zv = __riscv_vle16_v_i16m1(&z[b], vl);
      for (unsigned j = 0; j < len; j++)
      {
        int16_t *top = &r[2 * len * b + j];
        int16_t *bot = top + len;
        vint16m1_t u = __riscv_vlse16_v_i16m1(top, stride, vl);
        vint16m1_t v = __riscv_vlse16_v_i16m1(bot, stride, vl);
        vint16m1_t t = fqmul_vv(v, zv, vl);
        __riscv_vsse16_v_i16m1(bot, stride, __riscv_vsub_vv_i16m1(u, t, vl), vl);
        __riscv_vsse16_v_i16m1(top, stride, __riscv_vadd_vv_i16m1(u, t, vl), vl);
      }
    }
  }
  timer = benchmark_get_cycle() - timer;
  // printf("Narrow part took %d: cycles\n",timer);
}

