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

#define LOAD_PAIRS(p, vp) \
  __riscv_vreinterpret_v_i32m2_i16m2(__riscv_vlse32_v_i32m2(p, 32, vp))
#define STORE_PAIRS(p, v, vp) \
  __riscv_vsse32_v_i32m2(p, 32, __riscv_vreinterpret_v_i16m2_i32m2(v), vp)


  #define MLK_RVV_CT_BFLY_FX(a, b, t, z, vl)                       \
{                                                                \
    t = fqmul_vx(b, z, vl);                                      \
                                                                 \
    b = __riscv_vsub_vv_i16m1(a, t, vl);                         \                                                             
    a = __riscv_vadd_vv_i16m1(a, t, vl);                         \
}    

#define MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(a, b, t, z, zq, vl)        \
{                                                                \
    t = fqmul_vx_precomp_zq(b, z, zq, vl);                       \
                                                                 \
    b = __riscv_vsub_vv_i16m1(a, t, vl);                         \                                                             
    a = __riscv_vadd_vv_i16m1(a, t, vl);                         \
}    



#define MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(a, b, t, z, zq, vl)     \
{                                                                \
    t = fqmul_vv_precomp_zq_m2(b, z, zq, vl);                    \
                                                                 \
    b = __riscv_vsub_vv_i16m2(a, t, vl);                         \
    a = __riscv_vadd_vv_i16m2(a, t, vl);                         \
}

//Last layer (len = 2)
#define MLK_RVV_CT_BFLY_VV_M2(a, b, t, z, vl)                    \
{                                                                \
    t = fqmul_vv_m2(b, z, vl);                                   \
                                                                 \
    b = __riscv_vsub_vv_i16m2(a, t, vl);                         \
    a = __riscv_vadd_vv_i16m2(a, t, vl);                         \
}

static int16_t *zeta_pairs;   // in L1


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


static void fill_row(int16_t *row, const int16_t *z, int first, int step)
{
  for (int b = 0; b < 16; b++)        // 16 blocks
  {
    int16_t zeta = z[first + step * b];
    row[2 * b]     = zeta;            // for the 1st coefficient of the pair
    row[2 * b + 1] = zeta;            // same zeta for the 2nd one
  }
}

static inline vint16m2_t fq_barrett_m2(vint16m2_t a, size_t vl)
{
  const int16_t v = ((1 << 26) + KYBER_Q / 2) / KYBER_Q;
  vint16m2_t t = __riscv_vmulh_vx_i16m2(a, v, vl);
  t = __riscv_vadd_vx_i16m2(t, 1 << (25 - 16), vl);
  t = __riscv_vsra_vx_i16m2(t, 26 - 16, vl);
  return __riscv_vnmsac_vx_i16m2(a, KYBER_Q, t, vl);
}


void build_zeta_pairs(int16_t *zt, const int16_t *z)
{
  fill_row(&zt[32 * 0], z, 16, 1);    // len=8: all four butterflies

  fill_row(&zt[32 * 1], z, 32, 2);    // len=4: (c0,c2) (c1,c3)
  fill_row(&zt[32 * 2], z, 33, 2);    // len=4: (c4,c6) (c5,c7)

  fill_row(&zt[32 * 3], z, 64, 4);    // len=2: (c0,c1)
  fill_row(&zt[32 * 4], z, 65, 4);    // len=2: (c2,c3)
  fill_row(&zt[32 * 5], z, 66, 4);    // len=2: (c4,c5)
  fill_row(&zt[32 * 6], z, 67, 4);    // len=2: (c6,c7)
}


void ntt_rvv_precomp_zq(int16_t r[256], const int16_t zeta_tab[128])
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
        size_t vl;
        for (size_t j = 0; j < len; j += vl)
        {
          vl = __riscv_vsetvl_e16m1(len - j);
          vint16m1_t u = __riscv_vle16_v_i16m1(top + j, vl);
          vint16m1_t v = __riscv_vle16_v_i16m1(bot + j, vl);
          vint16m1_t t = fqmul_vx(v, zeta,vl);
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


void ntt_rvv_regs_precomp_zq(int16_t r[256], const int16_t zeta_tab[128])
{

  unsigned int timer = benchmark_get_cycle();
  size_t vl = 16;
  
  vint16m1_t vt;
  vint16m1_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf;
  
  int16_t zeta_tab_q;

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
  zeta_tab_q = zeta_tab[1] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v8, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v1, v9, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v2, va, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v3, vb, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v4, vc, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v5, vd, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v6, ve, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v7, vf, vt, zeta_tab[1], zeta_tab_q, vl);

  /* len = 64: 2 blocks, zeta_tab[2..3] */
  zeta_tab_q = zeta_tab[2] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v4, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v1, v5, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v2, v6, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v3, v7, vt, zeta_tab[2], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[3] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v8, vc, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v9, vd, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(va, ve, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vb, vf, vt, zeta_tab[3], zeta_tab_q, vl);

  /* len = 32: 4 blocks, zeta_tab[4..7] */
  zeta_tab_q = zeta_tab[4] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v2, vt, zeta_tab[4], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v1, v3, vt, zeta_tab[4], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[5] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v4, v6, vt, zeta_tab[5], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v5, v7, vt, zeta_tab[5], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[6] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v8, va, vt, zeta_tab[6], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v9, vb, vt, zeta_tab[6], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[7] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vc, ve, vt, zeta_tab[7], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vd, vf, vt, zeta_tab[7], zeta_tab_q, vl);

  /* len = 16: 8 blocks, zeta_tab[8..15] */
  zeta_tab_q = zeta_tab[8] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v1, vt, zeta_tab[8], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[9] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v2, v3, vt, zeta_tab[9], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[10] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v4, v5, vt, zeta_tab[10], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[11] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v6, v7, vt, zeta_tab[11], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[12] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v8, v9, vt, zeta_tab[12], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[13] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(va, vb, vt, zeta_tab[13], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[14] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vc, vd, vt, zeta_tab[14], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[15] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(ve, vf, vt, zeta_tab[15], zeta_tab_q, vl);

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
  /* Narrow layers: as in ntt_rvv, but with a precomputed zeta*QINV vector. */
  for (unsigned len = 8; len >= 2; len >>= 1)
  {
    const unsigned nblocks = 128 / len;
    const int16_t *z = &zeta_tab[nblocks];
    const ptrdiff_t stride = (ptrdiff_t)(2 * len * sizeof(int16_t));
    for (size_t b = 0; b < nblocks; b += vl)
    {
      vl = __riscv_vsetvl_e16m1(nblocks - b);
      vint16m1_t zv = __riscv_vle16_v_i16m1(&z[b], vl);
      vint16m1_t zvq = __riscv_vmul_vx_i16m1(zv, QINV, vl); /* once, reused len times */
      for (unsigned j = 0; j < len; j++)
      {
        int16_t *top = &r[2 * len * b + j];
        int16_t *bot = top + len;
        vint16m1_t u = __riscv_vlse16_v_i16m1(top, stride, vl);
        vint16m1_t v = __riscv_vlse16_v_i16m1(bot, stride, vl);
        vint16m1_t t = fqmul_vv_precomp_zq(v, zv, zvq, vl);
        __riscv_vsse16_v_i16m1(bot, stride, __riscv_vsub_vv_i16m1(u, t, vl), vl);
        __riscv_vsse16_v_i16m1(top, stride, __riscv_vadd_vv_i16m1(u, t, vl), vl);
      }
    }
  }
  timer = benchmark_get_cycle() - timer;
  // printf("Narrow part took %d: cycles\n",timer);
}




void ntt_rvv_regs_narrow_too_precomp_zq(int16_t r[256], const int16_t zeta_tab[128])
{

  unsigned int timer = benchmark_get_cycle();
  size_t vl = 16;
  
  vint16m1_t vt;
  vint16m1_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf;
  
  int16_t zeta_tab_q;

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
  zeta_tab_q = zeta_tab[1] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v8, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v1, v9, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v2, va, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v3, vb, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v4, vc, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v5, vd, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v6, ve, vt, zeta_tab[1], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v7, vf, vt, zeta_tab[1], zeta_tab_q, vl);

  /* len = 64: 2 blocks, zeta_tab[2..3] */
  zeta_tab_q = zeta_tab[2] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v4, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v1, v5, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v2, v6, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v3, v7, vt, zeta_tab[2], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[3] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v8, vc, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v9, vd, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(va, ve, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vb, vf, vt, zeta_tab[3], zeta_tab_q, vl);

  /* len = 32: 4 blocks, zeta_tab[4..7] */
  zeta_tab_q = zeta_tab[4] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v2, vt, zeta_tab[4], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v1, v3, vt, zeta_tab[4], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[5] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v4, v6, vt, zeta_tab[5], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v5, v7, vt, zeta_tab[5], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[6] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v8, va, vt, zeta_tab[6], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v9, vb, vt, zeta_tab[6], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[7] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vc, ve, vt, zeta_tab[7], zeta_tab_q, vl);
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vd, vf, vt, zeta_tab[7], zeta_tab_q, vl);

  /* len = 16: 8 blocks, zeta_tab[8..15] */
  zeta_tab_q = zeta_tab[8] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v0, v1, vt, zeta_tab[8], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[9] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v2, v3, vt, zeta_tab[9], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[10] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v4, v5, vt, zeta_tab[10], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[11] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v6, v7, vt, zeta_tab[11], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[12] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(v8, v9, vt, zeta_tab[12], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[13] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(va, vb, vt, zeta_tab[13], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[14] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(vc, vd, vt, zeta_tab[14], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[15] * QINV;
  MLK_RVV_CT_BFLY_FX_PRECOMP_ZQ(ve, vf, vt, zeta_tab[15], zeta_tab_q, vl);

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
  /* Narrow layers: as in ntt_rvv, but with a precomputed zeta*QINV vector. */


  vint16m2_t c0, c1, c2, c3, c4, c5, c6, c7;

  size_t vp = __riscv_vsetvl_e32m2(16);   // how many pairs (16 pairs of e32, inside two e16)
  vl = 2 * vp;                     // how many coefficients
  int32_t *p = (int32_t *)r;              // p[0] is coeffs 0,1   p[1] is coeffs 2,3 ...

  c0 = LOAD_PAIRS(p,vp);
  c1 = LOAD_PAIRS(p+1,vp);
  c2 = LOAD_PAIRS(p+2,vp);
  c3 = LOAD_PAIRS(p+3,vp);
  c4 = LOAD_PAIRS(p+4,vp);
  c5 = LOAD_PAIRS(p+5,vp);
  c6 = LOAD_PAIRS(p+6,vp);
  c7 = LOAD_PAIRS(p+7,vp);

  vint16m2_t t, z, zq;

  /* len = 8: row 0, shared by all four butterflies */
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 0], vl);
  zq = __riscv_vmul_vx_i16m2(z, QINV, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c0, c4, t, z, zq, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c1, c5, t, z, zq, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c2, c6, t, z, zq, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c3, c7, t, z, zq, vl);

  /* len = 4: rows 1 and 2 */
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 1], vl);
  zq = __riscv_vmul_vx_i16m2(z, QINV, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c0, c2, t, z, zq, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c1, c3, t, z, zq, vl);
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 2], vl);
  zq = __riscv_vmul_vx_i16m2(z, QINV, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c4, c6, t, z, zq, vl);
  MLK_RVV_CT_BFLY_VV_PRECOMP_ZQ_M2(c5, c7, t, z, zq, vl);

  /* len = 2: rows 3 to 6, one butterfly each, so no zq (MLK_RVV_CT_BFLY_VV_M2) */
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 3], vl);
  MLK_RVV_CT_BFLY_VV_M2(c0, c1, t, z, vl);
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 4], vl);
  MLK_RVV_CT_BFLY_VV_M2(c2, c3, t, z, vl);
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 5], vl);
  MLK_RVV_CT_BFLY_VV_M2(c4, c5, t, z, vl);
  z = __riscv_vle16_v_i16m2(&zeta_pairs[32 * 6], vl);
  MLK_RVV_CT_BFLY_VV_M2(c6, c7, t, z, vl);


  STORE_PAIRS(p,c0,vp);
  STORE_PAIRS(p+1,c1,vp);
  STORE_PAIRS(p+2,c2,vp);
  STORE_PAIRS(p+3,c3,vp);
  STORE_PAIRS(p+4,c4,vp);
  STORE_PAIRS(p+5,c5,vp);
  STORE_PAIRS(p+6,c6,vp);
  STORE_PAIRS(p+7,c7,vp);

  timer = benchmark_get_cycle() - timer;
  // printf("Narrow part took %d: cycles\n",timer);
}

/* Inverse butterflies: a = a + b, b = (b - a) * zeta. The sum is not reduced. */
#define MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(a, b, t, z, zq, vl)        \
{                                                                \
    t = __riscv_vsub_vv_i16m1(b, a, vl);                         \
    a = __riscv_vadd_vv_i16m1(a, b, vl);                         \
    b = fqmul_vx_precomp_zq(t, z, zq, vl);                       \
}

#define MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(a, b, t, z, zq, vl)     \
{                                                                \
    t = __riscv_vsub_vv_i16m2(b, a, vl);                         \
    a = __riscv_vadd_vv_i16m2(a, b, vl);                         \
    b = fqmul_vv_precomp_zq_m2(t, z, zq, vl);                    \
}

#define MLK_RVV_GS_BFLY_VV_M2(a, b, t, z, vl)                    \
{                                                                \
    t = __riscv_vsub_vv_i16m2(b, a, vl);                         \
    a = __riscv_vadd_vv_i16m2(a, b, vl);                         \
    b = fqmul_vv_m2(t, z, vl);                                   \
}

/* Row of zeta_pairs read from its end: the inverse uses the zetas in reverse.
 * The empty asm emits nothing, it only stops the compiler from moving all the
 * zeta loads to the top. That would run out of registers and spill with vs2r.v,
 * which Spatz does not implement. */
#define LOAD_ZETAS_REV(row, vl)                                  \
  ({ asm volatile("" ::: "memory");                              \
     __riscv_vlse16_v_i16m2(&zeta_pairs[32 * (row) + 31], -2, vl); })

/* Also emits nothing: makes the compiler finish c0..c7 before the next layer. */
#define END_LAYER()                                              \
  asm volatile("" : "+vr"(c0), "+vr"(c1), "+vr"(c2), "+vr"(c3),  \
                    "+vr"(c4), "+vr"(c5), "+vr"(c6), "+vr"(c7))

/* Same structure as ntt_rvv_regs_narrow_too_precomp_zq, with the layers reversed.
 * Inputs must be below q in absolute value: sums then grow to at most 8q, which
 * fits in int16, so Barrett is only needed after len = 8 and len = 64. */
void intt_rvv_regs_narrow_too_precomp_zq(int16_t r[256], const int16_t zeta_tab[128])
{
  /* ---- Narrow layers: len = 2, 4, 8 ---- */
  size_t vp = __riscv_vsetvl_e32m2(16); /* pairs */
  size_t vl = 2 * vp;                   /* coefficients */
  int32_t *p = (int32_t *)r;

  vint16m2_t t, z, zq;
  vint16m2_t c0 = LOAD_PAIRS(p + 0, vp);
  vint16m2_t c1 = LOAD_PAIRS(p + 1, vp);
  vint16m2_t c2 = LOAD_PAIRS(p + 2, vp);
  vint16m2_t c3 = LOAD_PAIRS(p + 3, vp);
  vint16m2_t c4 = LOAD_PAIRS(p + 4, vp);
  vint16m2_t c5 = LOAD_PAIRS(p + 5, vp);
  vint16m2_t c6 = LOAD_PAIRS(p + 6, vp);
  vint16m2_t c7 = LOAD_PAIRS(p + 7, vp);

  /* len = 2: rows 6 to 3, one butterfly each, so no zq */
  z = LOAD_ZETAS_REV(6, vl);
  MLK_RVV_GS_BFLY_VV_M2(c0, c1, t, z, vl);
  z = LOAD_ZETAS_REV(5, vl);
  MLK_RVV_GS_BFLY_VV_M2(c2, c3, t, z, vl);
  z = LOAD_ZETAS_REV(4, vl);
  MLK_RVV_GS_BFLY_VV_M2(c4, c5, t, z, vl);
  z = LOAD_ZETAS_REV(3, vl);
  MLK_RVV_GS_BFLY_VV_M2(c6, c7, t, z, vl);
  END_LAYER();

  /* len = 4: rows 2 and 1 */
  z = LOAD_ZETAS_REV(2, vl);
  zq = __riscv_vmul_vx_i16m2(z, QINV, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c0, c2, t, z, zq, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c1, c3, t, z, zq, vl);
  z = LOAD_ZETAS_REV(1, vl);
  zq = __riscv_vmul_vx_i16m2(z, QINV, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c4, c6, t, z, zq, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c5, c7, t, z, zq, vl);
  END_LAYER();

  /* len = 8: row 0 */
  z = LOAD_ZETAS_REV(0, vl);
  zq = __riscv_vmul_vx_i16m2(z, QINV, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c0, c4, t, z, zq, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c1, c5, t, z, zq, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c2, c6, t, z, zq, vl);
  MLK_RVV_GS_BFLY_VV_PRECOMP_ZQ_M2(c3, c7, t, z, zq, vl);
  END_LAYER();

  c0 = fq_barrett_m2(c0, vl);
  c1 = fq_barrett_m2(c1, vl);
  c2 = fq_barrett_m2(c2, vl);
  c3 = fq_barrett_m2(c3, vl);

  STORE_PAIRS(p + 0, c0, vp);
  STORE_PAIRS(p + 1, c1, vp);
  STORE_PAIRS(p + 2, c2, vp);
  STORE_PAIRS(p + 3, c3, vp);
  STORE_PAIRS(p + 4, c4, vp);
  STORE_PAIRS(p + 5, c5, vp);
  STORE_PAIRS(p + 6, c6, vp);
  STORE_PAIRS(p + 7, c7, vp);

  /* ---- Wide layers: len = 16, 32, 64, 128 ---- */
  vl = 16;
  vint16m1_t vt;
  int16_t zeta_tab_q;
  vint16m1_t v0 = __riscv_vle16_v_i16m1(&r[0x00], vl);
  vint16m1_t v1 = __riscv_vle16_v_i16m1(&r[0x10], vl);
  vint16m1_t v2 = __riscv_vle16_v_i16m1(&r[0x20], vl);
  vint16m1_t v3 = __riscv_vle16_v_i16m1(&r[0x30], vl);
  vint16m1_t v4 = __riscv_vle16_v_i16m1(&r[0x40], vl);
  vint16m1_t v5 = __riscv_vle16_v_i16m1(&r[0x50], vl);
  vint16m1_t v6 = __riscv_vle16_v_i16m1(&r[0x60], vl);
  vint16m1_t v7 = __riscv_vle16_v_i16m1(&r[0x70], vl);
  vint16m1_t v8 = __riscv_vle16_v_i16m1(&r[0x80], vl);
  vint16m1_t v9 = __riscv_vle16_v_i16m1(&r[0x90], vl);
  vint16m1_t va = __riscv_vle16_v_i16m1(&r[0xa0], vl);
  vint16m1_t vb = __riscv_vle16_v_i16m1(&r[0xb0], vl);
  vint16m1_t vc = __riscv_vle16_v_i16m1(&r[0xc0], vl);
  vint16m1_t vd = __riscv_vle16_v_i16m1(&r[0xd0], vl);
  vint16m1_t ve = __riscv_vle16_v_i16m1(&r[0xe0], vl);
  vint16m1_t vf = __riscv_vle16_v_i16m1(&r[0xf0], vl);

  /* len = 16: zeta_tab[15..8] */
  zeta_tab_q = zeta_tab[15] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v0, v1, vt, zeta_tab[15], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[14] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v2, v3, vt, zeta_tab[14], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[13] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v4, v5, vt, zeta_tab[13], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[12] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v6, v7, vt, zeta_tab[12], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[11] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v8, v9, vt, zeta_tab[11], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[10] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(va, vb, vt, zeta_tab[10], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[9] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(vc, vd, vt, zeta_tab[9], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[8] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(ve, vf, vt, zeta_tab[8], zeta_tab_q, vl);

  /* len = 32: zeta_tab[7..4] */
  zeta_tab_q = zeta_tab[7] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v0, v2, vt, zeta_tab[7], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v1, v3, vt, zeta_tab[7], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[6] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v4, v6, vt, zeta_tab[6], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v5, v7, vt, zeta_tab[6], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[5] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v8, va, vt, zeta_tab[5], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v9, vb, vt, zeta_tab[5], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[4] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(vc, ve, vt, zeta_tab[4], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(vd, vf, vt, zeta_tab[4], zeta_tab_q, vl);

  /* len = 64: zeta_tab[3..2] */
  zeta_tab_q = zeta_tab[3] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v0, v4, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v1, v5, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v2, v6, vt, zeta_tab[3], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v3, v7, vt, zeta_tab[3], zeta_tab_q, vl);
  zeta_tab_q = zeta_tab[2] * QINV;
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v8, vc, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v9, vd, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(va, ve, vt, zeta_tab[2], zeta_tab_q, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(vb, vf, vt, zeta_tab[2], zeta_tab_q, vl);

  /* Only v0 and v8 reached 8q, the others are at most 4q and can be added once more */
  v0 = fq_barrett(v0, vl);
  v8 = fq_barrett(v8, vl);

  // len = 128: zeta_tab[1]. The final scaling by f is folded into this layer:
  const int16_t f = 1441; /* mont^2/128 */
  const int16_t fq = (int16_t)(f * QINV);
  const int16_t zf = montgomery_reduce((int32_t)zeta_tab[1] * f);
  const int16_t zfq = (int16_t)(zf * QINV);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v0, v8, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v1, v9, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v2, va, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v3, vb, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v4, vc, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v5, vd, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v6, ve, vt, zf, zfq, vl);
  MLK_RVV_GS_BFLY_FX_PRECOMP_ZQ(v7, vf, vt, zf, zfq, vl);

  v0 = fqmul_vx_precomp_zq(v0, f, fq, vl);
  v1 = fqmul_vx_precomp_zq(v1, f, fq, vl);
  v2 = fqmul_vx_precomp_zq(v2, f, fq, vl);
  v3 = fqmul_vx_precomp_zq(v3, f, fq, vl);
  v4 = fqmul_vx_precomp_zq(v4, f, fq, vl);
  v5 = fqmul_vx_precomp_zq(v5, f, fq, vl);
  v6 = fqmul_vx_precomp_zq(v6, f, fq, vl);
  v7 = fqmul_vx_precomp_zq(v7, f, fq, vl);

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
}


