#ifndef NTT_H
#define NTT_H

#include <stdint.h>
#include "params.h"

#define zetas KYBER_NAMESPACE(zetas)
extern const int16_t zetas[128];

#define ntt KYBER_NAMESPACE(ntt)
void ntt(int16_t poly[256]);

#define invntt KYBER_NAMESPACE(invntt)
void invntt(int16_t poly[256]);

#define basemul KYBER_NAMESPACE(basemul)
void basemul(int16_t r[2], const int16_t a[2], const int16_t b[2], int16_t zeta);

extern int16_t *zeta_tab;   // in L1
void ntt_rvv_init(void);    // call once before any RVV kernel (NTT and poly)
void ntt_rvv_regs_narrow_too_precomp_zq(int16_t r[256], const int16_t zeta_tab[128]);
void intt_rvv_regs_narrow_too_precomp_zq(int16_t r[256], const int16_t zeta_tab[128]);

#endif
