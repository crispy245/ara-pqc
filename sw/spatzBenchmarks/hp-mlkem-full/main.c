#include <benchmark.h>
#include <snrt.h>
#include <stdio.h>
#include "kernel/ref/kem.h"
#include "kernel/ref/poly.h"
#include "kernel/ref/ntt.h"   // USE_RVV
#include "test_utils.h"


// The runtime's definition is weak, so this one replaces it.
const uint32_t snrt_stack_size = 14;   // 16 KiB

//not safe JUST TESTING
void randombytes(uint8_t *out, size_t outlen) {
  for (size_t i = 0; i < outlen; i++) out[i] = (uint8_t)i;
}


#define BENCH(name, call) do { size_t t0 = benchmark_get_cycle(); call; \
  printf(name ": %u cycles\n", (unsigned)(benchmark_get_cycle() - t0)); } while (0)

//pointer to memory in L1 instead of dram
static uint8_t *pk, *sk, *ct, *key;
static poly *p;

int main() {
  if (snrt_cluster_core_idx() == 0) {
    pk  = snrt_l1alloc(CRYPTO_PUBLICKEYBYTES);
    sk  = snrt_l1alloc(CRYPTO_SECRETKEYBYTES);
    ct  = snrt_l1alloc(CRYPTO_CIPHERTEXTBYTES);
    key = snrt_l1alloc(CRYPTO_BYTES);
    p   = snrt_l1alloc(sizeof(poly));
    ntt_rvv_init();   // L1 tables for the RVV kernels (tests use them too)
    // printf("NTT: %s\n", USE_RVV ? "rvv" : "scalar");
    // BENCH("ntt",     poly_ntt(p));
    // BENCH("invntt",  poly_invntt_tomont(p));
    BENCH("keypair", crypto_kem_keypair(pk, sk));
    BENCH("encaps",  crypto_kem_enc(ct, key, pk));
    BENCH("decaps",  crypto_kem_dec(key, ct, sk));
    // test_poly1("poly_reduce", poly_reduce_scalar, poly_reduce_rvv, INT16_MAX);
    // test_poly1("poly_tomont", poly_tomont_scalar, poly_tomont_rvv, INT16_MAX);
    // test_poly3("poly_add",    poly_add_scalar,    poly_add_rvv,    INT16_MAX);
    // test_poly3("poly_sub",    poly_sub_scalar,    poly_sub_rvv,    INT16_MAX);
    // test_poly3("poly_basemul_montgomery", poly_basemul_montgomery_scalar,
    //            poly_basemul_montgomery_rvv, KYBER_Q);

    printf("pass...\n");
  }
  snrt_cluster_hw_barrier();
  return 0;
}
