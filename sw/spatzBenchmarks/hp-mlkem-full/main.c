#include <benchmark.h>
#include <snrt.h>
#include <stdio.h>
#include "kernel/ref/kem.h"
#include "kernel/ref/poly.h"


// The runtime's definition is weak, so this one replaces it.
const uint32_t snrt_stack_size = 14;   // 16 KiB

//not safe JUST TESTING
void randombytes(uint8_t *out, size_t outlen) {
  for (size_t i = 0; i < outlen; i++) out[i] = (uint8_t)i;
}

// globals they don't use up the stack
static poly p;

#define BENCH(name, call) do { size_t t0 = benchmark_get_cycle(); call; \
  printf(name ": %u cycles\n", (unsigned)(benchmark_get_cycle() - t0)); } while (0)

//pointer to memory in L1 instead of dram
static uint8_t *pk, *sk, *ct, *key;

int main() {
  if (snrt_cluster_core_idx() == 0) {
    pk  = snrt_l1alloc(CRYPTO_PUBLICKEYBYTES);
    sk  = snrt_l1alloc(CRYPTO_SECRETKEYBYTES);
    ct  = snrt_l1alloc(CRYPTO_CIPHERTEXTBYTES);
    key = snrt_l1alloc(CRYPTO_BYTES);
    BENCH("ntt",     poly_ntt(&p));
    BENCH("invntt",  poly_invntt_tomont(&p));
    BENCH("keypair", crypto_kem_keypair(pk, sk));
    BENCH("encaps",  crypto_kem_enc(ct, key, pk));
    BENCH("decaps",  crypto_kem_dec(key, ct, sk));
  }
  snrt_cluster_hw_barrier();
  return 0;
}
