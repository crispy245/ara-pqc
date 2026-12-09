// Keccak-f[1600] with RVV, for Spatz. Needs VLEN >= 256.
// Adapted from ../rvv-keccak/src/keccak-vector.c (github.com/nibrunieAtSi5/rvv-keccak):
// no Zvbb (rotate = 2 shifts + or), and the tables live in L1.
#include <riscv_vector.h>
#include <snrt.h>
#include <stdint.h>

static const uint64_t RC[24] = {
  0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
  0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
  0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
  0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
  0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
  0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
};

// rho + pi: lane i of the new state is rol(state[PI[i]], RHO[i])
static const uint8_t PI[25] = {
  0, 6, 12, 18, 24,   3, 9, 10, 16, 22,   1, 7, 13, 19, 20,
  4, 5, 11, 17, 23,   2, 8, 14, 15, 21,
};
static const uint8_t RHO[25] = {
  0, 44, 43, 21, 14,   28, 20, 3, 45, 61,   1, 6, 25, 8, 18,
  27, 36, 10, 15, 56,   62, 55, 39, 41, 2,
};

// Tables in L1, filled on the first call. Rows have 7 lanes {0,1,2,3,4,0,1},
// so chi gets row[x+1] and row[x+2] with one slide each.
static struct {
  uint64_t rc[24], rotl[5][7], rotr[5][7], tmp[25], c[5];
  uint16_t pi[5][7];
} *tab;

static void init_tables(void)
{
  tab = snrt_l1alloc(sizeof(*tab));
  for (int i = 0; i < 24; i++)
    tab->rc[i] = RC[i];
  for (int y = 0; y < 5; y++)
    for (int x = 0; x < 7; x++) {
      int i = 5 * y + x % 5;
      tab->rotl[y][x] = RHO[i];
      tab->rotr[y][x] = (64 - RHO[i]) & 63;
      tab->pi[y][x]   = 8 * PI[i];       // byte offset
    }
}

void KeccakF1600_StatePermute_rvv(uint64_t s[25])
{
  if (!tab)
    init_tables();

  uint64_t *in = s, *out = tab->tmp;     // swapped every round, 24 rounds end in s

  for (int round = 0; round < 24; round++) {
    // theta
    vuint64m2_t r0 = __riscv_vle64_v_u64m2(in +  0, 5);
    vuint64m2_t r1 = __riscv_vle64_v_u64m2(in +  5, 5);
    vuint64m2_t r2 = __riscv_vle64_v_u64m2(in + 10, 5);
    vuint64m2_t r3 = __riscv_vle64_v_u64m2(in + 15, 5);
    vuint64m2_t r4 = __riscv_vle64_v_u64m2(in + 20, 5);

    vuint64m2_t c = __riscv_vxor_vv_u64m2(r0, r1, 5);
    c = __riscv_vxor_vv_u64m2(c, r2, 5);
    c = __riscv_vxor_vv_u64m2(c, r3, 5);
    c = __riscv_vxor_vv_u64m2(c, r4, 5);

    // c4 goes through memory: on Spatz a vslidedown by 4 can read it before it is written
    __riscv_vse64_v_u64m2(tab->c, c, 5);
    vuint64m2_t prev = __riscv_vle64_v_u64m2(tab->c + 4, 1);   // {c4}
    prev = __riscv_vslideup_vx_u64m2(prev, c, 1, 5);           // {c4,c0,c1,c2,c3}
    vuint64m2_t next = __riscv_vslidedown_vx_u64m2(c, 1, 4);   // {c1,c2,c3,c4}
    next = __riscv_vslideup_vx_u64m2(next, c, 4, 5);           // {c1,c2,c3,c4,c0}
    vuint64m2_t d = __riscv_vor_vv_u64m2(__riscv_vsll_vx_u64m2(next, 1, 5),
                                         __riscv_vsrl_vx_u64m2(next, 63, 5), 5);
    d = __riscv_vxor_vv_u64m2(d, prev, 5);

    __riscv_vse64_v_u64m2(in +  0, __riscv_vxor_vv_u64m2(r0, d, 5), 5);
    __riscv_vse64_v_u64m2(in +  5, __riscv_vxor_vv_u64m2(r1, d, 5), 5);
    __riscv_vse64_v_u64m2(in + 10, __riscv_vxor_vv_u64m2(r2, d, 5), 5);
    __riscv_vse64_v_u64m2(in + 15, __riscv_vxor_vv_u64m2(r3, d, 5), 5);
    __riscv_vse64_v_u64m2(in + 20, __riscv_vxor_vv_u64m2(r4, d, 5), 5);

    for (int y = 0; y < 5; y++) {
      // rho + pi
      vuint64m2_t a = __riscv_vluxei16_v_u64m2(in, __riscv_vle16_v_u16mf2(tab->pi[y], 7), 7);
      vuint64m2_t l = __riscv_vsll_vv_u64m2(a, __riscv_vle64_v_u64m2(tab->rotl[y], 7), 7);
      vuint64m2_t r = __riscv_vsrl_vv_u64m2(a, __riscv_vle64_v_u64m2(tab->rotr[y], 7), 7);
      vuint64m2_t b = __riscv_vor_vv_u64m2(l, r, 7);

      // chi: b ^ (~b[x+1] & b[x+2])
      vuint64m2_t b1 = __riscv_vslidedown_vx_u64m2(b, 1, 5);
      vuint64m2_t b2 = __riscv_vslidedown_vx_u64m2(b, 2, 5);
      b1 = __riscv_vand_vv_u64m2(__riscv_vnot_v_u64m2(b1, 5), b2, 5);
      b = __riscv_vxor_vv_u64m2(b, b1, 5);
      if (y == 0)                        // iota
        b = __riscv_vxor_vv_u64m2_tu(b, b, __riscv_vle64_v_u64m2(tab->rc + round, 1), 1);
      __riscv_vse64_v_u64m2(out + 5 * y, b, 5);
    }

    uint64_t *t = in; in = out; out = t;
  }
}
