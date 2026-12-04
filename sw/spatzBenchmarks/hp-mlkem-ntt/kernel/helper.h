#pragma once

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// print_vec(v, vl)     prints all vl elements
// print_vec(v, vl, n)  prints the first n (at most vl)
//
// On Spatz, reload any vector you still need after printing: the compiler
// would save it around printf with vs1r.v, which Spatz does not implement.

// "overloadable" is a clang extension: same name, different arguments.
__attribute__((overloadable))
static inline void print_vec(vint16m1_t v, size_t vl, size_t n)
{
  int16_t buf[vl];
  __riscv_vse16_v_i16m1(buf, v, vl);

  for (size_t i = 0; i < n && i < vl; i++)
    printf("%d ", buf[i]);
  printf("\n");
}

__attribute__((overloadable))
static inline void print_vec(vint16m1_t v, size_t vl)
{
  print_vec(v, vl, vl);
}
