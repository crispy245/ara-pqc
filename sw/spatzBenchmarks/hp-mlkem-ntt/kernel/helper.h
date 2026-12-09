#pragma once

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// print_vec(v, vl)     prints all vl elements
// print_vec(v, vl, n)  prints the first n (at most vl)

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

// 32-bit elements are pairs of coefficients here: prints "0,1 16,17 ...".
// vl and n count pairs.
__attribute__((overloadable))
static inline void print_vec(vint32m2_t v, size_t vl, size_t n)
{
  int32_t buf[vl];
  __riscv_vse32_v_i32m2(buf, v, vl);

  for (size_t i = 0; i < n && i < vl; i++)
    printf("%d,%d ", (int16_t)buf[i], (int16_t)(buf[i] >> 16));
  printf("\n");
}

__attribute__((overloadable))
static inline void print_vec(vint32m2_t v, size_t vl)
{
  print_vec(v, vl, vl);
}

// Same two functions for m2 vectors (two registers grouped).
__attribute__((overloadable))
static inline void print_vec(vint16m2_t v, size_t vl, size_t n)
{
  int16_t buf[vl];
  __riscv_vse16_v_i16m2(buf, v, vl);

  for (size_t i = 0; i < n && i < vl; i++)
    printf("%d ", buf[i]);
  printf("\n");
}

__attribute__((overloadable))
static inline void print_vec(vint16m2_t v, size_t vl)
{
  print_vec(v, vl, vl);
}
