#include "vector_macros.h"

void TEST_CASE1(void) {
  VSET(4, e8, m1);                       // vl=4, 8-bit elements, LMUL=1
  VLOAD_8(v1, 1, 2, 3, 4);               // load v1
  VLOAD_8(v2, 10, 20, 30, 40);           // load v2
  __asm__ volatile("vadd.vv v3, v1, v2");// the instruction under test
  VCMP_U8(1, v3, 11, 22, 33, 44);        // check v3 == expected (test case #1)
}

int main(void) {
  INIT_CHECK();
  enable_vec();
  enable_fp();
  TEST_CASE1();
  EXIT_CHECK();                          // prints PASSED / ERROR
}
