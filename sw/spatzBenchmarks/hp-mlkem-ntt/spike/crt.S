# Minimal bare-metal startup for spike (no pk needed).
  .section .text.init
  .globl _start
_start:
  # Enable the FPU (FS) and the vector unit (VS): spike traps V/F ops otherwise.
  li    t0, (0x6000 | 0x600)
  csrs  mstatus, t0
  csrwi fcsr, 0

  la    sp, _stack_top
  .option push
  .option norelax
  la    gp, __global_pointer$
  .option pop

  # Zero .bss
  la    t0, __bss_start
  la    t1, __bss_end
1: bgeu t0, t1, 2f
  sw    zero, 0(t0)
  addi  t0, t0, 4
  j     1b
2:
  call  main
  call  exit          # newlib exit -> _exit (syscalls.c)
3: j 3b
