OUTPUT_ARCH("riscv")
ENTRY(_start)
MEMORY { DRAM (rwx) : ORIGIN = 0x80000000, LENGTH = 64M }
SECTIONS {
  .text.init : { *(.text.init) } > DRAM
  .tohost ALIGN(0x1000) : { *(.tohost) } > DRAM
  .text   : { *(.text .text.*) } > DRAM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > DRAM
  .data   : { *(.data .data.*) } > DRAM
  .sdata  : { __global_pointer$ = . + 0x800; *(.sdata .sdata.*) } > DRAM
  .bss    : { __bss_start = .; *(.sbss .sbss.* .bss .bss.* COMMON); . = ALIGN(4); __bss_end = .; } > DRAM
  _end = .;
  _heap_end = ORIGIN(DRAM) + LENGTH(DRAM) - 0x10000;
  _stack_top = ORIGIN(DRAM) + LENGTH(DRAM);
}
