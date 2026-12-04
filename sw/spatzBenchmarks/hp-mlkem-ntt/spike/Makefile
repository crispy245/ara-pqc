# Standalone spike build of the ML-KEM RVV kernels (correctness only).
#   make run              # VLEN=256
#   make run VLEN=512
#   make sweep            # VLEN = 128 256 512 1024
# Cycle counts on spike are instruction counts, not Spatz timing.

ROOT  := $(abspath ../../../..)
LLVM  ?= $(ROOT)/install/llvm
SPIKE ?= $(ROOT)/install/riscv-isa-sim/bin/spike
VLEN  ?= 256

CC     := $(LLVM)/bin/clang
CFLAGS := --target=riscv32-unknown-elf -march=rv32imafdv -mabi=ilp32d \
          -mcmodel=medany -O2 -static -mno-relax -mno-implicit-float \
          -fno-vectorize -fno-slp-vectorize -Wall
LDFLAGS := -nostartfiles -fuse-ld=lld -T link.ld

SRCS := crt.S syscalls.c main.c
DEPS := $(wildcard ../kernel/*.c ../kernel/*.h) ../test_utils.h

main.elf: $(SRCS) link.ld $(DEPS)
	$(CC) $(CFLAGS) $(LDFLAGS) $(SRCS) -o $@

run: main.elf
	$(SPIKE) --isa=rv32imafdv --varch=vlen:$(VLEN),slen:$(VLEN),elen:32 main.elf

sweep: main.elf
	@for v in 128 256 512 1024; do $(MAKE) --no-print-directory run VLEN=$$v; done

clean:
	rm -f main.elf

.PHONY: run sweep clean
