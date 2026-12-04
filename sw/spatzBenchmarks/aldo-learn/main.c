
#include "kernel/reduce.h"
#include <benchmark.h>
#include <debug.h>
#include <snrt.h>
#include <stdio.h>
#include <string.h>



#define OUT_SIZE 16
#define N (10 * OUT_SIZE)

static int *a_large_memory, *b_large_memory, *c_macc;

void setup() {
    a_large_memory = (int *)snrt_l1alloc(sizeof(int) * N);
    b_large_memory = (int *)snrt_l1alloc(sizeof(int) * N);
    c_macc         = (int *)snrt_l1alloc(sizeof(int) * OUT_SIZE);
    for (size_t i = 0; i < N; i++) {
        a_large_memory[i] = 1;
        b_large_memory[i] = 1;
    }
}

void macc_kernel() {
    int avl = N;
    int vl;
    int *ptr_a = a_large_memory;
    int *ptr_b = b_large_memory;

    // Set vl = 16 and clear the accumulator
    asm volatile ("vsetvli %0, %1, e32, m1, ta, ma" : "=r"(vl) : "r"(avl));
    asm volatile ("vmv.v.i v2, 0");

    do {
        asm volatile ("vsetvli %0, %1, e32, m1, ta, ma" : "=r"(vl) : "r"(avl));
        asm volatile ("vle32.v v0, (%0)" :: "r"(ptr_a));
        asm volatile ("vle32.v v1, (%0)" :: "r"(ptr_b));
        // { int tmp; asm volatile("vmv.x.s %0, v1" : "=r"(tmp)); }  // wait for loads to finish

        asm volatile ("vmacc.vv v2, v0, v1");   // v2 += v0 * v1
        ptr_a += vl;
        ptr_b += vl;
        avl -= vl;
    } while (avl > 0);

    asm volatile ("vse32.v v2, (%0)" :: "r"(c_macc) : "memory");

    
}

int main() {
    const unsigned int cid = snrt_cluster_core_idx();
    unsigned int timer = 0;

    if (cid == 0) {
        setup();
        start_kernel();
        timer = benchmark_get_cycle();
        macc_kernel();
    }

    snrt_cluster_hw_barrier();   // both cores reach this exactly once

    if (cid == 0) {
        timer = benchmark_get_cycle() - timer;
        stop_kernel();
        printf("The execution took %u cycles.\n", timer);
        for (int i = 0; i < OUT_SIZE; i++)
            printf("[%d] ", c_macc[i]);
        printf("\n");
    }
    return 0;
}



