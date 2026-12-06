// Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// mmcore_bench.cc -- runs the standard llvm-aie kernel of mm_i8.h on ONE AIE core and measures it.
//
// The core gets A and B once (resident), then calls each entry point of mm_i8.h MMC_REPS times and
// klogs the core cycles of every call (CYC0 = mm_i8_2x2, CYC1 = mm_i8_2x4, CYC2 = mm_i8_2x4_unrolled)
// and a checksum of the C it wrote (SUM0..2). The host checks the last C element by element and
// every checksum, then prints the efficiency of each form: MACs / (cycles * 512).
//
// Build it once per compiler and compare (see README.md):
//   LLVM_AIE_PATH=<llvm-aie> source script/aiehlc.sh --aie-version 5 --use-llvm-aie \
//       --runtime-source-file $PWD/example/llvmaie/mmcore/mmcore_bench.cc
#pragma aie_debug_level(AIE_KERNEL_CONFIG_TRACE) // klog on (CYCn / SUMn), nothing else

// The shape, in this file: the kernel analysis reads the port shapes from the source text.
#define MM_M 32
#define MM_K 192
#define MM_N 64

#include "mmcore_host.h"

// The kernel, unchanged, carried into the generated kernel.cc (aiehlc keeps only the #defines and the
// __global__ body otherwise); the x86 kernel trace and the host never see it.
// AIEHLC_KERNEL_PROLOGUE_BEGIN
#if defined(__AIENGINE__)
#include "mm_i8.h"
#endif
// AIEHLC_KERNEL_PROLOGUE_END

#ifndef MMC_REPS
#define MMC_REPS 4
#endif

__global__ void mmcore(aie::port<input_window_int8 *, aie::IFM, aie::shape<MM_M, MM_K>> a,
                       aie::port<input_window_int8 *, aie::WEIGHTS, aie::shape<MM_K, MM_N>> b,
                       aie::port<output_window_int8 *, aie::OFM, aie::shape<MM_M, MM_N * 4>> c) {
    const int8_t *x = aie::load_buffer(a, {0, 0}, {MM_M, MM_K}, {.resident = true});
    const int8_t *w = aie::load_buffer(b, {0, 0}, {MM_K, MM_N}, {.resident = true});
    int8_t *y = aie::store_buffer(c, {0, 0}, {MM_M, MM_N * 4});
    int32_t *yc = (int32_t *)y;
#if defined(__AIENGINE__)
    for (int v = 0; v < 3; v++)
        for (int r = 0; r < MMC_REPS; r++) {
            const unsigned long long t0 = aie::tile::current().cycles();
            if (v == 0)
                mm_i8_2x2(x, w, yc);
            else if (v == 1)
                mm_i8_2x4(x, w, yc);
            else
                mm_i8_2x4_unrolled(x, w, yc);
            const unsigned long long t1 = aie::tile::current().cycles();
            klog(v == 0 ? "CYC0" : v == 1 ? "CYC1" : "CYC2", (int)(t1 - t0));
            if (r == MMC_REPS - 1) {
                int s = 0;
                for (int i = 0; i < MM_M * MM_N; i++)
                    s += yc[i] * (i % 7 + 1);
                klog(v == 0 ? "SUM0" : v == 1 ? "SUM1" : "SUM2", s);
            }
        }
#else
    // The x86 kernel trace (it records which blocks the kernel loads and stores): the same product
    // in scalar C, into the same tiled C.
    for (int m = 0; m < MM_M; m++)
        for (int n = 0; n < MM_N; n++) {
            int acc = 0;
            for (int k = 0; k < MM_K; k++)
                acc += x[((m / 8) * (MM_K / 8) + k / 8) * 64 + (m % 8) * 8 + k % 8] *
                       w[((k / 8) * (MM_N / 8) + n / 8) * 64 + (k % 8) * 8 + n % 8];
            yc[((m / 8) * (MM_N / 8) + n / 8) * 64 + (m % 8) * 8 + n % 8] = acc;
        }
#endif
    aie::commit(c);
    aie::release(a);
    aie::release(b);
}

static void mmcore_run(int8_t *A, int8_t *B, int8_t *C) {
    aieSetDevice(0);
    aieArray device;
    aieMesh mesh = device.partition({3, 6, 0, 6}, 1, 1);
    mmcore<<<mesh>>>(A, B, C);
}

int main() {
    printf("=== mmcore: one core, C[%d x %d] int32 = A[%d x %d] . B[%d x %d], int8, %d MACs per call ===\n", MM_M, MM_N,
           MM_M, MM_K, MM_K, MM_N, MM_M * MM_N * MM_K);
    int8_t *A = (int8_t *)malloc(MM_M * MM_K), *B = (int8_t *)malloc(MM_K * MM_N);
    int8_t *Ap = (int8_t *)__Runtime_Alloc(MM_M * MM_K), *Bp = (int8_t *)__Runtime_Alloc(MM_K * MM_N);
    int32_t *Ct = (int32_t *)__Runtime_Alloc(MM_M * MM_N * 4);
    mmc_init(A, B);
    mmc_pack(A, Ap, MM_M, MM_K);
    mmc_pack(B, Bp, MM_K, MM_N);
    memset(Ct, 0, MM_M * MM_N * 4);
    Xil_DCacheFlushRange((UINTPTR)Ap, MM_M * MM_K);
    Xil_DCacheFlushRange((UINTPTR)Bp, MM_K * MM_N);
    Xil_DCacheFlushRange((UINTPTR)Ct, MM_M * MM_N * 4);
    mmcore_run(Ap, Bp, (int8_t *)Ct);
    Xil_DCacheInvalidateRange((UINTPTR)Ct, MM_M * MM_N * 4);
    const int bad = mmc_verify(A, B, Ct);
    printf("[mmcore] expected SUM0 = SUM1 = SUM2 = %d; efficiency = %d / (CYCn * 512)\n", mmc_checksum(A, B),
           MM_M * MM_N * MM_K);
    printf(bad ? "[mmcore] GOLDEN FAIL (%d)\n" : "[mmcore] GOLDEN PASS\n", bad);
    return bad ? 1 : 0;
}
