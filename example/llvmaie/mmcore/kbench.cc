// Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// kbench.cc -- runs the four kmore.h kernels (int16 GEMM, bf16 GEMM, int16 FIR, int8 element-wise) on ONE AIE
// core and measures each: KB_REPS calls per kernel, the core cycles of every call klogged as CYC0..3 and a checksum
// of each output region as SUM0..3. The host checks all four outputs byte by byte (kbench_host.h).
//
// Build it once per compiler and compare (see README.md):
//   LLVM_AIE_PATH=<llvm-aie> source script/aiehlc.sh --aie-version 5 --use-llvm-aie \
//       --runtime-source-file $PWD/example/llvmaie/mmcore/kbench.cc
#pragma aie_debug_level(AIE_KERNEL_CONFIG_TRACE) // klog on (CYCn / SUMn), nothing else

// Port shapes, in this file: the kernel analysis reads them from the source text.
#define KB_AR 32
#define KB_AC 192
#define KB_BR 192
#define KB_BC 64
#define KB_CR 32
#define KB_CC 256

#include "kbench_host.h"

// AIEHLC_KERNEL_PROLOGUE_BEGIN
#if defined(__AIENGINE__)
#include "kmore.h"
#endif
// AIEHLC_KERNEL_PROLOGUE_END

#ifndef KB_REPS
#define KB_REPS 4
#endif

__global__ void kbench(aie::port<input_window_int8 *, aie::IFM, aie::shape<KB_AR, KB_AC>> a,
                       aie::port<input_window_int8 *, aie::WEIGHTS, aie::shape<KB_BR, KB_BC>> b,
                       aie::port<output_window_int8 *, aie::OFM, aie::shape<KB_CR, KB_CC>> c) {
    const int8_t *x = aie::load_buffer(a, {0, 0}, {KB_AR, KB_AC}, {.resident = true});
    const int8_t *w = aie::load_buffer(b, {0, 0}, {KB_BR, KB_BC}, {.resident = true});
    int8_t *y = aie::store_buffer(c, {0, 0}, {KB_CR, KB_CC});
#if defined(__AIENGINE__)
    for (int v = 0; v < 4; v++)
        for (int r = 0; r < KB_REPS; r++) {
            const unsigned long long t0 = aie::tile::current().cycles();
            if (v == 0)
                gemm_i16((const int16_t *)(x + 3072), (const int16_t *)(w + 6144), (int32_t *)y);
            else if (v == 1)
                gemm_bf16((const bfloat16 *)x, (const bfloat16 *)w, (float *)(y + 2048));
            else if (v == 2)
                fir_i16((const int16_t *)(x + 3072), (const int16_t *)(w + 6144), (int16_t *)(y + 4096));
            else
                ew_i8(x + 3072, w + 6144, y + 6144);
            const unsigned long long t1 = aie::tile::current().cycles();
            klog(v == 0 ? "CYC0" : v == 1 ? "CYC1" : v == 2 ? "CYC2" : "CYC3", (int)(t1 - t0));
            if (r == KB_REPS - 1) {
                const int32_t *wd = (const int32_t *)(y + v * 2048);
                int s = 0;
                for (int i = 0; i < 512; i++)
                    s += wd[i] * (i % 7 + 1);
                klog(v == 0 ? "SUM0" : v == 1 ? "SUM1" : v == 2 ? "SUM2" : "SUM3", s);
            }
        }
#else
    // The x86 kernel trace only records which blocks are loaded and stored: write the whole output once.
    for (int i = 0; i < KB_CR * KB_CC; i++)
        y[i] = (int8_t)(x[i % (KB_AR * KB_AC)] ^ w[i % (KB_BR * KB_BC)]);
#endif
    aie::commit(c);
    aie::release(a);
    aie::release(b);
}

static void kbench_run(int8_t *A, int8_t *B, int8_t *C) {
    aieSetDevice(0);
    aieArray device;
    aieMesh mesh = device.partition({3, 6, 0, 6}, 1, 1);
    kbench<<<mesh>>>(A, B, C);
}

int main() {
    printf("=== kbench: one core; gemm_i16 / gemm_bf16 %dx%dx%d, fir_i16 %d x %d taps, ew_i8 %d ===\n", KB_M, KB_N,
           KB_K, KB_FIR_N, KB_FIR_T, KB_EW_N);
    static struct kb_data d;
    static uint8_t want[KB_C_BYTES];
    uint8_t *A = (uint8_t *)__Runtime_Alloc(KB_A_BYTES), *B = (uint8_t *)__Runtime_Alloc(KB_B_BYTES);
    uint8_t *C = (uint8_t *)__Runtime_Alloc(KB_C_BYTES);
    memset(A, 0, KB_A_BYTES);
    memset(B, 0, KB_B_BYTES);
    kb_init(&d, A, B);
    kb_reference(A, B, &d, want);
    memset(C, 0, KB_C_BYTES);
    Xil_DCacheFlushRange((UINTPTR)A, KB_A_BYTES);
    Xil_DCacheFlushRange((UINTPTR)B, KB_B_BYTES);
    Xil_DCacheFlushRange((UINTPTR)C, KB_C_BYTES);
    kbench_run((int8_t *)A, (int8_t *)B, (int8_t *)C);
    Xil_DCacheInvalidateRange((UINTPTR)C, KB_C_BYTES);
    const int bad = kb_verify(C, want);
    printf("[kbench] MACs per call: gemm_i16 %d (%d instr x 128), gemm_bf16 %d (%d instr x 512 / 2 per mmul), "
           "fir_i16 %d, ew_i8 %d\n",
           KB_M * KB_N * KB_K, KB_M * KB_N * KB_K / 128, KB_M * KB_N * KB_K, KB_M * KB_N * KB_K / 256,
           KB_FIR_N * KB_FIR_T, KB_EW_N * 2);
    printf(bad ? "[kbench] GOLDEN FAIL (%d)\n" : "[kbench] GOLDEN PASS\n", bad);
    return bad ? 1 : 0;
}
