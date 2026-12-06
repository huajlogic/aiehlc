// Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Host side of kbench.cc: the input bytes of the four kmore.h kernels, packed as each kernel reads them, and the
// scalar reference of every output. One input buffer pair feeds all four kernels:
//
//   a (6144 B): [0, 3072) bf16 A of gemm_bf16 | [3072, 6144) int16 A of gemm_i16 = also int16 x of fir_i16 and int8
//               a of ew_i8 (the same bytes, read as each kernel's type)
//   b (12288 B): [0, 6144) bf16 B of gemm_bf16 | [6144, 12288) int16 B of gemm_i16 = also fir_i16 taps (first 16)
//               and int8 b of ew_i8
//   c (8192 B): [0, 2048) int32 C of gemm_i16 | [2048, 4096) fp32 C of gemm_bf16 | [4096, 6144) int16 y of fir_i16
//               | [6144, 8192) int8 y of ew_i8
//
// Values are small (bf16 small integers, int16 in [-512, 511], taps in [-64, 63]) so every product sum is exact
// in its accumulator and the references are bit-exact.
#ifndef KBENCH_HOST_H
#define KBENCH_HOST_H

#include "xil_cache.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define KB_A_BYTES 6144
#define KB_B_BYTES 12288
#define KB_C_BYTES 8192
#define KB_HALF_A 3072
#define KB_HALF_B 6144
#define KB_M 16
#define KB_N 32
#define KB_K 96
#define KB_FIR_N 1024
#define KB_FIR_T 16
#define KB_FIR_SHIFT 6
#define KB_EW_N 2048
#define KB_EW_SHIFT 4

static unsigned kb_seed = 2026;
static inline int kb_rand(int lo, int hi) {
    kb_seed = kb_seed * 1103515245u + 12345u;
    return lo + (int)((kb_seed >> 16) % (unsigned)(hi - lo + 1));
}
static inline uint16_t kb_bf16(int v) { // a small integer is exact in bf16
    float f = (float)v;
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static inline int32_t kb_floor_shift(int64_t v, int s) { return (int32_t)(v >> s); }
static inline int32_t kb_sat(int64_t v, int64_t lo, int64_t hi) { return (int32_t)(v < lo ? lo : v > hi ? hi : v); }

// Logical (row-major) operands, kept for the references.
struct kb_data {
    int16_t ai[KB_M * KB_K], bi[KB_K * KB_N]; // gemm_i16
    int16_t af[KB_M * KB_K], bf[KB_K * KB_N]; // gemm_bf16 (as small integers)
};

// Fill a / b (the bytes the kernels get) and the logical copies in d.
static inline void kb_init(struct kb_data *d, uint8_t *a, uint8_t *b) {
    for (int i = 0; i < KB_M * KB_K; i++)
        d->af[i] = (int16_t)kb_rand(-8, 8), d->ai[i] = (int16_t)kb_rand(-512, 511);
    for (int i = 0; i < KB_K * KB_N; i++)
        d->bf[i] = (int16_t)kb_rand(-8, 8), d->bi[i] = (int16_t)kb_rand(-512, 511);
    uint16_t *a16 = (uint16_t *)a, *b16 = (uint16_t *)b;
    // bf16 8 x 8 tiles: A [M/8][K/8][64], B [K/8][N/8][64]
    for (int r = 0; r < KB_M; r++)
        for (int k = 0; k < KB_K; k++)
            a16[((r / 8) * (KB_K / 8) + k / 8) * 64 + (r % 8) * 8 + k % 8] = kb_bf16(d->af[r * KB_K + k]);
    for (int k = 0; k < KB_K; k++)
        for (int n = 0; n < KB_N; n++)
            b16[((k / 8) * (KB_N / 8) + n / 8) * 64 + (k % 8) * 8 + n % 8] = kb_bf16(d->bf[k * KB_N + n]);
    // int16 tiles: A [M/4][K/4][4 x 4], B [K/4][N/8][4 x 8]
    int16_t *ai = (int16_t *)(a + KB_HALF_A), *bi = (int16_t *)(b + KB_HALF_B);
    for (int r = 0; r < KB_M; r++)
        for (int k = 0; k < KB_K; k++)
            ai[((r / 4) * (KB_K / 4) + k / 4) * 16 + (r % 4) * 4 + k % 4] = d->ai[r * KB_K + k];
    for (int k = 0; k < KB_K; k++)
        for (int n = 0; n < KB_N; n++)
            bi[((k / 4) * (KB_N / 8) + n / 8) * 32 + (k % 4) * 8 + n % 8] = d->bi[k * KB_N + n];
    // fir taps: the first 16 int16 of the int16 B region, brought to [-64, 63]
    // (they are B(t / 8, t % 8) of the first 4 x 8 tile: keep the logical copy in step)
    for (int t = 0; t < KB_FIR_T; t++) {
        bi[t] = (int16_t)(bi[t] % 64);
        d->bi[(t / 8) * KB_N + t % 8] = bi[t];
    }
}

// Expected c (8192 B) from the bytes in a / b; returns nothing, writes want.
static inline void kb_reference(const uint8_t *a, const uint8_t *b, const struct kb_data *d, uint8_t *want) {
    int32_t *ci = (int32_t *)want;
    float *cf = (float *)(want + 2048);
    for (int r = 0; r < KB_M; r++)
        for (int n = 0; n < KB_N; n++) {
            int64_t si = 0, sf = 0;
            for (int k = 0; k < KB_K; k++)
                si += (int64_t)d->ai[r * KB_K + k] * d->bi[k * KB_N + n],
                    sf += (int64_t)d->af[r * KB_K + k] * d->bf[k * KB_N + n];
            const int ti = ((r / 4) * (KB_N / 8) + n / 8) * 32 + (r % 4) * 8 + n % 8;
            const int tf = ((r / 8) * (KB_N / 8) + n / 8) * 64 + (r % 8) * 8 + n % 8;
            ci[ti] = (int32_t)si;
            cf[tf] = (float)sf;
        }
    const int16_t *x = (const int16_t *)(a + KB_HALF_A), *h = (const int16_t *)(b + KB_HALF_B);
    int16_t *y = (int16_t *)(want + 4096);
    for (int i = 0; i < KB_FIR_N; i++) {
        int64_t s = 0;
        for (int t = 0; t < KB_FIR_T; t++)
            s += (int64_t)x[i + t] * h[t];
        y[i] = (int16_t)kb_sat(kb_floor_shift(s, KB_FIR_SHIFT), -32768, 32767);
    }
    const int8_t *ea = (const int8_t *)(a + KB_HALF_A), *eb = (const int8_t *)(b + KB_HALF_B);
    int8_t *ey = (int8_t *)(want + 6144);
    for (int i = 0; i < KB_EW_N; i++) {
        const int64_t s = (int64_t)ea[i] * eb[i] + 3 * (int64_t)ea[i];
        ey[i] = (int8_t)kb_sat(kb_floor_shift(s, KB_EW_SHIFT), -128, 127);
    }
}

// The checksum the core klogs per kernel (SUMn): sum of the region's 32-bit words times (i % 7 + 1).
static inline int kb_checksum(const uint8_t *region, int bytes) {
    uint32_t s = 0;
    const uint32_t *w = (const uint32_t *)region;
    for (int i = 0; i < bytes / 4; i++)
        s += w[i] * (uint32_t)(i % 7 + 1);
    return (int)s;
}

static inline int kb_verify(const uint8_t *got, const uint8_t *want) {
    static const char *const name[4] = {"gemm_i16", "gemm_bf16", "fir_i16", "ew_i8"};
    int bad_all = 0;
    for (int r = 0; r < 4; r++) {
        int bad = 0;
        for (int i = 0; i < 2048; i++)
            bad += got[r * 2048 + i] != want[r * 2048 + i];
        printf("[kbench] %-9s expected SUM%d = %d, %s (%d bytes differ)\n", name[r], r,
               kb_checksum(want + r * 2048, 2048), bad ? "FAIL" : "PASS", bad);
        bad_all += bad;
    }
    return bad_all;
}

#endif
