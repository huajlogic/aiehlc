// Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Host side of mmcore_bench.cc: data, packing into the 8 x 8 tile order of mm_i8.h, the reference.
#ifndef MMCORE_HOST_H
#define MMCORE_HOST_H

#include "xil_cache.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MM_M
#define MM_M 32
#endif
#ifndef MM_K
#define MM_K 192
#endif
#ifndef MM_N
#define MM_N 64
#endif

static inline void mmc_init(int8_t *A, int8_t *B) {
    unsigned s = 12345;
    for (int i = 0; i < MM_M * MM_K; i++) {
        s = s * 1103515245u + 12345u;
        A[i] = (int8_t)((s >> 16) & 0xff);
    }
    for (int i = 0; i < MM_K * MM_N; i++) {
        s = s * 1103515245u + 12345u;
        B[i] = (int8_t)((s >> 16) & 0xff);
    }
}

// Row-major R x C matrix -> [R/8][C/8][8 x 8] row-major tiles.
static inline void mmc_pack(const int8_t *src, int8_t *dst, int R, int C) {
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++)
            dst[((r / 8) * (C / 8) + c / 8) * 64 + (r % 8) * 8 + c % 8] = src[r * C + c];
}

static inline int32_t mmc_ref(const int8_t *A, const int8_t *B, int m, int n) {
    int32_t acc = 0;
    for (int k = 0; k < MM_K; k++)
        acc += A[m * MM_K + k] * B[k * MM_N + n];
    return acc;
}

// Index of C(m, n) in the tiled C the kernel writes.
static inline int mmc_cidx(int m, int n) { return ((m / 8) * (MM_N / 8) + n / 8) * 64 + (m % 8) * 8 + n % 8; }

static inline int mmc_verify(const int8_t *A, const int8_t *B, const int32_t *Ct) {
    int bad = 0;
    for (int m = 0; m < MM_M; m++)
        for (int n = 0; n < MM_N; n++) {
            const int32_t want = mmc_ref(A, B, m, n), got = Ct[mmc_cidx(m, n)];
            if (got != want && bad++ < 5)
                printf("[mmcore] C(%d, %d) = %d, expected %d\n", m, n, (int)got, (int)want);
        }
    return bad;
}

// The checksum the core klogs (SUMn): sum over the tiled C of C[i] * (i % 7 + 1), wrapping in int32.
static inline int mmc_checksum(const int8_t *A, const int8_t *B) {
    uint32_t s = 0;
    for (int m = 0; m < MM_M; m++)
        for (int n = 0; n < MM_N; n++) {
            const int i = mmc_cidx(m, n);
            s += (uint32_t)mmc_ref(A, B, m, n) * (uint32_t)(i % 7 + 1);
        }
    return (int)s;
}

#endif
