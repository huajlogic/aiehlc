/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Kernel-only GEMM on the whole palmyra array (4 rows x 36 columns, partition columns 0..35): the DMA is derived
 * from the kernel. Y[576, 64] = B[576, 256] x A[64, 256]^T, int8, written token-major as a decoder layer's output
 * is: Y[token][feature] with the 576 tokens over the 36 mesh columns and the 64 features over the 4 mesh rows.
 * Core (pm, pn) computes the 16 x 16 block at tokens 16 pn, features 16 pm: A's block (weights) depends only on
 * the mesh row, B's (activations) only on the mesh column, Y's on both -- gathered per mesh column (a wide mesh's
 * output: 4 cores into their own column's shim). A probe for wide meshes (doc/plan/jev_palmyra.md, J3).
 ******************************************************************************/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef TOKEN_MAJOR
#define TOKEN_MAJOR 1 /* 0: C[feature][token] (the row-gathered layout of simplegemm_kernel_port.cc) */
#endif
#ifndef HW_COLS
#define HW_COLS 36
#endif
#define G36_M 64
#define G36_N (16 * HW_COLS)
#if TOKEN_MAJOR
#define Y_D0 G36_N
#define Y_D1 64
#define YAT(n, m) C[(n) * G36_M + (m)]
#else
#define Y_D0 64
#define Y_D1 G36_N
#define YAT(n, m) C[(m) * G36_N + (n)]
#endif
#define G36_K 256
#define HW_ROWS 4

__global__ void gemm36(aie::port<input_window_int8 *, aie::IFM, aie::shape<64, 256>> a,
                       aie::port<input_window_int8 *, aie::WEIGHTS, aie::shape<G36_N, 256>> b,
                       aie::port<output_window_int8 *, aie::OFM, aie::shape<Y_D0, Y_D1>> c) {
    const int tm = 16, tn = 16, tk = 64; // C block per core, K chunk per round
    const int pm = aie::program_id(0);   // mesh row: which 16 rows of C
    const int pn = aie::program_id(1);   // mesh col: which 16 columns of C
#if TOKEN_MAJOR
    int8_t *y = aie::store_buffer(c, {pn * tn, pm * tm}, {tn, tm});
#else
    int8_t *y = aie::store_buffer(c, {pm * tm, pn * tn}, {tm, tn});
#endif
    int acc[tm * tn];
    for (int i = 0; i < tm * tn; i++)
        acc[i] = 0;
    for (int j = 0; j < 256 / tk; j++) { // K chunks
        const int8_t *x = aie::load_buffer(a, {pm * tm, j * tk}, {tm, tk});
        const int8_t *w = aie::load_buffer(b, {pn * tn, j * tk}, {tn, tk});
        for (int m = 0; m < tm; m++)
            for (int n = 0; n < tn; n++) {
                int s = 0;
                for (int k = 0; k < tk; k++)
                    s += x[m * tk + k] * w[n * tk + k];
                acc[m * tn + n] += s;
            }
        aie::release(a);
        aie::release(b);
    }
#if TOKEN_MAJOR
    for (int n = 0; n < tn; n++) /* token-major: y[token][feature] */
        for (int m = 0; m < tm; m++)
            y[n * tm + m] = (int8_t)acc[m * tn + n];
#else
    for (int i = 0; i < tm * tn; i++)
        y[i] = (int8_t)acc[i];
#endif
    aie::commit(c);
}

int main() {
    printf("=== Kernel-only GEMM on the whole array, %d x %d mesh ===\n", HW_ROWS, HW_COLS);
    aieSetDevice(0);
    aieArray device;
    aieMesh mesh = device.partition({0, HW_COLS - 1, 0, 6}, HW_ROWS, HW_COLS);
    int8_t *A = (int8_t *)__Runtime_Alloc(G36_M * G36_K);
    int8_t *B = (int8_t *)__Runtime_Alloc(G36_N * G36_K);
    int8_t *C = (int8_t *)__Runtime_Alloc(G36_M * G36_N);
    for (int i = 0; i < G36_M * G36_K; i++)
        A[i] = (int8_t)(16 * ((i / G36_K) % 8) + (i % G36_K) % 16); /* A[m][k] encodes (m mod 8, k mod 16) */
    for (int i = 0; i < G36_N * G36_K; i++)
        B[i] = (int8_t)((i % G36_K) == (i / G36_K) % G36_K); /* one-hot: Y[n][m] = A[m][n] */
    for (int i = 0; i < G36_M * G36_N; i++)
        C[i] = 0;
    gemm36<<<mesh>>>(A, B, C, G36_M, G36_N, G36_K); /* M, N, K: the GEMM lowering reads its dims from them */
    int bad = 0;
    for (int m = 0; m < G36_M; m++)
        for (int n = 0; n < G36_N; n++) {
            int s = 0;
            for (int k = 0; k < G36_K; k++)
                s += A[m * G36_K + k] * B[n * G36_K + k];
            if (YAT(n, m) != (int8_t)s && bad++ < 8)
                printf("MISMATCH Y[%d][%d] = %d, want %d\n", n, m, YAT(n, m), (int8_t)s);
        }
    /* per-core map: core (pm, pn) owns features 16 pm.. and tokens 16 pn.. */
    for (int pm = 0; pm < HW_ROWS; pm++) {
        printf("CORES pm=%d:", pm);
        for (int pn = 0; pn < HW_COLS; pn++) {
            int nb = 0, nt = 0; /* nt: mismatches if the block were stored transposed inside itself */
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++) {
                    const int m = 16 * pm + i, n = 16 * pn + j, mt = 16 * pm + j, nt_ = 16 * pn + i;
                    int s = 0, st = 0;
                    for (int k = 0; k < G36_K; k++)
                        s += A[m * G36_K + k] * B[n * G36_K + k], st += A[mt * G36_K + k] * B[nt_ * G36_K + k];
                    nb += YAT(n, m) != (int8_t)s;
                    nt += YAT(n, m) != (int8_t)st;
                }
            printf(" %c", nb == 0 ? '.' : nt == 0 ? 'T' : 'h');
        }
        printf("\n");
    }
    /* decode core (pm 0, pn 1)'s block: got = 16 (m mod 8) + (n mod 16) names the feature / token it came from */
    for (int j = 0; j < 4; j++) {
        printf("BLK n=%d:", 16 + j);
        for (int i = 0; i < 16; i++) {
            const int v = (uint8_t)YAT(16 + j, i);
            printf(" %d/%d", v / 16, v % 16);
        }
        printf("   (want m/n = i%%8/%d)\n", (16 + j) % 16);
    }
#ifdef CDUMP
    for (int r = 0; r < Y_D0; r++) { /* the whole output, one line per row, for offline decoding */
        printf("CDUMP %d", r);
        for (int c = 0; c < Y_D1; c++)
            printf(" %d", C[r * Y_D1 + c]);
        printf("\n");
    }
#endif
    printf("%s: %d mismatches out of %d\n", bad ? "FAIL" : "PASS", bad, G36_M * G36_N);
    return bad ? 1 : 0;
}
