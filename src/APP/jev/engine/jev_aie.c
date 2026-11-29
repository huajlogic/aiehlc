/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* The prefill matmul on the AIE (jev_aie.h). Per launch: x quantized int8 per (token, 1024-K chunk) -- the
 * numerics the CPU engine checks with QW_W8A8C + QW_W8_POW2 -- into the kernel's blocks, put in the plan's DDR
 * order, one launch per 4096-row slice, y read back from the kernel's row-block layout. */
#include "jev_aie.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

void qw_dcache_flush(intptr_t adr, intptr_t len);
void qw_dcache_invalidate(intptr_t adr, intptr_t len);

/* tokens t0 .. t0 + nt - 1 of x (row stride K), K slice s, into the logical x tensor: token tl -> group tl / JA_M,
 * block (group, K chunk, half, tl % JA_M / 8), row tl % 8; unused tokens stay zero (scale 0) */
static void prep_tokens(const float *x, int K, int t0, int t1, int s, int8_t *xl) {
    for (int tl = t0; tl < t1; tl++) {
        const int g = tl / JA_M, tb = tl % JA_M / 8, row = tl % 8;
        for (int kc = 0; kc < 4; kc++) {
            const float *v = x + (size_t)tl * K + (size_t)s * 4096 + kc * 1024;
            float a = 0;
            for (int k = 0; k < 1024; k++)
                a = fabsf(v[k]) > a ? fabsf(v[k]) : a;
            const float sc = a / 127.0f, inv = a > 0 ? 127.0f / a : 0;
            for (int h = 0; h < 2; h++) {
                int8_t *b = xl + ((((size_t)g * 4 + kc) * 2 + h) * JA_TB + tb) * JA_XCB;
                for (int kk = 0; kk < 512; kk++) {
                    const float q = v[h * 512 + kk] * inv;
                    b[(kk / 8) * 64 + row * 8 + kk % 8] = (int8_t)(q >= 0 ? (int)(q + 0.5f) : -(int)(-q + 0.5f));
                }
                ((float *)(b + 4096))[row] = sc;
            }
        }
    }
}

struct prep_job {
    const float *x;
    int K, nt, s;
    int8_t *xl;
};
static void prep_part(void *c, int part, int nparts) {
    const struct prep_job *j = (const struct prep_job *)c;
    prep_tokens(j->x, j->K, j->nt * part / nparts, j->nt * (part + 1) / nparts, j->s, j->xl);
}

/* y of one launch into the matmul's output, mesh columns [part share) of it: their row blocks (8 per column) sit in
 * one contiguous range of ybuf (row ((rb / U) MR + group) U + rb % U), which the part invalidates itself -- a worker
 * core must drop its own stale lines (doc/plan/qwen_palmyra.md 2026-11-27), not rely on the launching core's */
struct scat_job {
    const float *ybuf;
    float *y;
    int R, l, s, t0, nt;
};
static void scat_part(void *c, int part, int nparts) {
    const struct scat_job *j = (const struct scat_job *)c;
    const int ncol = JA_ROWS / 16 / JA_U, c0 = ncol * part / nparts, c1 = ncol * (part + 1) / nparts;
    if (c1 <= c0)
        return;
    const size_t rowf = (size_t)JA_M * 16; /* floats per y row */
    qw_dcache_invalidate((intptr_t)(j->ybuf + (size_t)c0 * JA_G * JA_U * rowf),
                         (intptr_t)((size_t)(c1 - c0) * JA_G * JA_U * rowf * sizeof(float)));
    for (int rb = c0 * JA_U; rb < c1 * JA_U; rb++) {
        const int row0 = j->l * JA_ROWS + rb * 16;
        if (row0 >= j->R)
            break;
        const int nr = j->R - row0 < 16 ? j->R - row0 : 16;
        for (int tl = 0; tl < j->nt; tl++) {
            const int g = tl / JA_M, pos = ((rb / JA_U) * JA_G + g) * JA_U + rb % JA_U;
            const float *src = j->ybuf + ((size_t)pos * JA_M + tl % JA_M) * 16;
            float *dst = j->y + (size_t)(j->t0 + tl) * j->R + row0;
            if (j->s == 0)
                memcpy(dst, src, sizeof(float) * nr);
            else
                for (int i = 0; i < nr; i++)
                    dst[i] += src[i];
        }
    }
}

void jev_matmul_aie(void *ctx, const qw_mat *w, const float *x, int n, float *y) {
    ja_ctx *a = (ja_ctx *)ctx;
    if (w->type != QW_Q4G64 || w->cols % 4096 || w->prow % JA_ROWS) {
        qw_matmul_cpu(NULL, w, x, n, y);
        return;
    }
    const int R = w->rows, S = w->cols / 4096, L = w->prow / JA_ROWS;
    for (int t0 = 0; t0 < n; t0 += JA_MT) {
        const int nt = n - t0 < JA_MT ? n - t0 : JA_MT;
        for (int s = 0; s < S; s++) {
            double c0 = a->now ? a->now() : 0;
            /* the unused token rows stay zero (scale 0); the tokens are quantized on the worker cores when there are */
            memset(a->xlog, 0, JA_XLOG);
            struct prep_job pj = {x + (size_t)t0 * w->cols, w->cols, nt, s, a->xlog};
            if (a->par)
                a->par(prep_part, &pj);
            else
                prep_part(&pj, 0, 1);
            const long xb = a->put_x(a->xlog, a->xbuf);
            qw_dcache_flush((intptr_t)a->xbuf, xb);
            if (a->now)
                a->cpu_s += a->now() - c0;
            for (int l = 0; l < L; l++) {
                const double t1 = a->now ? a->now() : 0;
                a->launch((int8_t *)(w->data + (size_t)(s * L + l) * a->img_stride), a->xbuf, (int8_t *)a->ybuf);
                a->launches++;
                const double t2 = a->now ? a->now() : 0;
                struct scat_job sj = {a->ybuf, y, R, l, s, t0, nt};
                if (a->par)
                    a->par(scat_part, &sj);
                else
                    scat_part(&sj, 0, 1);
                if (a->now)
                    a->aie_s += t2 - t1, a->cpu_s += a->now() - t2;
            }
        }
    }
}
