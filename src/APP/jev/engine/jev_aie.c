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

#if defined(__aarch64__) && !defined(JEV_PREP_SCALAR)
#include <arm_neon.h>
#endif

/* one quantization unit: tokens [tb*8, tb*8+8) of the launch (those < nt), K chunk kc of slice s -> the two x
 * blocks (halves) of their group. A unit owns whole 4 KB blocks, so parts never share a cache line. Rounding is
 * to nearest, ties away from zero (vcvtaq / roundf). Token rows >= nt are left as they are (see x_direct). */
static void prep_unit(const float *x, int K, int nt, int s, int8_t *xl, int ub, int kc) {
    const int g = ub / JA_TB, tb = ub % JA_TB;
    int8_t *b0 = xl + ((((size_t)g * 4 + kc) * 2 + 0) * JA_TB + tb) * JA_XCB;
    int8_t *b1 = xl + ((((size_t)g * 4 + kc) * 2 + 1) * JA_TB + tb) * JA_XCB;
    for (int row = 0; row < 8 && ub * 8 + row < nt; row++) {
        const float *v = x + (size_t)(ub * 8 + row) * K + (size_t)s * 4096 + kc * 1024;
        float a = 0;
#if defined(__aarch64__) && !defined(JEV_PREP_SCALAR)
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0;
        for (int k = 0; k < 1024; k += 8)
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(v + k))), m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(v + k + 4)));
        a = vmaxvq_f32(vmaxq_f32(m0, m1));
#else
        for (int k = 0; k < 1024; k++)
            a = fabsf(v[k]) > a ? fabsf(v[k]) : a;
#endif
        const float sc = a / 127.0f, inv = a > 0 ? 127.0f / a : 0;
        for (int h = 0; h < 2; h++) {
            int8_t *b = h ? b1 : b0;
            const float *vh = v + h * 512;
#if defined(__aarch64__) && !defined(JEV_PREP_SCALAR)
            const float32x4_t vi = vdupq_n_f32(inv);
            for (int kk = 0; kk < 512; kk += 8) {
                const int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(vh + kk), vi));
                const int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(vh + kk + 4), vi));
                const int16x8_t q = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                vst1_s8(b + (kk / 8) * 64 + row * 8, vmovn_s16(q));
            }
#else
            for (int kk = 0; kk < 512; kk++)
                b[(kk / 8) * 64 + row * 8 + kk % 8] = (int8_t)roundf(vh[kk] * inv);
#endif
            ((float *)(b + 4096))[row] = sc;
        }
    }
}

#ifdef JEV_PREP_CHECK /* the reference: the serial per-token quantization, on the launching core */
long jev_prep_mismatch, jev_prep_checked;
static void prep_ref_check(const float *x, int K, int nt, int s, const int8_t *xl) {
    for (int tl = 0; tl < nt; tl++) {
        const int g = tl / JA_M, tb = tl % JA_M / 8, row = tl % 8;
        for (int kc = 0; kc < 4; kc++) {
            const float *v = x + (size_t)tl * K + (size_t)s * 4096 + kc * 1024;
            float a = 0;
            for (int k = 0; k < 1024; k++)
                a = fabsf(v[k]) > a ? fabsf(v[k]) : a;
            const float sc = a / 127.0f, inv = a > 0 ? 127.0f / a : 0;
            for (int h = 0; h < 2; h++) {
                const int8_t *b = xl + ((((size_t)g * 4 + kc) * 2 + h) * JA_TB + tb) * JA_XCB;
                for (int kk = 0; kk < 512; kk++) {
                    const int8_t r = (int8_t)roundf(v[h * 512 + kk] * inv);
                    jev_prep_mismatch += b[(kk / 8) * 64 + row * 8 + kk % 8] != r;
                }
                jev_prep_mismatch += memcmp(&((const float *)(b + 4096))[row], &sc, 4) != 0;
                jev_prep_checked += 513;
            }
        }
    }
}
#endif

struct prep_job {
    const float *x;
    int K, nt, s;
    int8_t *xl;
};
static void prep_part(void *c, int part, int nparts) {
    const struct prep_job *j = (const struct prep_job *)c;
    const int nu = (j->nt + 7) / 8 * 4; /* (8-token block, K chunk) units */
    for (int u = nu * part / nparts; u < nu * (part + 1) / nparts; u++)
        prep_unit(j->x, j->K, j->nt, j->s, j->xl, u / 4, u % 4);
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
    const size_t rowf = (size_t)JA_M * 16; /* floats per y row block (one token group) */
    /* only the lines read: per (column, group, row block) the group's first tokens */
    for (int cc = c0; cc < c1; cc++)
        for (int g = 0; g < JA_G && g * JA_M < j->nt; g++) {
            const int ng = j->nt - g * JA_M < JA_M ? j->nt - g * JA_M : JA_M;
            for (int u = 0; u < JA_U; u++)
                qw_dcache_invalidate((intptr_t)(j->ybuf + ((size_t)(cc * JA_G + g) * JA_U + u) * rowf),
                                     (intptr_t)((size_t)ng * 16 * sizeof(float)));
        }
    int row0 = j->l * JA_ROWS + c0 * JA_U * 16, row1 = j->l * JA_ROWS + c1 * JA_U * 16;
    if (row1 > j->R)
        row1 = j->R;
    if (row0 >= row1)
        return;
    /* token outer: each token's rows [row0, row1) are written in one ascending run */
    for (int tl = 0; tl < j->nt; tl++) {
        const int g = tl / JA_M, tt = tl % JA_M;
        float *dst = j->y + (size_t)(j->t0 + tl) * j->R;
        for (int row = row0; row < row1; row += 16) {
            const int rb = (row - j->l * JA_ROWS) / 16, nr = row1 - row < 16 ? row1 - row : 16;
            const int pos = ((rb / JA_U) * JA_G + g) * JA_U + rb % JA_U;
            const float *src = j->ybuf + ((size_t)pos * JA_M + tt) * 16;
            if (j->s == 0)
                memcpy(dst + row, src, sizeof(float) * nr);
            else
                for (int i = 0; i < nr; i++)
                    dst[row + i] += src[i];
        }
    }
}

void jev_aie_init(ja_ctx *a, long x_bytes) {
    a->x_direct = 0;
    if (x_bytes == (long)JA_XLOG) {
        uint32_t *src = (uint32_t *)a->xlog;
        for (size_t i = 0; i < JA_XLOG / 4; i++)
            src[i] = (uint32_t)i;
        a->put_x(a->xlog, a->xbuf);
        a->x_direct = !memcmp(a->xlog, a->xbuf, JA_XLOG);
    }
    memset(a->xlog, 0, JA_XLOG);
    memset(a->xbuf, 0, (size_t)x_bytes);
    qw_dcache_flush((intptr_t)a->xbuf, x_bytes);
}

static struct scat_job pend; /* the pending scatter; static: the workers read it while this core launches */
static void ja_post_pending(void *c) {
    ja_ctx *a = (ja_ctx *)c;
    a->post(scat_part, &pend);
    a->posted = 1;
}

static double ja_now(const ja_ctx *a) { return a->now ? a->now() : 0; }

/* the pending scatter (one launch's y, still to be added into the output) */
static void scat_flush(ja_ctx *a, struct scat_job *pend, int *have) {
    if (!*have)
        return;
    const double t = ja_now(a);
    if (a->par)
        a->par(scat_part, pend);
    else
        scat_part(pend, 0, 1);
    *have = 0;
    a->scat_s += ja_now(a) - t, a->cpu_s += ja_now(a) - t;
}

void jev_matmul_aie(void *ctx, const qw_mat *w, const float *x, int n, float *y) {
    ja_ctx *a = (ja_ctx *)ctx;
    if (w->type != QW_Q4G64 || w->cols % 4096 || w->prow % JA_ROWS) {
        qw_matmul_cpu(NULL, w, x, n, y);
        return;
    }
    const int R = w->rows, S = w->cols / 4096, L = w->prow / JA_ROWS;
    const int pipe = a->post && a->join && a->ybuf2;
    int have = 0, yi = 0;
    for (int t0 = 0; t0 < n; t0 += JA_MT) {
        const int nt = n - t0 < JA_MT ? n - t0 : JA_MT;
        for (int s = 0; s < S; s++) {
            /* the x of this slice replaces the one the last launch read (the launches are synchronous); a pending
             * scatter is independent of x and waits for the next launch */
            double c0 = ja_now(a);
            /* the tokens are quantized on the worker cores when there are; without x_direct the unused token rows
             * are zeroed (scale 0) and the logical tensor is put in the plan's order */
            int8_t *xl = a->x_direct ? a->xbuf : a->xlog;
            if (!a->x_direct)
                memset(a->xlog, 0, JA_XLOG);
            struct prep_job pj = {x + (size_t)t0 * w->cols, w->cols, nt, s, xl};
            if (a->par)
                a->par(prep_part, &pj);
            else
                prep_part(&pj, 0, 1);
#ifdef JEV_PREP_CHECK
            prep_ref_check(pj.x, pj.K, nt, s, xl);
#endif
            const double c1 = ja_now(a);
            const long xb = a->x_direct ? (long)JA_XLOG : a->put_x(a->xlog, a->xbuf);
            qw_dcache_flush((intptr_t)a->xbuf, xb);
            const double c2 = ja_now(a);
            a->prep_s += c1 - c0, a->putx_s += c2 - c1, a->cpu_s += c2 - c0;
            for (int l = 0; l < L; l++) {
                float *yb = pipe && yi ? a->ybuf2 : a->ybuf;
                a->posted = 0;
                if (have && a->prewait) /* the previous launch's scatter, posted once this launch only waits */
                    a->prewait(ja_post_pending, a);
                else if (have) /* ... or before the launch */
                    a->post(scat_part, &pend), a->posted = 1;
                const double t1 = ja_now(a);
                a->launch((int8_t *)(w->data + (size_t)(s * L + l) * a->img_stride), a->xbuf, (int8_t *)yb);
                a->launches++;
                const double t2 = ja_now(a);
                a->aie_s += t2 - t1;
                if (have && !a->posted) { /* the hook never ran (no wait in the launch): scatter here */
                    a->prewait(NULL, NULL);
                    a->post(scat_part, &pend), a->posted = 1;
                }
                if (have) {
                    a->join();
                    const double t3 = ja_now(a);
                    a->scat_s += t3 - t2, a->cpu_s += t3 - t2;
                    have = 0;
                }
                struct scat_job sj = {yb, y, R, l, s, t0, nt};
                pend = sj, have = 1;
                if (pipe)
                    yi ^= 1;
                else
                    scat_flush(a, &pend, &have);
            }
        }
    }
    scat_flush(a, &pend, &have);
}
