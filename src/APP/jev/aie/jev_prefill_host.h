/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host side of jev_prefill.cc: a self test of the prefill GEMM (4096 rows x 4096 K x JPH_M tokens) against
 * the scalar reference (the math of qw_matmul_cpu), with timing. The kernel uses none of it.
 ******************************************************************************/
#ifndef JEV_PREFILL_HOST_H
#define JEV_PREFILL_HOST_H
#include "xil_cache.h"
#include "xiltimer.h"
#include "xtimer_config.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void __Runtime_ctrl_high_throughput_enable(int on);
void __Runtime_ctrl_pmap_enable(int on);
void *__Runtime_alloc_uncached(size_t bytes);
void __Runtime_phase_cycles(unsigned long long *cyc, unsigned int *calls); /* kload, bdcfg, coreen, startio */
void __Runtime_wait_io_cycles(unsigned long long *cycles, unsigned int *calls);
#if __has_include("aiehlc_plan.h")
#include "aiehlc_plan.h"
#else
void aiehlc_plan_arrange(int arg, const void *src, void *dst);
long aiehlc_plan_bytes(int arg);
#endif

#ifdef JP_M
#define JPH_M JP_M
#else
#define JPH_M 128
#endif
#define JPH_TB (JPH_M / 8)
#ifndef JPH_REF_T /* tokens the scalar reference checks (it runs on the A78: ~0.5 s per token at stride 1) */
#define JPH_REF_T JPH_M
#endif
#ifndef JP_R
#define JP_R 1
#endif
#define JPH_WIDX(rb, kc) (((rb) / JP_R * 4 + (kc)) * JP_R + (rb) % JP_R) /* the kernel's JP_WIDX */
#ifndef JP_MR
#define JP_MR 4
#endif
#ifndef JP_MC
#define JP_MC 4
#endif
/* y position of row block rb (JP_YCOL = 1: y is declared per mesh column, see jev_prefill_kernel.cc) */
#ifndef JP_TR
#define JP_TR 0
#endif
#define JPH_G (1 + JP_TR * (JP_MR - 1)) /* token groups (the kernel's JP_XG) */
#define JPH_U (256 / (JP_MC * (JP_MR - JP_TR * (JP_MR - 1))))
#ifndef JP_YCOL
#define JP_YCOL 0
#endif
#define JPH_YPOS(rb) (JP_YCOL ? ((((rb) / JPH_U) % JP_MC * JP_MR + (rb) / JPH_U / JP_MC) * JPH_U + (rb) % JPH_U) : (rb))
/* checked token i (spread over the token groups) and the y float index of (row block rb, checked token i, row n) */
#define JPH_TOK(i) (((i) % JPH_G) * JPH_M + (i) / JPH_G)
#define JPH_YROW(rb, g) (JP_TR ? (((rb) / JPH_U) * JP_MR + (g)) * JPH_U + (rb) % JPH_U : JPH_YPOS(rb))
#define JPH_YIDX(rb, i, n) (((size_t)JPH_YROW(rb, JPH_TOK(i) / JPH_M) * JPH_M + JPH_TOK(i) % JPH_M) * 16 + (n))
#define JPH_ROWS 4096
#define JPH_K 4096
#ifndef JP_W8PRE
#define JP_W8PRE 0
#endif
#define JPH_CB 8704 /* a Q4G64 chunk (the reference's format) */
#ifndef JP_W8HC
#define JP_W8HC 0
#endif
#define JPH_DCB (8704 + JP_W8PRE * 64 - JP_W8HC * 4352) /* the kernel's chunk (JP_CB): + precomputed conversion */
#define JPH_WIDXH(rb, kc, h) ((((rb) / JP_R * 4 + (kc)) * 2 + (h)) * JP_R + (rb) % JP_R) /* the kernel's JP_WIDXH */
#define JPH_WBYTES ((size_t)JPH_ROWS / 16 * 4 * JPH_CB)
#ifndef JP_W8H
#define JP_W8H 0
#endif
#define JPH_XCB (8704 - JP_W8H * 4544) /* the kernel's JP_XCB */
#define JPH_XH (1 + JP_W8H)            /* x blocks per K chunk and token block */
#define JPH_XBYTES ((size_t)JPH_G * 4 * JPH_XH * JPH_TB * JPH_XCB)
#define JPH_YBYTES ((size_t)JPH_ROWS * JPH_G * JPH_M * 4)

static uint32_t jph_rng(uint32_t *s) {
    *s ^= *s << 13, *s ^= *s >> 17, *s ^= *s << 5;
    return *s;
}

static float jph_bf16(const uint8_t *p) {
    uint32_t u = (uint32_t)p[1] << 24 | (uint32_t)p[0] << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* x block (kc, tb): tiles [16 gg][2 q][4 k16][4 m][16], then scales [16 gg][2 q][4 m] fp32 */
static int8_t *jph_xblk2(int8_t *x, int kc, int h, int tb) { /* tb: the token block over all groups; h: K half */
    return x + ((((size_t)(tb / JPH_TB) * 4 + kc) * JPH_XH + h) * JPH_TB + tb % JPH_TB) * JPH_XCB;
}
static int8_t *jph_xblk(int8_t *x, int kc, int tb) { return jph_xblk2(x, kc, 0, tb); }
#ifdef JP_W8 /* x block (kc, tb): the mmul A tiles [128 k-tiles][8 tokens][8 k], then 8 fp32 scales (one per token) */
static int jph_xv(int8_t *x, int t, int k) {
    const int kc = k / 1024, kk = k % 1024;
#if JP_W8H
    return jph_xblk2(x, kc, kk / 512, t / 8)[((kk % 512) / 8) * 64 + (t % 8) * 8 + kk % 8];
#else
    return jph_xblk(x, kc, t / 8)[(kk / 8) * 64 + (t % 8) * 8 + kk % 8];
#endif
}
static float jph_xs8(int8_t *x, int t, int kc) {
    return ((float *)(jph_xblk(x, kc, t / 8) + (JP_W8H ? 4096 : 8192)))[t % 8];
}
/* the kernel's chunk conversion (JP_W8_SCALES / JP_W8_FQ): w8[k][n] and pw[n] = 2^(p-4) of chunk ch */
static void jph_w8(const uint8_t *ch, int8_t (*w8)[16], float *pw) {
    const uint8_t *sb = ch + 8192;
    for (int n = 0; n < 16; n++) {
        int mx = 0;
        for (int g = 0; g < 16; g++) {
            const int b = sb[2 * (g * 16 + n)] | sb[2 * (g * 16 + n) + 1] << 8;
            mx = b > mx ? b : mx;
        }
        const int pf = ((mx >> 7) & 0xFF) + ((mx & 0x7F) != 0);
        const uint32_t pb = (uint32_t)(pf - 4 > 0 ? pf - 4 : 0) << 23;
        memcpy(&pw[n], &pb, 4);
        for (int g = 0; g < 16; g++) {
            const int b = sb[2 * (g * 16 + n)] | sb[2 * (g * 16 + n) + 1] << 8;
            const int e = (b >> 7) & 0xFF, m = e ? ((b & 0x7F) | 0x80) : 0, sh = e - pf + 4;
            int q = 0;
            if (sh >= 0)
                q = m << sh;
            else if (sh > -16) {
                const int kk = -sh, h = 1 << (kk - 1), r = m & ((1 << kk) - 1);
                q = (m >> kk) + (r > h || (r == h && ((m >> kk) & 1)));
            }
            for (int k = g * 64; k < g * 64 + 64; k++) {
                const int e2 = (k % 64) * 16 + n, bb = ch[g * 512 + e2 / 2];
                const int v = (e2 & 1) ? ((bb >> 4) & 15) : (bb & 15), q4 = v >= 8 ? v - 16 : v;
                const int pr = q4 * q, q0 = pr >> 7, rm = pr & 127;
                w8[k][n] = (int8_t)(q0 + (rm > 64 || (rm == 64 && (q0 & 1))));
            }
        }
    }
}
/* JP_W8PRE: the device chunk -- the int4 tiles, then the kernel's factors Fq [group][row] (int16) and row scales */
static void jph_prechunk(const uint8_t *ch, uint8_t *out) {
    const uint8_t *sb = ch + 8192;
    memcpy(out, ch, 8192);
    int16_t fq[256];
    float pw[16];
    for (int n = 0; n < 16; n++) {
        int mx = 0;
        for (int g = 0; g < 16; g++) {
            const int b = sb[2 * (g * 16 + n)] | sb[2 * (g * 16 + n) + 1] << 8;
            mx = b > mx ? b : mx;
        }
        const int pf = ((mx >> 7) & 0xFF) + ((mx & 0x7F) != 0);
        const uint32_t pb = (uint32_t)(pf - 4 > 0 ? pf - 4 : 0) << 23;
        memcpy(&pw[n], &pb, 4);
        for (int g = 0; g < 16; g++) {
            const int b = sb[2 * (g * 16 + n)] | sb[2 * (g * 16 + n) + 1] << 8;
            const int e = (b >> 7) & 0xFF, m = e ? ((b & 0x7F) | 0x80) : 0, sh = e - pf + 4;
            int q = 0;
            if (sh >= 0)
                q = m << sh;
            else if (sh > -16) {
                const int kk = -sh, h = 1 << (kk - 1), r = m & ((1 << kk) - 1);
                q = (m >> kk) + (r > h || (r == h && ((m >> kk) & 1)));
            }
            fq[g * 16 + n] = (int16_t)q;
        }
    }
    memcpy(out + 8192, fq, 512);
    memcpy(out + 8704, pw, 64);
}
#else
static int jph_xv(int8_t *x, int t, int k) { /* x[token t][k] */
    const int kc = k / 1024, g = (k % 1024) / 64, kk = k % 64, tb = t / 8, q = (t % 8) / 4, m = t % 4;
    return jph_xblk(x, kc, tb)[g * 512 + q * 256 + (kk / 16) * 64 + m * 16 + kk % 16];
}
static float *jph_xs(int8_t *x, int t, int g64) { /* scale of token t, K group g64 (0..63) */
    const int kc = g64 / 16, g = g64 % 16, tb = t / 8, q = (t % 8) / 4, m = t % 4;
    return (float *)(jph_xblk(x, kc, tb) + 8192) + g * 8 + q * 4 + m;
}
#endif

#ifdef JP_EPI_BF16 /* the kernel's bf16 epilogue: RNE to bf16, the dot RNE-divided by 4 (srs 2, conv_even) */
static float jph_bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}
static float jph_term(int32_t d, float ws, float xs) {
    int32_t q = d >> 2;
    const int32_t r = d & 3;
    if (r > 2 || (r == 2 && (q & 1)))
        q++;
    return jph_bf((float)q * 4.0f) * jph_bf(ws * jph_bf(xs));
}
#else
static float jph_term(int32_t d, float ws, float xs) { return (float)d * (ws * xs); }
#endif
/* reference of row block rb for every token: ref[t][16] */
#ifdef JP_W8
static void jph_ref_rb(const uint8_t *w, int8_t *x, int rb, float *ref) {
    static int8_t w8[1024][16];
    float pw[16];
    for (int i = 0; i < JPH_REF_T * 16; i++)
        ref[i] = 0;
    for (int kc = 0; kc < 4; kc++) {
        jph_w8(w + (size_t)JPH_WIDX(rb, kc) * JPH_CB, w8, pw);
        for (int t = 0; t < JPH_REF_T; t++)
            for (int n = 0; n < 16; n++) {
                int32_t d = 0;
                for (int k = 0; k < 1024; k++)
                    d += w8[k][n] * jph_xv(x, JPH_TOK(t), kc * 1024 + k);
                ref[t * 16 + n] += (float)d * (jph_xs8(x, JPH_TOK(t), kc) * pw[n]);
            }
    }
}
#else
static void jph_ref_rb(const uint8_t *w, int8_t *x, int rb, float *ref) {
    for (int t = 0; t < JPH_REF_T; t++)
        for (int n = 0; n < 16; n++) {
            float acc = 0;
            for (int g = 0; g < 64; g++) {
                const uint8_t *ch = w + (size_t)JPH_WIDX(rb, g / 16) * JPH_CB, *wt = ch + (g % 16) * 512;
                int32_t d = 0;
                for (int k = 0; k < 64; k++) {
                    const int e = (k % 16) * 16 + n, b = wt[(k / 16) * 128 + e / 2];
                    const int v = (e & 1) ? (b >> 4) : (b & 15);
                    d += (v >= 8 ? v - 16 : v) * jph_xv(x, JPH_TOK(t), g * 64 + k);
                }
                acc += jph_term(d, jph_bf16(ch + 8192 + (g % 16) * 32 + 2 * n), *jph_xs(x, JPH_TOK(t), g));
            }
            ref[t * 16 + n] = acc;
        }
}
#endif

#ifndef JPH_ABS /* the absolute floor of the 1e-3 relative check (outputs are O(10)) */
#define JPH_ABS 1e-2
#endif
#ifndef JPH_LAUNCHES
#define JPH_LAUNCHES 6
#endif
#ifndef JPH_CHECK_STRIDE /* the reference is scalar on the A78: check every JPH_CHECK_STRIDE-th row block */
#define JPH_CHECK_STRIDE 7
#endif
static int jp_selftest(void (*run)(int8_t *, int8_t *, int8_t *)) {
    uint8_t *w = (uint8_t *)malloc(JPH_WBYTES);
    /* the DDR images the plan's shims read: x is re-read once per row block of a core and copied per mesh column,
     * so its image is many times x (aiehlc_plan_bytes) */
    const size_t wimg = (size_t)aiehlc_plan_bytes(0), ximg = (size_t)aiehlc_plan_bytes(1);
    printf("[jev_prefill] DDR images: w %zu B (tensor %zu), x %zu B (tensor %zu)\n", wimg, (size_t)JPH_WBYTES, ximg,
           (size_t)JPH_XBYTES);
    uint8_t *wd = (uint8_t *)(((uintptr_t)__Runtime_alloc_uncached(wimg + 16384) + 16383) & ~(uintptr_t)16383);
    int8_t *x = (int8_t *)malloc(JPH_XBYTES);
    int8_t *xd = (int8_t *)(((uintptr_t)__Runtime_alloc_uncached(ximg + 16384) + 16383) & ~(uintptr_t)16383);
    int8_t *y = (int8_t *)__Runtime_alloc_uncached(JPH_YBYTES);
    float *ref = (float *)malloc((size_t)JPH_M * 16 * 4);
    if (!w || !x || !ref || !wd || !xd || !y) {
        printf("[jev_prefill] out of heap\n");
        return 2;
    }
    uint32_t s = 12345;
    for (size_t i = 0; i < JPH_WBYTES; i++)
        w[i] = (uint8_t)jph_rng(&s);
    for (size_t c = 0; c < JPH_WBYTES / JPH_CB; c++) /* sane bf16 scales: 2^-7 .. 2^-6 */
        for (int j = 0; j < 16 * 16; j++) {
            w[c * JPH_CB + 8192 + 2 * j] = (uint8_t)(jph_rng(&s) & 0x7F);
            w[c * JPH_CB + 8192 + 2 * j + 1] = 0x3C;
        }
    for (int kc = 0; kc < 4; kc++)
        for (int tb = 0; tb < JPH_G * JPH_TB; tb++) {
#if JP_W8H /* two 512-K halves: A tiles, then the 8 per-token chunk scales -- the same in both halves */
            float sc[8];
            for (int i = 0; i < 8; i++)
                sc[i] = 0.001f * (1 + (int)(jph_rng(&s) % 100));
            for (int h = 0; h < 2; h++) {
                int8_t *b = jph_xblk2(x, kc, h, tb);
                for (int i = 0; i < 4096; i++)
                    b[i] = (int8_t)(jph_rng(&s) % 255 - 127);
                memset(b + 4096, 0, 64);
                memcpy(b + 4096, sc, sizeof sc);
            }
#else
            int8_t *b = jph_xblk(x, kc, tb);
            for (int i = 0; i < 8192; i++)
                b[i] = (int8_t)(jph_rng(&s) % 255 - 127);
            for (int i = 0; i < 128; i++)
                ((float *)(b + 8192))[i] = 0.001f * (1 + (int)(jph_rng(&s) % 100));
#endif
        }
#if JP_W8PRE /* the device tensor: chunks in the kernel's format (the reference keeps reading w) */
    {
        uint8_t *wdev = (uint8_t *)malloc((size_t)JPH_ROWS / 16 * 4 * (JPH_DCB * (1 + JP_W8HC)));
#if JP_W8HC /* K halves: tiles of the half, its 128 factors, the row scales */
        static uint8_t tmp[8768];
        for (int rb = 0; rb < JPH_ROWS / 16; rb++)
            for (int kc = 0; kc < 4; kc++) {
                jph_prechunk(w + (size_t)JPH_WIDX(rb, kc) * JPH_CB, tmp);
                for (int h = 0; h < 2; h++) {
                    uint8_t *o = wdev + (size_t)JPH_WIDXH(rb, kc, h) * JPH_DCB;
                    memcpy(o, tmp + h * 4096, 4096);
                    memcpy(o + 4096, tmp + 8192 + h * 256, 256);
                    memcpy(o + 4352, tmp + 8704, 64);
                }
            }
#else
        for (size_t c = 0; c < (size_t)JPH_ROWS / 16 * 4; c++)
            jph_prechunk(w + c * JPH_CB, wdev + c * JPH_DCB);
#endif
        aiehlc_plan_arrange(0, wdev, wd);
        free(wdev);
    }
#else
    aiehlc_plan_arrange(0, w, wd);
#endif
    /* launch 0 reads x, every later launch x2 (x with every int8 negated) -- the check is against x2, so an x the
     * AIE kept from launch 0 (a MemTile held across launches) fails instead of passing */
    int8_t *x2 = (int8_t *)malloc(JPH_XBYTES),
           *xd2 = (int8_t *)(((uintptr_t)__Runtime_alloc_uncached(ximg + 16384) + 16383) & ~(uintptr_t)16383);
    memcpy(x2, x, JPH_XBYTES);
    for (int kc = 0; kc < 4; kc++)
        for (int h = 0; h < JPH_XH; h++)
            for (int tb = 0; tb < JPH_G * JPH_TB; tb++) {
                int8_t *b = x2 + (jph_xblk2(x, kc, h, tb) - x);
                const int nq = JP_W8H ? 4096 : 8192;
                for (int i = 0; i < nq; i++)
                    b[i] = (int8_t)(b[i] == -128 ? 127 : -b[i]);
            }
    aiehlc_plan_arrange(1, x, xd);
    aiehlc_plan_arrange(1, x2, xd2);
    x = x2; /* the reference below */
    printf("[jev_prefill] data ready (w %p x %p y %p), reference of the checked row blocks ...\n", (void *)wd,
           (void *)xd, (void *)y);
    const int nchk = (JPH_ROWS / 16 + JPH_CHECK_STRIDE - 1) / JPH_CHECK_STRIDE;
    float *refs = (float *)malloc((size_t)nchk * JPH_REF_T * 16 * 4);
    if (!refs) {
        printf("[jev_prefill] out of heap for the reference\n");
        return 2;
    }
    for (int i = 0; i < nchk; i++)
        jph_ref_rb(w, x, i * JPH_CHECK_STRIDE, refs + (size_t)i * JPH_REF_T * 16);
    printf("[jev_prefill] reference done, launching\n");
    unsigned long long ph0[4] = {0, 0, 0, 0}, ph1[4] = {0, 0, 0, 0}, wio0 = 0, wio1 = 0;
    unsigned int phc[4], wioc;
    double first = 0, best = 1e9, sum = 0;
    for (int it = 0; it < JPH_LAUNCHES; it++) {
        memset(y, 0, JPH_YBYTES);
        XTime t0, t1;
        XTime_GetTime(&t0);
#ifdef JPH_ALT_W /* a second copy of the weights at another address: launches alternate, as the engine's do */
        static uint8_t *wd2 = NULL;
        if (!wd2) {
            wd2 = (uint8_t *)(((uintptr_t)__Runtime_alloc_uncached(wimg + 16384) + 16383) & ~(uintptr_t)16383);
            memcpy(wd2, wd, wimg);
        }
        run((int8_t *)(it & 1 ? wd2 : wd), it ? xd2 : xd, y);
#else
        run((int8_t *)wd, it ? xd2 : xd, y);
#endif
        XTime_GetTime(&t1);
        const double ms = (double)(t1 - t0) * 1000.0 / COUNTS_PER_SECOND;
        long lb = 0;
        int lrb = -1, lt = -1;
        for (int i = 0; i < nchk; i++)
            for (int t = 0; t < JPH_REF_T; t++)
                for (int n = 0; n < 16; n++) {
                    const int rb = i * JPH_CHECK_STRIDE;
                    const float a = ((const float *)y)[JPH_YIDX(rb, t, n)],
                                r = refs[((size_t)i * JPH_REF_T + t) * 16 + n];
                    if (fabs((double)a - r) > 1e-3 * (fabs(r) + JPH_ABS) && lb++ == 0)
                        lrb = rb, lt = t;
                }
        printf("[jev_prefill] launch %d: %.3f ms, %ld wrong (first rb %d token %d)\n", it, ms, lb, lrb, lt);
        if (it == 0 && lb) { /* failure map: per u (row block mod 16) the wrong tokens, as token-block bitmasks */
            for (int u = 0; u < 16; u++) {
                long cu = 0;
                unsigned tbm = 0;
                for (int i = 0; i < nchk; i++) {
                    const int rb = i * JPH_CHECK_STRIDE;
                    if (rb % 16 != u)
                        continue;
                    for (int t = 0; t < JPH_REF_T; t++)
                        for (int n = 0; n < 16; n++) {
                            const float a = ((const float *)y)[JPH_YIDX(rb, t, n)],
                                        r = refs[((size_t)i * JPH_REF_T + t) * 16 + n];
                            if (fabs((double)a - r) > 1e-3 * (fabs(r) + JPH_ABS))
                                cu++, tbm |= 1u << (t / 8);
                        }
                }
                printf("[jev_prefill] u %2d: %ld wrong, token blocks %04x\n", u, cu, tbm);
            }
            if (JPH_CHECK_STRIDE ==
                1) { /* row block rb = core * 16 + u (16 cores): '.' right, 'x' all wrong, 'p' part */
                for (int c = 0; c < JPH_ROWS / 16 / 16; c++) {
                    printf("[jev_prefill] core %2d u0..15: ", c);
                    for (int u = 0; u < 16; u++) {
                        const int rb = c * 16 + u;
                        long cb = 0;
                        for (int t = 0; t < JPH_REF_T * 16; t++) {
                            const float a = ((const float *)y)[JPH_YIDX(rb, t / 16, t % 16)],
                                        r = refs[(size_t)rb * JPH_REF_T * 16 + t];
                            cb += fabs((double)a - r) > 1e-3 * (fabs(r) + JPH_ABS);
                        }
                        printf("%c", cb == 0 ? '.' : cb == JPH_REF_T * 16 ? 'x' : 'p');
                    }
                    printf("\n");
                }
            }
        }
        if (it == 0) {
            __Runtime_phase_cycles(ph0, phc);
            __Runtime_wait_io_cycles(&wio0, &wioc);
            first = ms;
        } else
            sum += ms, best = ms < best ? ms : best;
    }
    __Runtime_phase_cycles(ph1, phc);
    __Runtime_wait_io_cycles(&wio1, &wioc);
    if (wio1 > wio0) {
        const double n = JPH_LAUNCHES - 1;
        printf("[jev_prefill] phases per steady launch (PMU cycles): kload %.0f bdcfg %.0f coreen %.0f startio %.0f "
               "wait_io %.0f\n",
               (ph1[0] - ph0[0]) / n, (ph1[1] - ph0[1]) / n, (ph1[2] - ph0[2]) / n, (ph1[3] - ph0[3]) / n,
               (wio1 - wio0) / n);
    }
    /* y row rb = [token][16 n] fp32 (token blocks of 2 quads of 4 tokens: the token order) */
    const float *yf = (const float *)y;
    double maxe = 0, maxr = 0;
    long bad = 0, checked = 0;
    int firstbad = -1;
    for (int rb = 0; rb < JPH_ROWS / 16; rb += JPH_CHECK_STRIDE) {
        jph_ref_rb(w, x, rb, ref);
        for (int t = 0; t < JPH_REF_T; t++)
            for (int n = 0; n < 16; n++) {
                const float a = yf[JPH_YIDX(rb, t, n)], r = ref[t * 16 + n];
                const double e = fabs((double)a - r), rel = e / (fabs(r) + JPH_ABS);
                maxe = e > maxe ? e : maxe;
                maxr = rel > maxr ? rel : maxr;
                checked++;
                if (rel > 1e-3 && bad < 24)
                    printf("MISMATCH rb %d t %d n %d: aie %g ref %g\n", rb, t, n, a, r);
                if (rel > 1e-3 && bad++ == 0)
                    firstbad = rb;
            }
    }
    { /* per row block / token block: right (.) or wrong (x), from the reference of the checked row blocks */
        printf("[jev_prefill] row block 0, per token: ");
        jph_ref_rb(w, x, 0, ref);
        for (int t = 0; t < JPH_REF_T; t++) {
            int ok = 1;
            for (int n = 0; n < 16; n++)
                ok &= fabs((double)yf[JPH_YIDX(0, t, n)] - ref[t * 16 + n]) <= 1e-3 * (fabs(ref[t * 16 + n]) + JPH_ABS);
            printf("%c", ok ? '.' : 'x');
        }
        printf("\n");
    }
    const double mac = (double)JPH_ROWS * JPH_K * JPH_M * JPH_G;
    printf("PERF SUMMARY jev_prefill M=%d first %.3f ms, steady %.3f ms mean, best %.3f ms (%.2f TMAC/s, %.2f GB/s "
           "of int4 weights)\n",
           JPH_M * JPH_G, first, sum / (JPH_LAUNCHES - 1), best, mac / (best * 1e9), (double)JPH_WBYTES / (best * 1e6));
    printf("GOLDEN %s: jev_prefill %d x %d x M=%d (per token group), %ld checked, max abs err %.4g, max rel %.3g, %ld "
           "outside 1e-3"
           " (first bad row block %d)\n",
           bad ? "FAIL" : "PASS", JPH_ROWS, JPH_K, JPH_M, checked, maxe, maxr, bad, firstbad);
    return bad ? 1 : 0;
}
#endif
