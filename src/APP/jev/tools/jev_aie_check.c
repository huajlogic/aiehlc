/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* x86 check of the prefill path without the board: one matrix through jev_aie.c (x prep, put_x, y scatter) with
 * the launch EMULATED from the plan's DDR images (the inverse of aiehlc_plan_arrange, found by arranging
 * word-tagged buffers, then the kernel's integer arithmetic), against qw_matmul_cpu on the decode blob.
 * Build: cc -O2 -fopenmp -include <lib build>/aiehlc_plan.h -I.. jev_aie_check.c ../engine/jev_aie.c
 *           <qwen>/engine/qwen_engine.c -o check -lm
 * usage: check <decode blob> <prefill blob> <tensor name> [tokens] */
#include "jev_aie.h"
#include "jev_engine.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void qw_dcache_flush(intptr_t a, intptr_t n) { (void)a, (void)n; }
void qw_dcache_invalidate(intptr_t a, intptr_t n) { (void)a, (void)n; }

#define HB 4416
#define JR 2
#define WIDXH(rb, kc, h) ((((rb) / JR * 4 + (kc)) * 2 + (h)) * JR + (rb) % JR)

static uint32_t *inv_of(int arg, size_t logical_bytes) { /* image word -> logical word (or UINT32_MAX) */
    const size_t nl = logical_bytes / 4, ni = (size_t)aiehlc_plan_bytes(arg) / 4;
    uint32_t *src = malloc(nl * 4), *dst = malloc(ni * 4), *inv = malloc(ni * 4);
    for (size_t i = 0; i < nl; i++)
        src[i] = (uint32_t)i;
    memset(dst, 0xFF, ni * 4);
    aiehlc_plan_arrange(arg, src, dst);
    memcpy(inv, dst, ni * 4);
    free(src), free(dst);
    return inv;
}
static uint32_t *g_inv_w, *g_inv_x;
static void unarrange(const uint32_t *inv, size_t ni, const int8_t *img, int8_t *logical) {
    for (size_t i = 0; i < ni; i++)
        if (inv[i] != UINT32_MAX)
            memcpy(logical + (size_t)inv[i] * 4, img + i * 4, 4);
}
static void emu_launch(int8_t *w, int8_t *x, int8_t *y) {
    static int8_t lw[2048 * HB], lx[JA_XLOG];
    unarrange(g_inv_w, (size_t)aiehlc_plan_bytes(0) / 4, w, lw);
    unarrange(g_inv_x, (size_t)aiehlc_plan_bytes(1) / 4, x, lx);
    float *yf = (float *)y;
    memset(yf, 0, JA_YB);
#pragma omp parallel for
    for (int rb = 0; rb < 256; rb++) {
        int8_t w8[512][16];
        for (int kc = 0; kc < 4; kc++)
            for (int h = 0; h < 2; h++) {
                const int8_t *c = lw + (size_t)WIDXH(rb, kc, h) * HB;
                const int16_t *fq = (const int16_t *)(c + 4096);
                const float *pw = (const float *)(c + 4352);
                for (int k = 0; k < 512; k++)
                    for (int n = 0; n < 16; n++) {
                        const int gl = k / 64, e = (k % 64) * 16 + n, b = (uint8_t)c[gl * 512 + e / 2];
                        const int v = (e & 1) ? ((b >> 4) & 15) : (b & 15), q4 = v >= 8 ? v - 16 : v;
                        const int pr = q4 * fq[gl * 16 + n], q0 = pr >> 7, rm = pr & 127;
                        w8[k][n] = (int8_t)(q0 + (rm > 64 || (rm == 64 && (q0 & 1))));
                    }
                for (int g = 0; g < JA_G; g++)
                    for (int tb = 0; tb < JA_TB; tb++) {
                        const int8_t *xb = lx + ((((size_t)g * 4 + kc) * 2 + h) * JA_TB + tb) * JA_XCB;
                        const int pos = ((rb / JA_U) * JA_G + g) * JA_U + rb % JA_U;
                        for (int t = 0; t < 8; t++)
                            for (int n = 0; n < 16; n++) {
                                int32_t d = 0;
                                for (int k = 0; k < 512; k++)
                                    d += xb[(k / 8) * 64 + t * 8 + k % 8] * w8[k][n];
                                yf[((size_t)pos * JA_M + tb * 8 + t) * 16 + n] +=
                                    (float)d * (((const float *)(xb + 4096))[t] * pw[n]);
                            }
                    }
            }
    }
}
/* the pipelined path (ybuf2 + post / join), deferred: the posted scatter runs at join, i.e. AFTER the next launch
 * wrote the other y buffer -- a wrong buffer pairing shows up as an error */
static void (*g_pf)(void *, int, int);
static void *g_pc;
static void post_def(void (*fn)(void *, int, int), void *c) { g_pf = fn, g_pc = c; }
static void join_def(void) {
    if (g_pf)
        g_pf(g_pc, 0, 1);
    g_pf = NULL;
}
static long put_x(const int8_t *x, int8_t *dst) {
    aiehlc_plan_arrange(1, x, dst);
    return aiehlc_plan_bytes(1);
}

static const void *map_file(const char *p, size_t *n) {
    int fd = open(p, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st))
        return NULL;
    *n = st.st_size;
    return mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0);
}
static const struct qw_tensor_ent *find_ent(const uint8_t *b, const char *name) {
    const struct qw_header *h = (const struct qw_header *)b;
    const struct qw_tensor_ent *e = (const struct qw_tensor_ent *)(b + h->table_off);
    for (uint32_t i = 0; i < h->n_tensors; i++)
        if (!strncmp(e[i].name, name, 64))
            return &e[i];
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <decode blob> <prefill blob> <tensor> [tokens]\n", argv[0]);
        return 2;
    }
    if (argc >= 6 && !strcmp(argv[3], "--model")) { /* whole model: golden sequence 0 with the emulated launches */
        size_t nb, nh, ng;
        const void *bp = map_file(argv[2], &nb);
        const jev_head *head = (const jev_head *)map_file(argv[4], &nh);
        const char *g = (const char *)map_file(argv[5], &ng);
        int cnt;
        memcpy(&cnt, g, 4);
        const int *lens = (const int *)(g + 4), *toks = lens + cnt;
        size_t ntok = 0;
        for (int i = 0; i < cnt; i++)
            ntok += (size_t)lens[i];
        const float *gscore = (const float *)(toks + ntok);
        qw_model m;
        char err[200];
        if (qw_open(&m, bp, nb, 2048, JA_MT, err, sizeof err)) {
            fprintf(stderr, "qw_open: %s\n", err);
            return 1;
        }
        g_inv_w = inv_of(0, (size_t)2048 * HB);
        g_inv_x = inv_of(1, JA_XLOG);
        static ja_ctx a;
        a.launch = emu_launch, a.put_x = put_x;
        a.img_stride = (aiehlc_plan_bytes(0) + 16383) & ~16383L;
        a.xlog = malloc(JA_XLOG), a.xbuf = malloc(aiehlc_plan_bytes(1)), a.ybuf = malloc(JA_YB);
        a.post = post_def, a.join = join_def, a.ybuf2 = malloc(JA_YB);
        jev_aie_init(&a, aiehlc_plan_bytes(1));
        m.matmul = jev_matmul_aie, m.matmul_ctx = &a;
        const int nseq = argc > 6 ? atoi(argv[6]) : 1;
        size_t off = 0;
        for (int i = 0; i < nseq; i++) {
            float sc = 0;
            jev_score(&m, head, toks + off, lens[i], &sc);
            printf("seq %d len %d score %.4f golden %.4f\n", i, lens[i], sc, gscore[i]);
            fflush(stdout);
            off += (size_t)lens[i];
        }
        return 0;
    }
    const int n = argc > 4 ? atoi(argv[4]) : 100;
    size_t nd, np;
    const uint8_t *bd = map_file(argv[1], &nd), *bp = map_file(argv[2], &np);
    qw_model m;
    char err[200];
    if (qw_open(&m, bd, nd, 512, 8, err, sizeof err)) {
        fprintf(stderr, "qw_open: %s\n", err);
        return 1;
    }
    const struct qw_tensor_ent *ed = find_ent(bd, argv[3]), *ep = find_ent(bp, argv[3]);
    if (!ed || !ep || ed->type != QW_Q4G64) {
        fprintf(stderr, "no Q4G64 tensor %s\n", argv[3]);
        return 1;
    }
    qw_mat wd = {0}, wp;
    wd.type = ed->type, wd.rows = ed->rows, wd.cols = ed->cols, wd.prow = ed->reserved, wd.data = bd + ed->offset;
    wp = wd, wp.data = bp + ep->offset;
    g_inv_w = inv_of(0, (size_t)2048 * HB);
    g_inv_x = inv_of(1, JA_XLOG);
    float *x = malloc(sizeof(float) * (size_t)n * wd.cols), *yr = malloc(sizeof(float) * (size_t)n * wd.rows),
          *ya = malloc(sizeof(float) * (size_t)n * wd.rows);
    srand(7);
    for (size_t i = 0; i < (size_t)n * wd.cols; i++)
        x[i] = (float)rand() / RAND_MAX * 2 - 1;
    qw_matmul_cpu(NULL, &wd, x, n, yr);
    ja_ctx a = {0};
    a.launch = emu_launch, a.put_x = put_x;
    a.img_stride = (aiehlc_plan_bytes(0) + 16383) & ~16383L;
    a.xlog = malloc(JA_XLOG), a.xbuf = malloc(aiehlc_plan_bytes(1)), a.ybuf = malloc(JA_YB);
    if (getenv("JA_DIRECT"))
        jev_aie_init(&a, aiehlc_plan_bytes(1));
    if (getenv("JA_PIPE"))
        a.post = post_def, a.join = join_def, a.ybuf2 = malloc(JA_YB);
    jev_matmul_aie(&a, &wp, x, n, ya);
    double num = 0, den = 0, maxe = 0;
    for (size_t i = 0; i < (size_t)n * wd.rows; i++) {
        const double e = fabs((double)ya[i] - yr[i]);
        num += e * e, den += (double)yr[i] * yr[i], maxe = e > maxe ? e : maxe;
    }
    printf("%s %d x %d, %d tokens: rel rms err %.4g, max abs err %.4g (y[0] aie %g cpu %g)\n", argv[3], wd.rows,
           wd.cols, n, sqrt(num / (den + 1e-30)), maxe, ya[0], yr[0]);
    return 0;
}
