/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* jev_x86 <blob.qwb> <head.bin> <golden.bin> [batch]
 * The Open-Jev scorer on x86 (CPU W4A8 matmuls, the same int4 weights the AIE reads) against the MI210 golden
 * file: per candidate sequence the head score, |delta|, and the cosine of the last hidden state; per question
 * (3 candidates each) the probabilities and whether the top choice matches. Prints JEV X86 ... summary lines. */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "jev_engine.h"

static void *map_file(const char *path, size_t *size) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) {
        perror(path);
        exit(1);
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }
    *size = (size_t)st.st_size;
    return p;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s blob.qwb head.bin golden.bin [batch]\n", argv[0]);
        return 2;
    }
    size_t bsz, hsz, gsz;
    const void *blob = map_file(argv[1], &bsz);
    const jev_head *head = (const jev_head *)map_file(argv[2], &hsz);
    const char *g = (const char *)map_file(argv[3], &gsz);
    if (hsz != sizeof(jev_head)) {
        fprintf(stderr, "head.bin is %zu B, expected %zu\n", hsz, sizeof(jev_head));
        return 1;
    }
    int cnt;
    memcpy(&cnt, g, 4);
    const int *lens = (const int *)(g + 4), *toks = lens + cnt;
    size_t ntok = 0;
    for (int i = 0; i < cnt; i++)
        ntok += (size_t)lens[i];
    const float *gscore = (const float *)(toks + ntok), *ghid = gscore + cnt;
    const int batch = argc > 4 ? atoi(argv[4]) : 64;
    qw_model m;
    char err[256];
    if (qw_open(&m, blob, bsz, 4096, batch, err, sizeof err)) {
        fprintf(stderr, "qw_open: %s\n", err);
        return 1;
    }
    if (getenv("JEV_DN_CHUNK")) /* the DeltaNet heads chunked (qwen_engine.c dn_heads_chunk_part) */
        m.dn_chunk = atoi(getenv("JEV_DN_CHUNK"));
    if (getenv("JEV_NSEQ") && atoi(getenv("JEV_NSEQ")) < cnt) /* score only the first N sequences */
        cnt = atoi(getenv("JEV_NSEQ"));
    float *score = (float *)malloc(sizeof(float) * (size_t)cnt);
    float *lasth = (float *)malloc(sizeof(float) * (size_t)cnt * JEV_HIDDEN); /* the one-by-one last hidden states */
    double maxd = 0, mincos = 1, t_all = 0;
    size_t off = 0;
    for (int i = 0; i < cnt; i++) {
        const double t0 = now();
        if (jev_score(&m, head, toks + off, lens[i], &score[i])) {
            fprintf(stderr, "jev_score failed on sequence %d\n", i);
            return 1;
        }
        const double dt = now() - t0;
        t_all += dt;
        const float *h = m.hid + (size_t)((lens[i] - 1) % batch) * JEV_HIDDEN, *gh = ghid + (size_t)i * JEV_HIDDEN;
        memcpy(lasth + (size_t)i * JEV_HIDDEN, h, sizeof(float) * JEV_HIDDEN);
        double dot = 0, na = 0, nb = 0;
        for (int k = 0; k < JEV_HIDDEN; k++)
            dot += (double)h[k] * gh[k], na += (double)h[k] * h[k], nb += (double)gh[k] * gh[k];
        const double cosv = dot / sqrt(na * nb), d = fabs(score[i] - gscore[i]);
        maxd = d > maxd ? d : maxd;
        mincos = cosv < mincos ? cosv : mincos;
        printf("seq %2d len %5d score %8.4f golden %8.4f |d| %.4f hidden cos %.5f (%.2f s)\n", i, lens[i], score[i],
               gscore[i], d, cosv, dt);
        off += (size_t)lens[i];
    }
    if (getenv("JEV_SHARED")) { /* the same questions with the shared prefix run once (jev_score_shared) */
        size_t o2 = 0;
        const double t0 = now();
        size_t nt2 = 0;
        for (int q = 0; q + 3 <= cnt; q += 3) {
            const int n = lens[q];
            float s3[3];
            const int np = jev_shared_prefix(toks + o2, 3, n);
            if (lens[q + 1] != n || lens[q + 2] != n || jev_score_shared(&m, head, toks + o2, 3, np, n - np, s3)) {
                fprintf(stderr, "question %d: shared scoring unsupported\n", q / 3);
                return 1;
            }
            float sh[3][JEV_HIDDEN];
            for (int k = 0; k < 3; k++)
                memcpy(sh[k], m.hid + (size_t)((k + 1) * (n - np) - 1) * JEV_HIDDEN, sizeof sh[k]);
            if (getenv("JEV_SPLITREF")) /* exact reference: each candidate as prefix forward + suffix forward */
                for (int k = 0; k < 3; k++) {
                    const int *tk = toks + o2 + (size_t)k * n;
                    qw_reset(&m);
                    for (int i = 0; i < np; i += batch)
                        qw_forward_ex(&m, tk + i, np - i < batch ? np - i : batch, i, 1, -1);
                    qw_forward_ex(&m, tk + np, n - np, np, 1, -1);
                    const float *r = m.hid + (size_t)(n - np - 1) * JEV_HIDDEN;
                    double md = 0;
                    for (int i = 0; i < JEV_HIDDEN; i++)
                        md = fabs(r[i] - sh[k][i]) > md ? fabs(r[i] - sh[k][i]) : md;
                    printf("split reference seq %2d: max |hidden shared - split| = %.3g\n", q + k, md);
                }
            for (int k = 0; k < 3; k++) {
                const float *a = sh[k], *b = lasth + (size_t)(q + k) * JEV_HIDDEN;
                double dot = 0, na = 0, nb = 0;
                for (int i = 0; i < JEV_HIDDEN; i++)
                    dot += (double)a[i] * b[i], na += (double)a[i] * a[i], nb += (double)b[i] * b[i];
                printf("shared seq %2d len %5d prefix %d score %8.4f (one by one %8.4f, d %.4f) hidden cos %.6f\n",
                       q + k, n, np, s3[k], score[q + k], fabs(s3[k] - score[q + k]), dot / sqrt(na * nb));
            }
            o2 += (size_t)3 * n, nt2 += (size_t)3 * n;
        }
        printf("JEV X86 SHARED %zu candidate tokens in %.2f s, %.1f tok/s\n", nt2, now() - t0, nt2 / (now() - t0));
    }
    if (getenv("JEV_PACKED")) { /* several questions per forward (jev_score_packed) */
        float *ps = (float *)malloc(sizeof(float) * (size_t)cnt);
        long comp = 0;
        int nfw = 0;
        const double t0 = now();
        if (jev_score_packed(&m, head, toks, lens, cnt, ps, &comp, &nfw)) {
            fprintf(stderr, "jev_score_packed failed\n");
            return 1;
        }
        const double dt = now() - t0;
        for (int i = 0; i < cnt; i++)
            printf("packed seq %2d score %8.4f (one by one %8.4f, d %.4f)\n", i, ps[i], score[i],
                   fabs(ps[i] - score[i]));
        size_t nc = 0;
        for (int i = 0; i < cnt; i++)
            nc += (size_t)lens[i];
        printf("JEV X86 PACKED %zu candidate tokens, %ld computed in %d forwards, %.2f s\n", nc, comp, nfw, dt);
    }
    int same = 0, nq = cnt / 3;
    double maxp = 0;
    for (int q = 0; q < nq; q++) { /* the golden file's questions are 3-option choices */
        float p[3], gp[3];
        memcpy(p, score + 3 * q, sizeof p);
        memcpy(gp, gscore + 3 * q, sizeof gp);
        jev_probs(head, p, 3);
        jev_probs(head, gp, 3);
        int a = 0, b = 0;
        for (int k = 1; k < 3; k++)
            a = p[k] > p[a] ? k : a, b = gp[k] > gp[b] ? k : b;
        same += a == b;
        for (int k = 0; k < 3; k++)
            maxp = fabs(p[k] - gp[k]) > maxp ? fabs(p[k] - gp[k]) : maxp;
        printf("question %d: probs %.3f %.3f %.3f | golden %.3f %.3f %.3f | top %s\n", q, p[0], p[1], p[2], gp[0],
               gp[1], gp[2], a == b ? "same" : "DIFFERENT");
    }
    printf("JEV X86 seqs=%d max|dscore|=%.4f min_hidden_cos=%.5f max|dprob|=%.4f top_same=%d/%d tok/s=%.1f\n", cnt,
           maxd, mincos, maxp, same, nq, ntok / t_all);
    return 0;
}
