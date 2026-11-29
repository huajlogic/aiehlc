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
    if (getenv("JEV_NSEQ") && atoi(getenv("JEV_NSEQ")) < cnt) /* score only the first N sequences */
        cnt = atoi(getenv("JEV_NSEQ"));
    float *score = (float *)malloc(sizeof(float) * (size_t)cnt);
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
