/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include "jev_engine.h"

#include <math.h>
#include <string.h>

int jev_score(qw_model *m, const jev_head *h, const int *tok, int n, float *score) {
    if (m->hidden != JEV_HIDDEN || n < 1 || n > m->max_ctx)
        return -1;
    m->no_lm = 1;
    qw_reset(m);
    const int B = m->max_batch;
    int nb = 0;
    for (int i = 0; i < n; i += B) { /* prefill in chunks; the DeltaNet state and KV cache carry over */
        nb = n - i < B ? n - i : B;
        if (qw_forward_ex(m, tok + i, nb, i, 1, -1))
            return -1;
    }
    const float *hid = m->hid + (size_t)(nb - 1) * JEV_HIDDEN; /* last token, after the final norm */
    double s = h->bias;
    for (int i = 0; i < JEV_HIDDEN; i++)
        s += (double)hid[i] * h->w[i];
    *score = (float)s;
    return 0;
}

int jev_shared_prefix(const int *tok, int ns, int n) {
    int p = 0;
    for (; p < n; p++)
        for (int j = 1; j < ns; j++)
            if (tok[(size_t)j * n + p] != tok[p])
                return p;
    return p;
}

int jev_score_shared(qw_model *m, const jev_head *h, const int *tok, int ns, int np, int sl, float *score) {
    const int B = m->max_batch, n = np + sl;
    if (m->hidden != JEV_HIDDEN || ns < 1 || sl < 1 || ns * sl > B || np + ns * sl > m->max_ctx || m->dn_chunk <= 0)
        return -1;
    m->no_lm = 1;
    qw_reset(m);
    for (int i = 0; i < np; i += B) /* the shared prefix, once */
        if (qw_forward_ex(m, tok + i, np - i < B ? np - i : B, i, 1, -1))
            return -1;
    static int sufs[2][4096]; /* per model running at the same time (part_base 0 / 8) */
    int *suf = sufs[(m->part_base / 8) & 1];
    if (ns * sl > 4096)
        return -1;
    for (int j = 0; j < ns; j++)
        for (int i = 0; i < sl; i++)
            suf[j * sl + i] = tok[(size_t)j * n + np + i];
    m->nsegs = ns;
    for (int j = 0; j < ns; j++)
        m->segs[j] = (qw_seg){0, np, sl, 1};
    const int rc = qw_forward_ex(m, suf, ns * sl, np, 1, -1);
    m->nsegs = 0;
    if (rc)
        return -1;
    for (int j = 0; j < ns; j++) {
        const float *hid = m->hid + (size_t)((j + 1) * sl - 1) * JEV_HIDDEN;
        double s = h->bias;
        for (int i = 0; i < JEV_HIDDEN; i++)
            s += (double)hid[i] * h->w[i];
        score[j] = (float)s;
    }
    return 0; /* the segmented forward left no usable state: the next score resets it */
}

#define JEV_MAXQ 64
int jev_score_packed(qw_model *m, const jev_head *h, const int *tok, const int *lens, int nseq, float *score,
                     long *computed, int *forwards) {
    struct q {                                      /* a question: ns candidates of length n sharing np tokens */
        int first, ns, n, np, sl, set, done, phase; /* phase 0 waiting, 1 prompt, 2 forks pending, 3 scored */
        size_t off;
    } qs[JEV_MAXQ];
    int nq = 0;
    size_t off = 0;
    for (int i = 0; i < nseq;) {
        int ns = 1, n = lens[i];
        if (i + 3 <= nseq && lens[i + 1] == n && lens[i + 2] == n && jev_shared_prefix(tok + off, 3, n) > 0)
            ns = 3;
        if (nq >= JEV_MAXQ || n < 2)
            return -1;
        struct q *Q = &qs[nq++];
        Q->first = i, Q->ns = ns, Q->n = n, Q->off = off;
        Q->np = ns > 1 ? jev_shared_prefix(tok + off, ns, n) : n - 1;
        if (Q->np >= n)
            Q->np = n - 1;
        Q->sl = n - Q->np, Q->set = -1, Q->done = 0, Q->phase = 0;
        if (Q->ns * Q->sl > m->max_batch || n > m->max_ctx)
            return -1;
        off += (size_t)ns * n, i += ns;
    }
    if (m->hidden != JEV_HIDDEN || m->dn_chunk <= 0 || qw_enable_sets(m))
        return -1;
    m->no_lm = 1;
    const int B = m->max_batch, NSET = 2;
    int set_busy[2] = {0, 0}, nfw = 0;
    long comp = 0;
    static int bufs[2][4096]; /* per model running at the same time (part_base 0 / 8) */
    int *buf = bufs[(m->part_base / 8) & 1];
    if (B > 4096)
        return -1;
    for (;;) {
        int budget = B, nt = 0, ng = 0, fork_q[QW_MAX_SEGS], nfork = 0;
        qw_seg sg[QW_MAX_SEGS];
        for (int k = 0; k < nq; k++) { /* 1. finished prompts: their candidates' suffixes, as forks */
            struct q *Q = &qs[k];
            if (Q->phase != 2 || Q->ns * Q->sl > budget || ng + Q->ns > QW_MAX_SEGS)
                continue;
            for (int j = 0; j < Q->ns; j++) {
                sg[ng++] = (qw_seg){Q->set, Q->np, Q->sl, 1};
                memcpy(buf + nt, tok + Q->off + (size_t)j * Q->n + Q->np, sizeof(int) * Q->sl);
                nt += Q->sl;
            }
            budget -= Q->ns * Q->sl, fork_q[nfork++] = k;
        }
        for (int k = 0; k < nq && budget > 0 && ng < QW_MAX_SEGS; k++) { /* 2. prompts in progress, 3. new ones */
            struct q *Q = &qs[k];
            if (Q->phase == 0) {
                int s = 0;
                while (s < NSET && set_busy[s])
                    s++;
                if (s == NSET)
                    continue;
                set_busy[s] = 1, Q->set = s, Q->phase = 1;
                qw_reset_set(m, s);
            }
            if (Q->phase != 1)
                continue;
            const int len = Q->np - Q->done < budget ? Q->np - Q->done : budget;
            sg[ng++] = (qw_seg){Q->set, Q->done, len, 0};
            memcpy(buf + nt, tok + Q->off + Q->done, sizeof(int) * len);
            nt += len, budget -= len, Q->done += len;
            if (Q->done == Q->np)
                Q->phase = 2;
        }
        if (ng == 0)
            break;
        m->nsegs = ng;
        memcpy(m->segs, sg, sizeof(qw_seg) * (size_t)ng);
        const int rc = qw_forward_ex(m, buf, nt, 0, 1, -1);
        m->nsegs = 0;
        if (rc)
            return -1;
        nfw++, comp += nt;
        for (int f = 0, g = 0; f < nfork; f++) { /* the forks lead the forward: score their last tokens */
            struct q *Q = &qs[fork_q[f]];
            for (int j = 0; j < Q->ns; j++, g++) {
                const float *hid = m->hid + (size_t)(m->fs_t0[g] + Q->sl - 1) * JEV_HIDDEN;
                double s = h->bias;
                for (int i = 0; i < JEV_HIDDEN; i++)
                    s += (double)hid[i] * h->w[i];
                score[Q->first + j] = (float)s;
            }
            Q->phase = 3, set_busy[Q->set] = 0;
        }
    }
    for (int k = 0; k < nq; k++)
        if (qs[k].phase != 3)
            return -1;
    if (computed)
        *computed = comp;
    if (forwards)
        *forwards = nfw;
    return 0;
}

void jev_probs(const jev_head *h, float *scores, int n) {
    float mx = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++)
        mx = scores[i] > mx ? scores[i] : mx;
    for (int i = 0; i < n; i++)
        sum += scores[i] = expf((scores[i] - mx) / h->temperature);
    for (int i = 0; i < n; i++)
        scores[i] /= sum;
}
