/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include "jev_engine.h"

#include <math.h>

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
    static int suf[4096];
    if (ns * sl > (int)(sizeof suf / sizeof suf[0]))
        return -1;
    for (int j = 0; j < ns; j++)
        for (int i = 0; i < sl; i++)
            suf[j * sl + i] = tok[(size_t)j * n + np + i];
    m->seg_n = ns, m->seg_len = sl;
    const int rc = qw_forward_ex(m, suf, ns * sl, np, 1, -1);
    m->seg_n = 0, m->seg_len = 0;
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

void jev_probs(const jev_head *h, float *scores, int n) {
    float mx = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++)
        mx = scores[i] > mx ? scores[i] : mx;
    for (int i = 0; i < n; i++)
        sum += scores[i] = expf((scores[i] - mx) / h->temperature);
    for (int i = 0; i < n; i++)
        scores[i] /= sum;
}
