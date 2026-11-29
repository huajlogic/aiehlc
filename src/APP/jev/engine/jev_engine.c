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

void jev_probs(const jev_head *h, float *scores, int n) {
    float mx = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++)
        mx = scores[i] > mx ? scores[i] : mx;
    for (int i = 0; i < n; i++)
        sum += scores[i] = expf((scores[i] - mx) / h->temperature);
    for (int i = 0; i < n; i++)
        scores[i] /= sum;
}
