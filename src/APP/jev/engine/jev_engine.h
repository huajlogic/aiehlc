/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* jev_engine.h -- Open-Jev decision scoring on the qwen engine (src/APP/qwen/engine).
 * A candidate sequence is prefilled through the backbone (lm_head skipped); the last token's hidden state after
 * the final RMSNorm goes through the 4096 -> 1 head. Probabilities are a softmax of one question's candidate
 * scores divided by the temperature (Noul: softmax of [0, score] / T). */
#ifndef JEV_ENGINE_H
#define JEV_ENGINE_H
#include "qwen_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#define JEV_HIDDEN 4096

typedef struct {
    float w[JEV_HIDDEN];
    float bias;
    float temperature;
} jev_head;

/* the head score of one candidate sequence (the model's DeltaNet state is reset first); returns 0 on success */
int jev_score(qw_model *m, const jev_head *h, const int *tok, int n, float *score);

/* softmax(scores / T) over one question's n candidates, in place */
/* Score ns candidate sequences that share the first np tokens: the prefix runs once, then all the candidates'
 * suffixes (equal length sl, ns x sl <= the model's batch) in ONE segmented forward (qw_model seg_n / seg_len;
 * needs dn_chunk > 0). tok: the ns sequences back to back (each np + sl tokens). Returns 0, or -1 (unsupported:
 * score them one by one). */
int jev_score_shared(qw_model *m, const jev_head *h, const int *tok, int ns, int np, int sl, float *score);
/* Score nseq sequences (back to back in tok, lengths lens) packing several into each forward of up to the model's
 * batch: consecutive candidates of equal length that share a prefix form a question whose prefix runs once and
 * whose suffixes run as forks of it (any other sequence: a question of one); prompts of the next questions fill
 * the rest of each forward, on a second state set (qw_enable_sets). *computed (optional): tokens the model ran,
 * *forwards (optional): forwards made. Returns 0, or -1. */
int jev_score_packed(qw_model *m, const jev_head *h, const int *tok, const int *lens, int nseq, float *score,
                     long *computed, int *forwards);
/* The longest prefix all ns sequences of length n (back to back in tok) share. */
int jev_shared_prefix(const int *tok, int ns, int n);
void jev_probs(const jev_head *h, float *scores, int n);

#ifdef __cplusplus
}
#endif
#endif
