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
void jev_probs(const jev_head *h, float *scores, int n);

#ifdef __cplusplus
}
#endif
#endif
