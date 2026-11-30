/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* Qwen3.5 text decoder: see qwen_engine.h. Follows transformers' modeling_qwen3_5.py (text part):
 *   RMSNorm x * rsqrt(mean x^2 + eps) * (1 + w); the DeltaNet's gated norm uses w (no 1 +)
 *   linear attention: conv1d (k 4) + SiLU on qkv, l2norm(q, k), q / sqrt(dk), g = -exp(A_log) softplus(a + dt_bias),
 *     beta = sigmoid(b), S = S e^g; S += k (beta (v - S^T k))^T; o = S^T q; o = norm(o) silu(z)
 *   full attention: q / gate interleaved per head, q_norm / k_norm, partial RoPE (first rope_frac of the head,
 *     rotate-half), GQA, softmax(q k^T / sqrt(d)) v, times sigmoid(gate)
 *   MLP: down(silu(gate) * up) */
#include "qwen_engine.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __aarch64__
#include <arm_neon.h>
#endif
#define FA_PARTS 8 /* full-attention scratch sets per model (fa_scr); fa_rows has 16, see part_base */
#define FA_Q 16    /* queries per attention GEMM block */

float qw_bf16(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

float qw_f16(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, f = h & 0x3FF, u;
    if (e == 0) {
        if (!f)
            u = s;
        else { /* subnormal */
            e = 127 - 15 + 1;
            while (!(f & 0x400))
                f <<= 1, e--;
            u = s | (e << 23) | ((f & 0x3FF) << 13);
        }
    } else if (e == 31)
        u = s | 0x7F800000 | (f << 13);
    else
        u = s | ((e + 127 - 15) << 23) | (f << 13);
    float r;
    memcpy(&r, &u, 4);
    return r;
}

/* A launch's chunk order: natural chunk (row block x 4 + k chunk) -> its position, as the qwen_gemv plan arranged
 * it (the blob's q4g64.order, from the compiler's aiehlc_plan_arrange). Set by qw_open_seg. */
static const int32_t *g_q4_order;

#define PROF_T0(m) double pt0_ = (m)->now ? (m)->now() : 0
#define PROF_RE(m) pt0_ = (m)->now ? (m)->now() : 0
#define PROF_ADD(m, k)                                                                                                 \
    do {                                                                                                               \
        if ((m)->now)                                                                                                  \
            (m)->prof[k] += (m)->now() - pt0_;                                                                         \
    } while (0)

/* ---- the blob ---- */
static const qw_model *g_bind; /* the model being bound: its segment table */

static int find(const void *blob, size_t size, const char *name, qw_mat *out) {
    (void)size;
    const qw_model *m = g_bind;
    const struct qw_header *h = (const struct qw_header *)blob;
    const struct qw_tensor_ent *e = (const struct qw_tensor_ent *)((const uint8_t *)blob + h->table_off);
    for (uint32_t i = 0; i < h->n_tensors; i++)
        if (!strncmp(e[i].name, name, sizeof(e[i].name))) {
            const size_t sg = (size_t)(e[i].offset / m->seg_bytes), in = (size_t)(e[i].offset % m->seg_bytes);
            if (sg >= (size_t)m->nseg || in + e[i].bytes > m->seg_bytes)
                return -1;
            out->name = e[i].name, out->type = (int)e[i].type, out->rows = (int)e[i].rows, out->cols = (int)e[i].cols;
            out->prow = e[i].reserved ? (int)e[i].reserved : out->rows;
            out->data = m->seg[sg] + in;
            return 0;
        }
    return -1;
}

#define NEED(nm, dst)                                                                                                  \
    do {                                                                                                               \
        if (find(blob, size, (nm), (dst))) {                                                                           \
            snprintf(err, errn, "tensor %s missing", (nm));                                                            \
            return -1;                                                                                                 \
        }                                                                                                              \
    } while (0)

static int bind_layers(qw_model *m, const void *blob, size_t size, uint64_t full_mask, char *err, size_t errn) {
    char nm[64];
    m->n_full = m->n_la = 0;
    for (int i = 0; i < m->layers; i++) {
        qw_layer *L = &m->layer[i];
        L->full = (int)((full_mask >> i) & 1);
        m->slot[i] = L->full ? m->n_full++ : m->n_la++;
#define LN(sfx, dst) (snprintf(nm, sizeof nm, "l%d." sfx, i), find(blob, size, nm, (dst)))
        if (LN("in_norm", &L->in_norm) || LN("post_norm", &L->post_norm) || LN("mlp.gu", &L->mlp_gu) ||
            LN("mlp.down", &L->mlp_down))
            goto missing;
        if (L->full) {
            if (LN("fa.qkv", &L->qkv) || LN("fa.q_norm", &L->q_norm) || LN("fa.k_norm", &L->k_norm) ||
                LN("fa.o", &L->o))
                goto missing;
        } else if (LN("la.qkvz", &L->qkvz) || LN("la.ab", &L->ab) || LN("la.conv", &L->conv) ||
                   LN("la.A_log", &L->A_log) || LN("la.dt_bias", &L->dt_bias) || LN("la.norm", &L->la_norm) ||
                   LN("la.out", &L->la_out))
            goto missing;
#undef LN
    }
    return 0;
missing:
    snprintf(err, errn, "layer tensor %s missing", nm);
    return -1;
}

int qw_open(qw_model *m, const void *blob, size_t size, int max_ctx, int max_batch, char *err, size_t errn) {
    const struct qw_header *h = (const struct qw_header *)blob;
    if (size < sizeof *h || h->magic != QW_MAGIC) {
        snprintf(err, errn, "not a qwen blob");
        return -1;
    }
    const size_t sb = (size_t)h->ints[QWC_SEG_MB] << 20;
    const void *seg[QW_MAX_SEG];
    int n = 0;
    for (size_t o = 0; o < size && n < QW_MAX_SEG; o += sb)
        seg[n++] = (const uint8_t *)blob + o;
    return qw_open_seg(m, seg, n, max_ctx, max_batch, err, errn);
}

int qw_open_seg(qw_model *m, const void *const *segs, int nseg, int max_ctx, int max_batch, char *err, size_t errn) {
    const struct qw_header *h = (const struct qw_header *)segs[0];
    const void *blob = segs[0];
    memset(m, 0, sizeof *m);
    if (h->magic != QW_MAGIC || h->version != QW_VERSION || nseg < 1 || nseg > QW_MAX_SEG) {
        snprintf(err, errn, "not a qwen blob v%d (magic %08x version %u)", QW_VERSION, h->magic, h->version);
        return -1;
    }
    if ((int)(h->slice_k ? h->slice_k : 4096) != QW_SLICE_K) {
        snprintf(err, errn,
                 "the blob's K slices are %u wide, this build's are %d (QW_SLICE_K = the model's hidden size)",
                 h->slice_k ? h->slice_k : 4096, QW_SLICE_K);
        return -1;
    }
    m->nseg = nseg, m->seg_bytes = (size_t)h->ints[QWC_SEG_MB] << 20;
    for (int i = 0; i < nseg; i++)
        m->seg[i] = (const uint8_t *)segs[i];
    g_bind = m;
    const size_t size = 0; /* find() checks segment bounds */
    int32_t c[16];
    memcpy(c, (const uint8_t *)blob + offsetof(struct qw_header, ints), sizeof c);
    m->layers = c[QWC_LAYERS], m->hidden = c[QWC_HIDDEN], m->ffn = c[QWC_FFN], m->heads = c[QWC_HEADS];
    m->kv_heads = c[QWC_KV_HEADS], m->head_dim = c[QWC_HEAD_DIM], m->vocab = c[QWC_VOCAB];
    m->la_kh = c[QWC_LA_K_HEADS], m->la_vh = c[QWC_LA_V_HEADS], m->la_kd = c[QWC_LA_K_DIM], m->la_vd = c[QWC_LA_V_DIM];
    m->conv_k = c[QWC_CONV_K], m->mtp = c[QWC_MTP];
    m->eps = h->flts[QWF_EPS], m->theta = h->flts[QWF_THETA], m->rope_frac = h->flts[QWF_ROPE_FRAC];
    uint64_t full_mask = (uint32_t)c[QWC_FULL_MASK_LO] | ((uint64_t)(uint32_t)c[QWC_FULL_MASK_HI] << 32);
    NEED("embed", &m->embed);
    NEED("final_norm", &m->final_norm);
    NEED("lm_head", &m->lm_head);
    {
        qw_mat pm;
        m->lm_perm = find(blob, size, "lm_perm", &pm) ? NULL : (const int32_t *)pm.data;
        qw_mat om;
        if (find(blob, size, "q4g64.order", &om) || om.rows != QW_LAUNCH_CHUNKS) {
            snprintf(err, errn, "the blob has no q4g64.order (%d entries): rebuild it with qwen_convert.py",
                     QW_LAUNCH_CHUNKS);
            return -1;
        }
        g_q4_order = (const int32_t *)om.data;
    }
    if (m->mtp) {
        qw_layer *L = &m->mtp_layer;
        L->full = 1;
        NEED("mtp.fc", &m->mtp_fc);
        NEED("mtp.pre_fc_norm_embedding", &m->mtp_norm_e);
        NEED("mtp.pre_fc_norm_hidden", &m->mtp_norm_h);
        NEED("mtp.norm", &m->mtp_norm);
        NEED("mtp.in_norm", &L->in_norm);
        NEED("mtp.post_norm", &L->post_norm);
        NEED("mtp.fa.qkv", &L->qkv);
        NEED("mtp.fa.q_norm", &L->q_norm);
        NEED("mtp.fa.k_norm", &L->k_norm);
        NEED("mtp.fa.o", &L->o);
        NEED("mtp.mlp.gu", &L->mlp_gu);
        NEED("mtp.mlp.down", &L->mlp_down);
    }
    m->layer = (qw_layer *)calloc((size_t)m->layers, sizeof(qw_layer));
    m->slot = (int *)calloc((size_t)m->layers, sizeof(int));
    if (!m->layer || !m->slot || bind_layers(m, blob, size, full_mask, err, errn))
        return -1;
    m->max_ctx = max_ctx, m->max_batch = max_batch;
    const size_t kvd = (size_t)m->kv_heads * m->head_dim,
                 convc = (size_t)2 * m->la_kh * m->la_kd + (size_t)m->la_vh * m->la_vd;
    m->kcache = (float *)calloc((size_t)m->n_full * max_ctx * kvd, sizeof(float));
    m->vcache = (float *)calloc((size_t)m->n_full * max_ctx * kvd, sizeof(float));
    m->la_state = (qw_state_t *)calloc((size_t)2 * m->n_la * m->la_vh * m->la_kd * m->la_vd, sizeof(qw_state_t));
    m->la_cur = (unsigned char *)calloc((size_t)m->n_la + 1, 1);
    m->la_sigma = (float *)malloc(sizeof(float) * 2 * (size_t)m->n_la * m->la_vh + 4);
    for (size_t i = 0; i < 2 * (size_t)m->n_la * m->la_vh; i++)
        m->la_sigma[i] = 1.0f;
    m->conv_state = (float *)calloc((size_t)m->n_la * convc * (m->conv_k - 1), sizeof(float));
    /* widest activation: the fused MLP gate + up (2 x ffn) or the linear attention qkvz */
    size_t wide = (size_t)2 * m->ffn;
    size_t qkvz = convc + (size_t)m->la_vh * m->la_vd, qkv = (size_t)m->heads * m->head_dim * 2 + 2 * kvd;
    if (qkvz > wide)
        wide = qkvz;
    if (qkv > wide)
        wide = qkv;
    m->x = (float *)calloc((size_t)max_batch * m->hidden, sizeof(float));
    m->xn = (float *)calloc((size_t)max_batch * m->hidden, sizeof(float));
    m->buf0 = (float *)calloc((size_t)max_batch * wide, sizeof(float));
    m->buf1 = (float *)calloc((size_t)max_batch * wide, sizeof(float));
    m->buf2 = (float *)calloc((size_t)max_batch * m->hidden, sizeof(float));
    m->logits = (float *)calloc((size_t)QW_MAX_LOG * m->vocab, sizeof(float));
    m->hid = (float *)calloc((size_t)max_batch * m->hidden, sizeof(float));
    m->hid_pre = (float *)calloc((size_t)max_batch * m->hidden, sizeof(float));
    m->conv_ckpt = (float *)calloc((size_t)m->n_la * convc * (m->conv_k - 1), sizeof(float));
    {
        const int rot = (int)(m->head_dim * m->rope_frac), G = m->kv_heads ? m->heads / m->kv_heads : 1;
        const size_t a = (size_t)max_batch * (rot / 2 > 0 ? rot / 2 : 1);
        m->fa_cs = (float *)malloc(a * sizeof(float)), m->fa_sn = (float *)malloc(a * sizeof(float));
        const size_t g1 = (size_t)FA_PARTS * (2 * (size_t)FA_Q * max_ctx + 2 * (size_t)FA_Q * m->head_dim),
                     g2 = (size_t)FA_PARTS * G * max_ctx;
        m->fa_scap = g1 > g2 ? g1 : g2;
        m->fa_scr = (float *)malloc(m->fa_scap * sizeof(float));
    }
    m->tok_seg = (int *)calloc((size_t)max_batch, sizeof(int));
    m->tok_pos = (int *)calloc((size_t)max_batch, sizeof(int));
    m->tok_row = (int *)calloc((size_t)max_batch, sizeof(int));
    m->nsets = 1;
    m->ckpt_t = -1;
    {
        const size_t rs = (size_t)m->n_la * QW_MAX_SPEC, keyd = (size_t)m->la_kh * m->la_kd;
        m->rec_k = (float *)calloc(rs * keyd, sizeof(float));
        m->rec_kv = (float *)calloc(rs * m->la_vh * m->la_vd, sizeof(float));
        m->rec_sig = (float *)calloc(rs * m->la_vh, sizeof(float));
        m->rec_keep = (float *)calloc(rs * m->la_vh, sizeof(float));
        m->rec_in = (float *)calloc(rs * convc, sizeof(float));
        m->spec_k = 1;
        m->dn_conv = (float *)calloc((size_t)max_batch * convc, sizeof(float));
        m->dn_q = (float *)calloc((size_t)max_batch * keyd, sizeof(float));
        m->dn_k = (float *)calloc((size_t)max_batch * keyd, sizeof(float));
        if (!m->dn_conv || !m->dn_q || !m->dn_k) {
            snprintf(err, errn, "out of memory for the DeltaNet scratch");
            return -1;
        }
        if (!m->rec_k || !m->rec_kv || !m->rec_sig || !m->rec_keep || !m->rec_in) {
            snprintf(err, errn, "out of memory for the speculative-step records");
            return -1;
        }
    }
    if (m->mtp) {
        m->mtp_k = (float *)calloc((size_t)max_ctx * kvd, sizeof(float));
        m->mtp_v = (float *)calloc((size_t)max_ctx * kvd, sizeof(float));
        m->mlogits = (float *)calloc((size_t)m->vocab, sizeof(float));
        if (!m->mtp_k || !m->mtp_v || !m->mlogits)
            m->mtp = 0;
    }
    if (!m->kcache || !m->vcache || !m->la_state || !m->conv_state || !m->x || !m->xn || !m->buf0 || !m->buf1 ||
        !m->buf2 || !m->logits || !m->hid || !m->hid_pre || !m->la_cur || !m->conv_ckpt) {
        snprintf(err, errn, "out of memory for the model state");
        return -1;
    }
    m->matmul = qw_matmul_cpu;
    return 0;
}

void qw_close(qw_model *m) {
    free(m->layer), free(m->slot), free(m->kcache), free(m->vcache), free(m->la_state), free(m->conv_state);
    free(m->x), free(m->xn), free(m->buf0), free(m->buf1), free(m->buf2), free(m->logits);
    free(m->hid), free(m->hid_pre), free(m->la_cur), free(m->la_sigma), free(m->conv_ckpt), free(m->fa_cs),
        free(m->fa_sn), free(m->fa_scr), free(m->tok_seg), free(m->tok_pos), free(m->tok_row), free(m->la_state_x),
        free(m->la_sigma_x), free(m->conv_state_x), free(m->kcache_x), free(m->vcache_x), free(m->mtp_k),
        free(m->mtp_v), free(m->mlogits);
    free(m->rec_k), free(m->rec_kv), free(m->rec_sig), free(m->rec_keep), free(m->rec_in);
    free(m->dn_conv), free(m->dn_q), free(m->dn_k);
    memset(m, 0, sizeof *m);
}

void qw_reset(qw_model *m) {
    const size_t convc = (size_t)2 * m->la_kh * m->la_kd + (size_t)m->la_vh * m->la_vd;
    memset(m->la_state, 0, (size_t)2 * m->n_la * m->la_vh * m->la_kd * m->la_vd * sizeof(qw_state_t));
    memset(m->la_cur, 0, (size_t)m->n_la);
    for (size_t i = 0; i < 2 * (size_t)m->n_la * m->la_vh; i++)
        m->la_sigma[i] = 1.0f;
    memset(m->conv_state, 0, (size_t)m->n_la * convc * (m->conv_k - 1) * sizeof(float));
}

int qw_enable_sets(qw_model *m) {
    if (m->nsets >= 2)
        return 0;
    const size_t convc = (size_t)2 * m->la_kh * m->la_kd + (size_t)m->la_vh * m->la_vd,
                 kvd = (size_t)m->kv_heads * m->head_dim;
    m->la_state_x = (qw_state_t *)calloc((size_t)m->n_la * m->la_vh * m->la_kd * m->la_vd, sizeof(qw_state_t));
    m->la_sigma_x = (float *)malloc(sizeof(float) * (size_t)m->n_la * m->la_vh + 4);
    m->conv_state_x = (float *)calloc((size_t)m->n_la * convc * (m->conv_k - 1), sizeof(float));
    m->kcache_x = (float *)calloc((size_t)m->n_full * m->max_ctx * kvd, sizeof(float));
    m->vcache_x = (float *)calloc((size_t)m->n_full * m->max_ctx * kvd, sizeof(float));
    if (!m->la_state_x || !m->la_sigma_x || !m->conv_state_x || !m->kcache_x || !m->vcache_x)
        return -1;
    m->nsets = 2;
    qw_reset_set(m, 1);
    return 0;
}

void qw_reset_set(qw_model *m, int set) {
    if (set == 0) {
        qw_reset(m);
        return;
    }
    const size_t convc = (size_t)2 * m->la_kh * m->la_kd + (size_t)m->la_vh * m->la_vd;
    memset(m->la_state_x, 0, (size_t)m->n_la * m->la_vh * m->la_kd * m->la_vd * sizeof(qw_state_t));
    for (size_t i = 0; i < (size_t)m->n_la * m->la_vh; i++)
        m->la_sigma_x[i] = 1.0f;
    memset(m->conv_state_x, 0, (size_t)m->n_la * convc * (m->conv_k - 1) * sizeof(float));
}

/* a state set's arrays for layer li (set 0: the model's live bank) */
static qw_state_t *set_S(const qw_model *m, int set, int li) {
    const size_t ssz = (size_t)m->la_vh * m->la_kd * m->la_vd, bank = (size_t)m->n_la * ssz;
    const int sl = m->slot[li];
    return set ? m->la_state_x + (size_t)sl * ssz : m->la_state + m->la_cur[sl] * bank + (size_t)sl * ssz;
}
static float *set_G(const qw_model *m, int set, int li) {
    const size_t gbank = (size_t)m->n_la * m->la_vh;
    const int sl = m->slot[li];
    return set ? m->la_sigma_x + (size_t)sl * m->la_vh : m->la_sigma + m->la_cur[sl] * gbank + (size_t)sl * m->la_vh;
}
static float *set_conv(const qw_model *m, int set, int li) {
    const size_t convc = (size_t)2 * m->la_kh * m->la_kd + (size_t)m->la_vh * m->la_vd;
    return (set ? m->conv_state_x : m->conv_state) + (size_t)m->slot[li] * convc * (m->conv_k - 1);
}
static float *set_kv(const qw_model *m, int set, int li, int v) {
    const size_t off = (size_t)m->slot[li] * m->max_ctx * m->kv_heads * m->head_dim;
    return (v ? (set ? m->vcache_x : m->vcache) : (set ? m->kcache_x : m->kcache)) + off;
}

/* ---- CPU W4A8 matmul ---- */
#ifdef QW_W8A8C /* the prefill study: activations int8 per QW_XC (a K chunk), not per 64 */
#ifndef QW_XC
#define QW_XC 1024
#endif
#define QW_AG QW_XC
#else
#define QW_AG QW_G
#endif
static void quant_act(const float *x, int K, int8_t *q, float *s) {
    for (int g = 0; g < K / QW_AG; g++) {
        float a = 0;
        for (int k = 0; k < QW_AG; k++) {
            float v = fabsf(x[g * QW_AG + k]);
            a = v > a ? v : a;
        }
        float sc = a / 127.0f, inv = a > 0 ? 127.0f / a : 0;
        s[g] = sc;
        for (int k = 0; k < QW_AG; k++) {
            float v = x[g * QW_AG + k] * inv;
            q[g * QW_AG + k] = (int8_t)(v >= 0 ? (int)(v + 0.5f) : -(int)(-v + 0.5f));
        }
    }
}

/* the chunk holding group g of row block rb in a Q4G64 matrix: K slices slice-major, each slice's 4096-row
 * launches contiguous, a launch's 1024 chunks in the plan's order (g_q4_order) */
static const uint8_t *q4_chunk(const qw_mat *w, int rb, int g) {
    const int gs = QW_SLICE_K / QW_G, L = w->prow / 4096, s = g / gs, kc = (g % gs) / QW_CHUNK_G;
    const int l = rb / 256, rbl = rb % 256;
    if (g_q4_order[0] < 0) { /* a blob arranged with DDR zones: its chunks are not contiguous */
        fprintf(stderr, "qwen: this blob's Q4G64 launches are page-interleaved (DDR zones): only the AIE reads them\n");
        abort();
    }
    return w->data + (((size_t)s * L + l) * QW_LAUNCH_CHUNKS + g_q4_order[rbl * QW_SLICE_CH + kc]) * QW_CHUNK_BYTES;
}

#ifdef QW_EPI_BF16
static float qw_bf16_rne(float f) { /* round to bf16, nearest even */
    uint32_t u;
    memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}
static int32_t qw_div4_rne(int32_t d) { /* d / 4 rounded to nearest even (the AIE's srs with conv_even) */
    int32_t q = d >> 2;
    const int32_t r = d & 3;
    if (r > 2 || (r == 2 && (q & 1)))
        q++;
    return q;
}
#endif
static void matmul_rows(const qw_mat *w, const int8_t *xq, const float *xs, int n, float *y, int rb0, int rb1) {
    const int K = w->cols, G = K / QW_G, R = w->rows;
    for (int rb = rb0; rb < rb1; rb++) {
        float acc[16 * 64];
        memset(acc, 0, sizeof(float) * 16 * (size_t)n);
        for (int g = 0; g < G; g++) {
            const uint8_t *ch = q4_chunk(w, rb, g), *blk = ch + (g % QW_CHUNK_G) * QW_GROUP_TILES;
            const uint8_t *sp = ch + QW_CHUNK_G * QW_GROUP_TILES + (g % QW_CHUNK_G) * QW_GROUP_SCALES;
            float ws[16];
            for (int r = 0; r < 16; r++)
                ws[r] = qw_bf16((uint16_t)(sp[2 * r] | sp[2 * r + 1] << 8));
            int8_t wt[64][16]; /* [k][n] */
            for (int t = 0; t < 4; t++)
                for (int e = 0; e < 256; e++) {
                    int b = blk[t * 128 + e / 2], v = (e & 1) ? (b >> 4) : (b & 15);
                    wt[t * 16 + e / 16][e % 16] = (int8_t)(v >= 8 ? v - 16 : v);
                }
            for (int i = 0; i < n; i++) {
                const int8_t *xi = xq + (size_t)i * K + g * QW_G;
                int32_t d[16] = {0};
                for (int k = 0; k < 64; k++)
                    for (int r = 0; r < 16; r++)
                        d[r] += wt[k][r] * xi[k];
                const float sx = xs[(size_t)i * G + g];
#ifdef QW_EPI_BF16 /* the prefill kernel's epilogue (src/APP/jev/aie/jev_prefill_kernel.cc JP_EPI_BF16): the dot       \
                    * rounded to /4 then to bf16, the scale w_s x bf16(x_s) to bf16, the product accumulated in fp32   \
                    */
                for (int r = 0; r < 16; r++)
                    acc[i * 16 + r] +=
                        qw_bf16_rne((float)qw_div4_rne(d[r]) * 4.0f) * qw_bf16_rne(ws[r] * qw_bf16_rne(sx));
#else
                for (int r = 0; r < 16; r++)
                    acc[i * 16 + r] += (float)d[r] * (ws[r] * sx);
#endif
            }
        }
        const int nr = R - rb * 16 < 16 ? R - rb * 16 : 16; /* the last real block may be part padding */
        for (int i = 0; i < n; i++)
            memcpy(y + (size_t)i * R + rb * 16, acc + i * 16, (size_t)nr * sizeof(float));
    }
}

#ifdef QW_W8A8C
/* The prefill study: per K chunk of QW_XC, a row's int4 groups re-quantized to int8 with ONE scale (the chunk's
 * largest group scale x 8 / 127), x int8 per chunk, the dot in int32 over the chunk, one fp32 scale per chunk --
 * what an AIE core would do with mmul<8,8,8,int8,int8> after converting each arriving weight chunk once. */
static void matmul_rows_w8(const qw_mat *w, const int8_t *xq, const float *xs, int n, float *y, int rb0, int rb1) {
    const int K = w->cols, R = w->rows, GC = QW_XC / QW_G;
    for (int rb = rb0; rb < rb1; rb++) {
        float acc[16 * 64];
        memset(acc, 0, sizeof(float) * 16 * (size_t)n);
        for (int c = 0; c < K / QW_XC; c++) {
            float ws[64][16], smax[16] = {0};
            static __thread int8_t w8[QW_XC][16];
            for (int gg = 0; gg < GC; gg++) {
                const int g = c * GC + gg;
                const uint8_t *ch = q4_chunk(w, rb, g);
                const uint8_t *sp = ch + QW_CHUNK_G * QW_GROUP_TILES + (g % QW_CHUNK_G) * QW_GROUP_SCALES;
                for (int r = 0; r < 16; r++) {
                    ws[gg][r] = qw_bf16((uint16_t)(sp[2 * r] | sp[2 * r + 1] << 8));
                    smax[r] = fabsf(ws[gg][r]) > smax[r] ? fabsf(ws[gg][r]) : smax[r];
                }
            }
#ifdef QW_W8_POW2 /* the AIE kernel's form (jev_prefill_kernel.cc JP_W8): row scale 2^ceil(log2 max), factor 16:       \
                   * w8 = rne(q4 x rne(s x 2^(11-p)) / 128), effective weight w8 x 2^(p-4) */
            for (int r = 0; r < 16; r++) {
                int e;
                const float fr = frexpf(smax[r], &e); /* smax = fr 2^e, fr in [0.5, 1) */
                smax[r] =
                    ldexpf(1.0f, fr == 0.5f ? e - 1 : e) * 127.0f / 128.0f; /* P x 127/128: the code below x 8/127 */
            }
#endif
            for (int gg = 0; gg < GC; gg++) {
                const int g = c * GC + gg;
                const uint8_t *ch = q4_chunk(w, rb, g), *blk = ch + (g % QW_CHUNK_G) * QW_GROUP_TILES;
                for (int t = 0; t < 4; t++)
                    for (int e = 0; e < 256; e++) {
                        int b = blk[t * 128 + e / 2], v = (e & 1) ? (b >> 4) : (b & 15);
                        const int r = e % 16;
#ifdef QW_W8_POW2
                        const float P = smax[r] * 128.0f / 127.0f, Fq = rintf(ws[gg][r] / P * 2048.0f);
                        const int pr = (v >= 8 ? v - 16 : v) * (int)Fq, q0 = pr >> 7, rm = pr & 127;
                        const int q = q0 + (rm > 64 || (rm == 64 && (q0 & 1)));
#else
                        const float f =
                            (float)(v >= 8 ? v - 16 : v) * (smax[r] > 0 ? ws[gg][r] / smax[r] : 0) * 127.0f / 8.0f;
                        const int q = (int)lrintf(f);
#endif
                        w8[gg * 64 + t * 16 + e / 16][r] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
                    }
            }
            for (int i = 0; i < n; i++) {
                const int8_t *xi = xq + (size_t)i * K + c * QW_XC;
                int32_t d[16] = {0};
                for (int k = 0; k < QW_XC; k++)
                    for (int r = 0; r < 16; r++)
                        d[r] += w8[k][r] * xi[k];
                const float sx = xs[(size_t)i * (K / QW_XC) + c];
                for (int r = 0; r < 16; r++)
                    acc[i * 16 + r] += (float)d[r] * (smax[r] * 8.0f / 127.0f * sx);
            }
        }
        const int nr = R - rb * 16 < 16 ? R - rb * 16 : 16;
        for (int i = 0; i < n; i++)
            memcpy(y + (size_t)i * R + rb * 16, acc + i * 16, (size_t)nr * sizeof(float));
    }
}
#define matmul_rows matmul_rows_w8
#endif

/* rows r0 .. r1 - 1 of y = W x for a small f32 matrix */
static void f32_rows(const qw_mat *w, const float *x, int n, float *y, int r0, int r1) {
    const int K = w->cols;
    const float *W = (const float *)w->data;
    for (int i = 0; i < n; i++)
        for (int r = r0; r < r1; r++) {
            const float *wr = W + (size_t)r * K, *xi = x + (size_t)i * K;
            float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int k = 0;
            for (; k + 8 <= K; k += 8)
                for (int j = 0; j < 8; j++)
                    a[j] += wr[k + j] * xi[k + j];
            for (; k < K; k++)
                a[0] += wr[k] * xi[k];
            y[(size_t)i * w->rows + r] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        }
}

/* f32_rows for tokens [i0, i1) and all rows, 4 tokens x 4 rows per register tile (each W / x vector loaded once
 * for 4 dot products; a row-at-a-time dot re-read the 1 MB a / b matrix for every token) */
static void f32_tok(const qw_mat *w, const float *x, float *y, int i0, int i1) {
    const int K = w->cols, R = w->rows;
    const float *W = (const float *)w->data;
    (void)W;
    int i = i0;
#ifdef __aarch64__
    if (K % 4 == 0 && R % 4 == 0)
        for (; i + 4 <= i1; i += 4)
            for (int r = 0; r < R; r += 4) {
                float32x4_t acc[4][4];
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        acc[a][b] = vdupq_n_f32(0);
                const float *xr[4] = {x + (size_t)i * K, x + (size_t)(i + 1) * K, x + (size_t)(i + 2) * K,
                                      x + (size_t)(i + 3) * K};
                const float *wr[4] = {W + (size_t)r * K, W + (size_t)(r + 1) * K, W + (size_t)(r + 2) * K,
                                      W + (size_t)(r + 3) * K};
                for (int k = 0; k < K; k += 4) {
                    const float32x4_t w0 = vld1q_f32(wr[0] + k), w1 = vld1q_f32(wr[1] + k), w2 = vld1q_f32(wr[2] + k),
                                      w3 = vld1q_f32(wr[3] + k);
                    for (int a = 0; a < 4; a++) {
                        const float32x4_t xv = vld1q_f32(xr[a] + k);
                        acc[a][0] = vfmaq_f32(acc[a][0], w0, xv), acc[a][1] = vfmaq_f32(acc[a][1], w1, xv);
                        acc[a][2] = vfmaq_f32(acc[a][2], w2, xv), acc[a][3] = vfmaq_f32(acc[a][3], w3, xv);
                    }
                }
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++)
                        y[(size_t)(i + a) * R + r + b] = vaddvq_f32(acc[a][b]);
            }
#endif
    if (i < i1)
        f32_rows(w, x + (size_t)i * K, i1 - i, y + (size_t)i * R, 0, R);
}

/* run fn's parts on the worker cores (m->par), or serially */
static void par_run(const qw_model *m, void (*fn)(void *, int, int), void *ctx) {
    if (m->par)
        m->par(fn, ctx);
    else
        fn(ctx, 0, 1);
}

struct f32_job {
    const qw_mat *w;
    const float *x;
    int n;
    float *y;
};
static void f32_part(void *c, int part, int nparts) {
    const struct f32_job *j = (const struct f32_job *)c;
    if (j->n >= 4 * nparts) { /* tokens in parts, 4-token tiles */
        const int q = (j->n + 3) / 4, i0 = q * part / nparts * 4, i1e = q * (part + 1) / nparts * 4;
        f32_tok(j->w, j->x, j->y, i0, i1e < j->n ? i1e : j->n);
    } else
        f32_rows(j->w, j->x, j->n, j->y, j->w->rows * part / nparts, j->w->rows * (part + 1) / nparts);
}

static void silu_vec(float *y, const float *x, const float *m, int n);
struct silu_job {
    float *y;
    const float *x, *m;
    int n;
};
static void silu_part(void *c, int part, int nparts) { /* multiples of 4: the same lanes as one serial call */
    const struct silu_job *j = (const struct silu_job *)c;
    const int q = j->n / 4, a = q * part / nparts * 4, b = part + 1 == nparts ? j->n : q * (part + 1) / nparts * 4;
    silu_vec(j->y + a, j->x + a, j->m ? j->m + a : NULL, b - a);
}

struct silu_rows_job { /* h[t] = silu(gate[t]) * up[t] for n tokens, gu rows [gate F][up F] */
    float *h;
    const float *gu;
    int n, F;
};
static void silu_rows_part(void *c, int part, int nparts) {
    const struct silu_rows_job *j = (const struct silu_rows_job *)c;
    for (int t = j->n * part / nparts; t < j->n * (part + 1) / nparts; t++)
        silu_vec(j->h + (size_t)t * j->F, j->gu + (size_t)t * 2 * j->F, j->gu + (size_t)t * 2 * j->F + j->F, j->F);
}

void qw_matmul_cpu(void *ctx, const qw_mat *w, const float *x, int n, float *y) {
    (void)ctx;
    const int K = w->cols, G = K / QW_G;
    if (w->type == QW_F32) { /* small f32 matrices (the DeltaNet a / b) */
        f32_rows(w, x, n, y, 0, w->rows);
        return;
    }
    int8_t *xq = (int8_t *)malloc((size_t)n * K);
    float *xs = (float *)malloc(sizeof(float) * (size_t)n * G);
    for (int i = 0; i < n; i++)
        quant_act(x + (size_t)i * K, K, xq + (size_t)i * K, xs + (size_t)i * (K / QW_AG));
    const int nrb = (w->rows + 15) / 16; /* padding blocks past the real rows are skipped */
    for (int i0 = 0; i0 < n; i0 += 64) { /* acc holds 64 tokens */
        const int ni = n - i0 < 64 ? n - i0 : 64;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int rb = 0; rb < nrb; rb++)
            matmul_rows(w, xq + (size_t)i0 * K, xs + (size_t)i0 * (K / QW_AG), ni, y + (size_t)i0 * w->rows, rb,
                        rb + 1);
    }
    free(xq), free(xs);
}

/* ---- pieces ---- */
static float dot(const float *a, const float *b, int n);
static void rmsnorm(float *o, const float *x, const float *w, int n, float eps, int one_plus) {
    const float r = 1.0f / sqrtf(dot(x, x, n) / n + eps);
    for (int i = 0; i < n; i++)
        o[i] = x[i] * r * (one_plus ? 1.0f + w[i] : w[i]);
}
static float silu(float v) { return v / (1.0f + expf(-v)); }
static float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

/* ---- vector helpers: NEON on the A78 (the compiler does not vectorize libm calls or fp reductions), scalar elsewhere
 */
#ifdef __aarch64__
#include <arm_neon.h>
/* exp(x), 4 lanes: x = n ln2 + r, |r| <= ln2 / 2, degree-6 polynomial, 2^n through the exponent field */
static inline float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    const int32x4_t ni = vcvtnq_s32_f32(vmulq_n_f32(x, 1.44269504f));
    const float32x4_t n = vcvtq_f32_s32(ni);
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145752f));
    r = vfmsq_f32(r, n, vdupq_n_f32(1.42860677e-6f));
    float32x4_t p = vdupq_n_f32(0.00138888892f);
    p = vfmaq_f32(vdupq_n_f32(0.00833330024f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.0416666679f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166666672f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23)));
}
static inline float32x4_t silu4(float32x4_t x) {
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), exp4(vnegq_f32(x))));
}
#endif
/* y[i] = exp(x[i]) (exp4 lanes on the A78: within ~2 ulp of expf) */
static void exp_vec(float *y, const float *x, int n) {
    int i = 0;
#ifdef __aarch64__
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, exp4(vld1q_f32(x + i)));
#endif
    for (; i < n; i++)
        y[i] = expf(x[i]);
}
/* y[i] = silu(x[i]) * (m ? m[i] : 1) */
static void silu_vec(float *y, const float *x, const float *m, int n) {
    int i = 0;
#ifdef __aarch64__
    for (; i + 4 <= n; i += 4) {
        float32x4_t s = silu4(vld1q_f32(x + i));
        vst1q_f32(y + i, m ? vmulq_f32(s, vld1q_f32(m + i)) : s);
    }
#endif
    for (; i < n; i++)
        y[i] = silu(x[i]) * (m ? m[i] : 1.0f);
}
static float dot(const float *a, const float *b, int n) {
    int i = 0;
    float s = 0;
#ifdef __aarch64__
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    s = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; i++)
        s += a[i] * b[i];
    return s;
}
static float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

static void embed_row(const qw_model *m, int tok, float *o) {
    const int G = m->hidden / QW_G;
    const uint8_t *row = m->embed.data + (size_t)tok * G * QW_RGROUP_BYTES;
    for (int g = 0; g < G; g++) {
        const uint8_t *p = row + g * QW_RGROUP_BYTES;
        const float s = qw_bf16((uint16_t)(p[32] | p[33] << 8));
        for (int j = 0; j < 64; j++) {
            int v = (j & 1) ? (p[j / 2] >> 4) : (p[j / 2] & 15);
            o[g * 64 + j] = (float)(v >= 8 ? v - 16 : v) * s;
        }
    }
}

/* the DeltaNet rank-1 update of one head, rows `kd` x `vd`: So = keep Si + (k / sig) kv^T. One function for the forward
 * pass and qw_commit_partial's replay (noinline: the same instructions, so a replay is bit-exact) */
__attribute__((noinline)) static void dn_update(qw_state_t *So, const qw_state_t *Si, const float *k, const float *kv,
                                                float sig, float keep, int kd, int vd) {
    for (int i = 0; i < kd; i++) {
        const float ci = k[i] / sig;
        const qw_state_t *row = Si + (size_t)i * vd;
        qw_state_t *orow = So + (size_t)i * vd;
        if (keep == 1.0f)
            for (int j = 0; j < vd; j++)
                orow[j] = row[j] + ci * kv[j];
        else
            for (int j = 0; j < vd; j++)
                orow[j] = keep * row[j] + ci * kv[j];
    }
}

struct dnc_job {
    qw_model *m;
    int li, n;
    const float *qkvz;
};

/* DeltaNet phase 1 for a range of conv channels (a multiple of 4, so the SiLU lanes are a serial pass's): the
 * causal conv1d over [state, x] for every token, the state shifted, the checkpoint taken after token ckpt_t */
/* dn_conv_part without a checkpoint, K = 4, over channels [c0, c1): weights and history transposed to
 * [tap][channel] so each token is a few vector multiply-adds across the channels (the per-channel loop with a
 * 3-float state was scalar); the same sum order as the scalar loop. History as a ring of 3 rows. */
#define DNV_PARTS 16
#define DNV_MAX 8192
static float dnv_w[DNV_PARTS][4][DNV_MAX], dnv_h[DNV_PARTS][3][DNV_MAX];
static void dn_conv_vec(qw_model *m, const struct dnc_job *J, int c0, int c1, float *cs, const float *cw, int t0,
                        int t1, int writeback, int wq, int convc, int part) {
    const int R = c1 - c0;
    float(*w)[DNV_MAX] = dnv_w[part], (*hs)[DNV_MAX] = dnv_h[part];
    for (int c = 0; c < R; c++)
        for (int j = 0; j < 4; j++)
            w[j][c] = cw[(size_t)(c0 + c) * 4 + j];
    const float *base = cs + (size_t)c0 * 3;
    for (int c = 0; c < R; c++) /* the history: the state the token range continues */
        hs[0][c] = base[c * 3], hs[1][c] = base[c * 3 + 1], hs[2][c] = base[c * 3 + 2];
    int r = 0; /* history row of tap j: hs[(r + j) % 3] */
    for (int t = t0; t < t1; t++) {
        const float *in = J->qkvz + (size_t)t * wq + c0;
        float *conv = m->dn_conv + (size_t)t * convc + c0;
        const float *h0 = hs[r], *h1 = hs[(r + 1) % 3], *h2 = hs[(r + 2) % 3];
        for (int c = 0; c < R; c++) {
            float acc = w[3][c] * in[c];
            acc += w[0][c] * h0[c];
            acc += w[1][c] * h1[c];
            acc += w[2][c] * h2[c];
            conv[c] = acc;
        }
        memcpy(hs[r], in, sizeof(float) * R); /* the oldest row takes this token */
        r = (r + 1) % 3;
        silu_vec(conv, conv, NULL, R);
    }
    if (writeback)
        for (int c = 0; c < R; c++) /* the state after the range */
            cs[(size_t)(c0 + c) * 3] = hs[r][c], cs[(size_t)(c0 + c) * 3 + 1] = hs[(r + 1) % 3][c],
                                  cs[(size_t)(c0 + c) * 3 + 2] = hs[(r + 2) % 3][c];
}

static void dn_conv_part(void *c, int part, int nparts) {
    const struct dnc_job *J = (const struct dnc_job *)c;
    qw_model *m = J->m;
    const qw_layer *L = &m->layer[J->li];
    const int kd = m->la_kd, vd = m->la_vd, kh = m->la_kh, vh = m->la_vh, K = m->conv_k;
    const int convc = 2 * kh * kd + vh * vd, wq = convc + vh * vd;
    const int q4 = convc / 4, c0 = q4 * part / nparts * 4,
              c1 = part + 1 == nparts ? convc : q4 * (part + 1) / nparts * 4;
    float *cs = set_conv(m, 0, J->li);
    const float *cw = (const float *)L->conv.data;
    if (K == 4 && m->ckpt_t < 0 && m->part_base + part < DNV_PARTS && c1 - c0 <= DNV_MAX) {
        /* each segment from its set's state (vector form, checked equal to the scalar loop with QW_CONV_CHECK in
         * the commit that introduced it); a continuing segment writes the state back, a fork does not */
        for (int g = 0; g < m->fs_n; g++)
            dn_conv_vec(m, J, c0, c1, set_conv(m, m->fs[g].set, J->li), cw, m->fs_t0[g], m->fs_t0[g + 1],
                        !m->fs[g].fork, wq, convc, m->part_base + part);
        return;
    }
    for (int t = 0; t < J->n; t++) {
        const float *in = J->qkvz + (size_t)t * wq;
        float *conv = m->dn_conv + (size_t)t * convc;
        for (int ch = c0; ch < c1; ch++) {
            float *st = cs + (size_t)ch * (K - 1), acc = cw[ch * K + K - 1] * in[ch];
            for (int j = 0; j < K - 1; j++)
                acc += cw[ch * K + j] * st[j];
            for (int j = 0; j < K - 2; j++)
                st[j] = st[j + 1];
            st[K - 2] = in[ch];
            conv[ch] = acc;
        }
        silu_vec(conv + c0, conv + c0, NULL, c1 - c0);
        if (t == m->ckpt_t) /* speculative decoding: the conv state after the last token known to be kept */
            memcpy(m->conv_ckpt + ((size_t)m->slot[J->li] * convc + c0) * (K - 1), cs + (size_t)c0 * (K - 1),
                   sizeof(float) * (size_t)(c1 - c0) * (K - 1));
    }
}

struct dn_job {
    qw_model *m;
    int li, n;
    const float *qkvz, *ab;
    float *o;
    qw_state_t *Slive, *Sspec;
    float *Glive, *Gspec;
};

/* DeltaNet phase 2 for a range of value heads (heads are independent: own state, sigma, records, output slice) */
static void dn_heads_part(void *c, int part, int nparts) {
    const struct dn_job *J = (const struct dn_job *)c;
    qw_model *m = J->m;
    const qw_layer *L = &m->layer[J->li];
    const int li = J->li, n = J->n;
    const int kd = m->la_kd, vd = m->la_vd, kh = m->la_kh, vh = m->la_vh;
    const int keyd = kh * kd, vald = vh * vd, convc = 2 * keyd + vald, wq = convc + vald;
    const float *qkvz = J->qkvz, *ab = J->ab;
    float *o = J->o;
    qw_state_t *Slive = J->Slive, *Sspec = J->Sspec;
    float *Glive = J->Glive, *Gspec = J->Gspec;
    const float *Alog = (const float *)L->A_log.data, *dtb = (const float *)L->dt_bias.data;
    const float *nw = (const float *)L->la_norm.data;
    for (int h = vh * part / nparts; h < vh * (part + 1) / nparts; h++) {
        const int hk = h / (vh / kh);
        const qw_state_t *Slh = Slive + (size_t)h * kd * vd;
        qw_state_t *Sph = Sspec + (size_t)h * kd * vd;
        for (int t = 0; t < n; t++) {
            const float *z = qkvz + (size_t)t * wq + convc, *a = ab + (size_t)t * 2 * vh, *b = a + vh;
            const float *conv = m->dn_conv + (size_t)t * convc;
            const float *q = m->dn_q + (size_t)t * keyd + hk * kd, *k = m->dn_k + (size_t)t * keyd + hk * kd;
            const float *v = conv + 2 * keyd + h * vd;
            /* tokens after the checkpoint read the live bank (first one) and write the speculative bank */
            const int spec = m->ckpt_t >= 0 && t > m->ckpt_t;
            const qw_state_t *Si = spec && t > m->ckpt_t + 1 ? Sph : Slh;
            qw_state_t *So = spec ? Sph : (qw_state_t *)Slh;
            float *G_in = spec && t > m->ckpt_t + 1 ? Gspec : Glive, *G_out = spec ? Gspec : Glive;
            const int rs = spec ? t - m->ckpt_t - 1 : -1;
            const int rec = rs >= 0 && rs < QW_MAX_SPEC;
            const size_t rbase = (size_t)m->slot[li] * QW_MAX_SPEC + (rec ? rs : 0);
            const float beta = sigm(b[h]), decay = expf(-expf(Alog[h]) * softplus(a[h] + dtb[h]));
            float kv[256], *out = o + (size_t)t * vald + h * vd;
            /* lazy decay: the state is sigma x Sm. With sigma' = decay sigma:
             *   kv  = (v - sigma' Sm^T k) beta,   out = sigma' Sm^T q + kv (k . q)   (S'^T q, S' = decay S + k kv^T)
             *   Sm' = Sm + (k / sigma') kv^T      (one FMA per element; the decay multiply is on sigma only) */
            float qq[256], kq = 0;
            for (int j = 0; j < vd; j++)
                kv[j] = 0, qq[j] = 0;
            for (int i = 0; i < kd; i++) { /* pass 1 (read): Sm^T k and Sm^T q together */
                const float ki = k[i], qi = q[i];
                const qw_state_t *row = Si + (size_t)i * vd;
                kq += ki * qi;
                for (int j = 0; j < vd; j++)
                    kv[j] += row[j] * ki, qq[j] += row[j] * qi;
            }
            float sig = G_in[h] * decay, keep = 1.0f;
            if (sig < 1e-20f) /* renormalize: fold sigma into the matrix (also covers a decay of ~0) */
                keep = sig, sig = 1.0f;
            for (int j = 0; j < vd; j++) {
                kv[j] = (v[j] - (keep * sig) * kv[j]) * beta;
                out[j] = (keep * sig) * qq[j] + kv[j] * kq;
            }
            dn_update(So, Si, k, kv, sig, keep, kd, vd); /* pass 2 (read + write): the rank-1 update */
            G_out[h] = sig;
            if (rec) { /* a speculative token: what a replay needs (qw_commit_partial) */
                memcpy(m->rec_kv + rbase * vald + (size_t)h * vd, kv, sizeof(float) * vd);
                m->rec_sig[rbase * vh + h] = sig, m->rec_keep[rbase * vh + h] = keep;
            }
            rmsnorm(out, out, nw, vd, m->eps, 0);
            float zg[256];
            silu_vec(zg, z + h * vd, out, vd); /* silu(z) * out */
            memcpy(out, zg, sizeof(float) * vd);
        }
    }
}

/* The DeltaNet heads chunked (m->dn_chunk tokens per chunk; the gated delta rule in its WY form). Per head, with
 * S0 the state at the chunk start, d_t the token decays, lg_t = sum_{u<=t} log d_u inside the chunk, gamma_t = e^lg_t:
 *   u_t = beta_t (v_t - gamma_t S0^T k_t - sum_{s<t} e^(lg_t-lg_s) (k_t.k_s) u_s)      (forward substitution)
 *   o_t = gamma_t S0^T q_t + sum_{s<=t} e^(lg_t-lg_s) (q_t.k_s) u_s
 *   S   = gamma_C S0 + sum_s e^(lg_C-lg_s) k_s u_s^T
 * -- the token recurrence (dn_heads_part) unrolled, each step a matrix product. The state leaves materialized
 * (sigma = 1). Only without speculation (no checkpoint / replay records). */
#define DNC_PARTS 16
#define DNC_C QW_DN_CHUNK_MAX
static float dnc_ks[DNC_PARTS][DNC_C * 256], dnc_qs[DNC_PARTS][DNC_C * 256], dnc_u[DNC_PARTS][DNC_C * 256],
    dnc_kt[DNC_PARTS][256 * DNC_C], dnc_kk[DNC_PARTS][DNC_C * DNC_C], dnc_qk[DNC_PARTS][DNC_C * DNC_C];
#define DNC_SSEG (128 * 128)
static qw_state_t dnc_sseg[DNC_PARTS][DNC_SSEG]; /* a segment's copy of the head state */

/* Y[m][0..N) = beta Y[m][..] + sum_k A[m][k] B[k][..] for m < M; A by row pointers, B row-major (ldb), N % 16 == 0.
 * 4 x 16 register tiles (aarch64), accumulators never leave the registers within a tile. */
static void dnc_gemm_l(float *Y, int ldy, const float *const *A, int M, int K, const float *B, int ldb, int N,
                       float beta, int lower) {
    int m = 0;
#ifdef __aarch64__
    for (; m + 4 <= M; m += 4) {
        const float *a0 = A[m], *a1 = A[m + 1], *a2 = A[m + 2], *a3 = A[m + 3];
        /* lower: only the columns <= the block's last row (a Gram matrix read below its diagonal) */
        const int Nm = lower && ((m + 3) / 16 + 1) * 16 < N ? ((m + 3) / 16 + 1) * 16 : N;
        for (int n0 = 0; n0 < Nm; n0 += 16) {
            float32x4_t c[4][4];
            for (int r = 0; r < 4; r++)
                for (int q = 0; q < 4; q++)
                    c[r][q] = beta != 0.0f ? vmulq_n_f32(vld1q_f32(Y + (size_t)(m + r) * ldy + n0 + 4 * q), beta)
                                           : vdupq_n_f32(0);
            const float *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8),
                                  b3 = vld1q_f32(b + 12);
                const float x[4] = {a0[k], a1[k], a2[k], a3[k]};
                for (int r = 0; r < 4; r++) {
                    c[r][0] = vfmaq_n_f32(c[r][0], b0, x[r]), c[r][1] = vfmaq_n_f32(c[r][1], b1, x[r]);
                    c[r][2] = vfmaq_n_f32(c[r][2], b2, x[r]), c[r][3] = vfmaq_n_f32(c[r][3], b3, x[r]);
                }
            }
            for (int r = 0; r < 4; r++)
                for (int q = 0; q < 4; q++)
                    vst1q_f32(Y + (size_t)(m + r) * ldy + n0 + 4 * q, c[r][q]);
        }
    }
#endif
    for (; m < M; m++) {
        float *y = Y + (size_t)m * ldy;
        for (int n = 0; n < N; n++)
            y[n] = beta != 0.0f ? beta * y[n] : 0.0f;
        for (int k = 0; k < K; k++) {
            const float a = A[m][k], *b = B + (size_t)k * ldb;
            for (int n = 0; n < N; n++)
                y[n] += a * b[n];
        }
    }
}

static void dnc_gemm(float *Y, int ldy, const float *const *A, int M, int K, const float *B, int ldb, int N,
                     float beta) {
    dnc_gemm_l(Y, ldy, A, M, K, B, ldb, N, beta, 0);
}

/* y[0..vd) = y0 scale + sum_{s < ns} w[s] U[s][..]  (vd % 16 == 0 on aarch64: 64-wide halves in registers) */
static void dnc_axpys(float *y, const float *y0, float scale, const float *w, const float *U, int ns, int vd) {
    int j0 = 0;
#ifdef __aarch64__
    for (; j0 + 64 <= vd; j0 += 64) {
        float32x4_t c[16];
        for (int q = 0; q < 16; q++)
            c[q] = vmulq_n_f32(vld1q_f32(y0 + j0 + 4 * q), scale);
        for (int s2 = 0; s2 < ns; s2++) {
            const float *u = U + (size_t)s2 * vd + j0;
            const float ws = w[s2];
            for (int q = 0; q < 16; q++)
                c[q] = vfmaq_n_f32(c[q], vld1q_f32(u + 4 * q), ws);
        }
        for (int q = 0; q < 16; q++)
            vst1q_f32(y + j0 + 4 * q, c[q]);
    }
#endif
    for (int j = j0; j < vd; j++) {
        float a = y0[j] * scale;
        for (int s2 = 0; s2 < ns; s2++)
            a += w[s2] * U[(size_t)s2 * vd + j];
        y[j] = a;
    }
}

static void dn_heads_chunk_part(void *c, int part, int nparts) {
    const struct dn_job *J = (const struct dn_job *)c;
    qw_model *m = J->m;
    if (m->part_base + part >= DNC_PARTS || nparts > 8) { /* more parts than scratch sets: the recurrence */
        dn_heads_part(c, part, nparts);
        return;
    }
    const int gp = m->part_base + part; /* this part's scratch */
    const qw_layer *L = &m->layer[J->li];
    const int kd = m->la_kd, vd = m->la_vd, kh = m->la_kh, vh = m->la_vh;
    const int keyd = kh * kd, vald = vh * vd, convc = 2 * keyd + vald, wq = convc + vald;
    const int CH = m->dn_chunk;
    const float *Alog = (const float *)L->A_log.data, *dtb = (const float *)L->dt_bias.data;
    const float *nw = (const float *)L->la_norm.data;
    float *KS = dnc_ks[gp], *QS = dnc_qs[gp], *U = dnc_u[gp], *KT = dnc_kt[gp], *KK = dnc_kk[gp], *QK = dnc_qk[gp];
    for (int h = vh * part / nparts; h < vh * (part + 1) / nparts; h++) {
        const int hk = h / (vh / kh);
        qw_state_t *S = NULL;
        for (int sg = 0; sg < m->fs_n; sg++) {
            /* the segment's set: materialize its lazy decay (S = sigma Sm), then continue it in place or, for a
             * fork, on a copy */
            qw_state_t *const Sset = set_S(m, m->fs[sg].set, J->li) + (size_t)h * kd * vd;
            float *const Gset = set_G(m, m->fs[sg].set, J->li) + h;
            if (*Gset != 1.0f) {
                const float sgm = *Gset;
                for (size_t i = 0; i < (size_t)kd * vd; i++)
                    Sset[i] *= sgm;
                *Gset = 1.0f;
            }
            const int tb = m->fs_t0[sg], te = m->fs_t0[sg + 1];
            S = Sset;
            if (m->fs[sg].fork)
                S = dnc_sseg[gp], memcpy(S, Sset, sizeof(qw_state_t) * (size_t)kd * vd);
            for (int c0 = tb; c0 < te; c0 += CH) {
                const int C = te - c0 < CH ? te - c0 : CH, CP = (C + 15) & ~15; /* CP: C padded for the 16-wide tiles */
                const float *kp[DNC_C], *qp[DNC_C], *ktp[256];
                float lg[DNC_C], beta[DNC_C], w[DNC_C];
                float acc = 0;
                for (int t = 0; t < C; t++) {
                    const int tt = c0 + t;
                    const float *a = J->ab + (size_t)tt * 2 * vh, *b = a + vh;
                    kp[t] = m->dn_k + (size_t)tt * keyd + hk * kd, qp[t] = m->dn_q + (size_t)tt * keyd + hk * kd;
                    acc += -expf(Alog[h]) * softplus(a[h] + dtb[h]);
                    lg[t] = acc, beta[t] = sigm(b[h]);
                }
                for (int i = 0; i < kd; i++) { /* K^T [kd][CP], zero past C */
                    float *r = KT + (size_t)i * CP;
                    for (int t = 0; t < C; t++)
                        r[t] = kp[t][i];
                    for (int t = C; t < CP; t++)
                        r[t] = 0;
                    ktp[i] = r;
                }
                dnc_gemm(KS, vd, kp, C, kd, S, vd, vd, 0.0f);
                dnc_gemm(QS, vd, qp, C, kd, S, vd, vd, 0.0f);
                dnc_gemm_l(KK, CP, kp, C, kd, KT, CP, CP, 0.0f, 1); /* read at s < t, s <= t only */
                dnc_gemm_l(QK, CP, qp, C, kd, KT, CP, CP, 0.0f, 1);
                for (int t = 0; t < C; t++) { /* u_t, then o_t (needs u_s, s <= t) */
                    const float g = expf(lg[t]);
                    const float *v = m->dn_conv + (size_t)(c0 + t) * convc + 2 * keyd + h * vd;
                    float *ks = KS + (size_t)t * vd, *u = U + (size_t)t * vd;
                    for (int j = 0; j < vd; j++)
                        ks[j] = v[j] - g * ks[j];
                    float ed[DNC_C]; /* e^(lg_t - lg_s), s <= t: shared by the substitution and the output */
                    for (int s2 = 0; s2 <= t; s2++)
                        ed[s2] = lg[t] - lg[s2];
                    exp_vec(ed, ed, t + 1);
                    for (int s2 = 0; s2 < t; s2++)
                        w[s2] = -ed[s2] * KK[t * CP + s2];
                    dnc_axpys(u, ks, 1.0f, w, U, t, vd);
                    for (int j = 0; j < vd; j++)
                        u[j] *= beta[t];
                    for (int s2 = 0; s2 <= t; s2++)
                        w[s2] = ed[s2] * QK[t * CP + s2];
                    float *out = J->o + (size_t)(c0 + t) * vald + h * vd;
                    dnc_axpys(out, QS + (size_t)t * vd, g, w, U, t + 1, vd);
                    const float *z = J->qkvz + (size_t)(c0 + t) * wq + convc;
                    rmsnorm(out, out, nw, vd, m->eps, 0);
                    float zg[256];
                    silu_vec(zg, z + h * vd, out, vd);
                    memcpy(out, zg, sizeof(float) * vd);
                }
                { /* S = gamma_C S + K^T diag(e^(lg_C - lg_s)) U */
                    float eC[DNC_C];
                    for (int s2 = 0; s2 < C; s2++)
                        eC[s2] = lg[C - 1] - lg[s2];
                    exp_vec(eC, eC, C);
                    for (int s2 = 0; s2 < C; s2++) {
                        const float ws = eC[s2];
                        float *us = U + (size_t)s2 * vd;
                        for (int j = 0; j < vd; j++)
                            us[j] *= ws;
                    }
                    dnc_gemm(S, vd, ktp, kd, C, U, vd, vd, expf(lg[C - 1]));
                }
            }
        }
        (void)S;
    }
}

/* DeltaNet: per token the l2norm of q / k per head (q also / sqrt(kd)) and the speculative-replay records, tokens
 * in parts */
static void dn_l2_part(void *c, int part, int nparts) {
    const struct dnc_job *J = (const struct dnc_job *)c;
    qw_model *m = J->m;
    const int li = J->li, n = J->n;
    const int kd = m->la_kd, vd = m->la_vd, kh = m->la_kh, vh = m->la_vh;
    const int keyd = kh * kd, vald = vh * vd, convc = 2 * keyd + vald, wq = convc + vald;
    const float *qkvz = J->qkvz;
    (void)li;
    for (int t = n * part / nparts; t < n * (part + 1) / nparts; t++) {
        const float *in = qkvz + (size_t)t * wq;
        const float *conv = m->dn_conv + (size_t)t * convc;
        float *qn = m->dn_q + (size_t)t * keyd, *kn = m->dn_k + (size_t)t * keyd;
        const int spec = m->ckpt_t >= 0 && t > m->ckpt_t;
        const int rs = spec ? t - m->ckpt_t - 1 : -1; /* the record slot of a speculative token */
        const size_t rbase = (size_t)m->slot[li] * QW_MAX_SPEC + (rs >= 0 ? rs : 0);
        if (rs >= 0 && rs < QW_MAX_SPEC)
            memcpy(m->rec_in + rbase * convc, in, sizeof(float) * convc);
        for (int h = 0; h < kh; h++) { /* l2norm q, k per head; q / sqrt(kd) */
            double sq = 0, sk = 0;
            for (int i = 0; i < kd; i++)
                sq += (double)conv[h * kd + i] * conv[h * kd + i],
                    sk += (double)conv[keyd + h * kd + i] * conv[keyd + h * kd + i];
            const float rq = 1.0f / sqrtf((float)sq + 1e-6f) / sqrtf((float)kd), rk = 1.0f / sqrtf((float)sk + 1e-6f);
            for (int i = 0; i < kd; i++)
                qn[h * kd + i] = conv[h * kd + i] * rq, kn[h * kd + i] = conv[keyd + h * kd + i] * rk;
        }
        if (rs >= 0 && rs < QW_MAX_SPEC)
            memcpy(m->rec_k + rbase * keyd, kn, sizeof(float) * keyd);
    }
}

/* linear attention for n tokens: m->xn (normed) -> m->buf2 (out_proj input -> output via matmul) */
static void linear_attn(qw_model *m, int li, int n) {
    const qw_layer *L = &m->layer[li];
    const int kd = m->la_kd, vd = m->la_vd, vh = m->la_vh;
    const int vald = vh * vd;
    float *qkvz = m->buf0, *ab = m->buf1;
    {
        PROF_T0(m);
        m->matmul(m->matmul_ctx, &L->qkvz, m->xn, n, qkvz);
        PROF_ADD(m, QW_P_MATMUL);
    }
    {
        PROF_T0(m);
        struct f32_job fj = {&L->ab, m->xn, n, ab}; /* 2 x vh rows: CPU */
        par_run(m, f32_part, &fj);
        PROF_ADD(m, QW_P_AB);
    }
    PROF_T0(m);
    const size_t ssz = (size_t)vh * kd * vd, bank = (size_t)m->n_la * ssz;
    qw_state_t *Slive = m->la_state + m->la_cur[m->slot[li]] * bank + (size_t)m->slot[li] * ssz;
    qw_state_t *Sspec = m->la_state + (1 - m->la_cur[m->slot[li]]) * bank + (size_t)m->slot[li] * ssz;
    const size_t gbank = (size_t)m->n_la * vh;
    float *Glive = m->la_sigma + m->la_cur[m->slot[li]] * gbank + (size_t)m->slot[li] * vh;
    float *Gspec = m->la_sigma + (1 - m->la_cur[m->slot[li]]) * gbank + (size_t)m->slot[li] * vh;
    float *o = m->buf2; /* reused below as the out_proj input, then output */
    /* phase 1: causal conv1d + SiLU per channel range (a channel's state advances token by token), then per
     * token the l2norm of q / k */
    const double tc0 = m->now ? m->now() : 0;
    {
        struct dnc_job cj = {m, li, n, qkvz};
        par_run(m, dn_conv_part, &cj);
    }
    {
        struct dnc_job lj = {m, li, n, qkvz};
        par_run(m, dn_l2_part, &lj);
    }
    const double tc1 = m->now ? m->now() : 0;
    if (m->now)
        m->prof[QW_P_DN_CONV] += tc1 - tc0;
    /* phase 2, per head then per token: the head's state (kd x vd) stays in cache across the forward's tokens */
    {
        struct dn_job dj = {m, li, n, qkvz, ab, o, Slive, Sspec, Glive, Gspec};
#ifdef QW_DN_CHUNK_CHECK /* both forms from the same state: relative error of the output and the state */
        if (m->dn_chunk > 0 && m->ckpt_t < 0 && m->fs_n == 1 && !m->fs[0].fork && m->fs[0].set == 0) {
            /* (plain forwards only: the recurrence does not know segments) */
            const size_t ns = (size_t)vh * kd * vd, no = (size_t)n * vald;
            float *s0 = (float *)malloc(ns * 4), *g0 = (float *)malloc(vh * 4), *o1 = (float *)malloc(no * 4),
                  *s1 = (float *)malloc(ns * 4);
            memcpy(s0, Slive, ns * 4), memcpy(g0, Glive, vh * 4);
            par_run(m, dn_heads_part, &dj);
            memcpy(o1, o, no * 4);
            for (size_t i = 0; i < ns; i++) /* materialized reference state */
                s1[i] = Slive[i] * Glive[i / ((size_t)kd * vd)];
            memcpy(Slive, s0, ns * 4), memcpy(Glive, g0, vh * 4);
            par_run(m, dn_heads_chunk_part, &dj);
            double eo = 0, no2 = 0, es = 0, ns2 = 0;
            for (size_t i = 0; i < no; i++)
                eo += (o[i] - o1[i]) * (double)(o[i] - o1[i]), no2 += (double)o1[i] * o1[i];
            for (size_t i = 0; i < ns; i++)
                es += (Slive[i] - s1[i]) * (double)(Slive[i] - s1[i]), ns2 += (double)s1[i] * s1[i];
            fprintf(stderr, "DNCHK layer %d n %d: out rel err %.3g, state rel err %.3g\n", li, n, sqrt(eo / no2),
                    sqrt(es / (ns2 + 1e-30)));
            free(s0), free(g0), free(o1), free(s1);
        } else
#endif
            if (m->dn_chunk > 0 && m->dn_chunk <= QW_DN_CHUNK_MAX && m->ckpt_t < 0 && vd <= 256 &&
                (size_t)kd * vd <= DNC_SSEG)
            par_run(m, dn_heads_chunk_part, &dj);
        else
            par_run(m, dn_heads_part, &dj);
    }
    if (m->now)
        m->prof[QW_P_DN_HEADS] += m->now() - tc1;
    memcpy(m->buf1, o, sizeof(float) * (size_t)n * vald);
    PROF_ADD(m, QW_P_DELTANET);
    PROF_RE(m);
    m->matmul(m->matmul_ctx, &L->la_out, m->buf1, n, m->buf2);
    PROF_ADD(m, QW_P_MATMUL);
}

struct fa_job {
    qw_model *m;
    const qw_layer *L;
    const float *qkv;
    float *kc, *vc;
    float *att;
    int n, pos;
    const float *cs, *sn; /* RoPE cos / sin per pass token [n][rot / 2] */
    float *scr;           /* per part: the G query heads' scores [FA_PARTS][G][pos + n] (allocated by the caller) */
    int li;               /* the layer (its K / V cache per state set) */
    int ctx;              /* fa_gemm_part: the largest position + 1 (its scratch row length) */
};

/* RoPE with the angles of one position precomputed (rope_angles): the same products as rope() */
static void rope_angles(float *cs, float *sn, int pos, int rot, float theta) {
    for (int i = 0; i < rot / 2; i++) {
        const float f = (float)pos / powf(theta, (float)(2 * i) / (float)rot);
        cs[i] = cosf(f), sn[i] = sinf(f);
    }
}
static void rope_tab(float *v, int rot, const float *cs, const float *sn) {
    const int h = rot / 2;
    for (int i = 0; i < h; i++) {
        const float a = v[i], b = v[i + h];
        v[i] = a * cs[i] - b * sn[i], v[i + h] = b * cs[i] + a * sn[i];
    }
}

/* the pass's K (k_norm + RoPE) and V into the cache, tokens in parts */
static void fa_kv_part(void *c, int part, int nparts) {
    const struct fa_job *J = (const struct fa_job *)c;
    qw_model *m = J->m;
    const int H = m->heads, KV = m->kv_heads, D = m->head_dim, qd = H * D * 2, kvd = KV * D;
    const int rot = (int)(D * m->rope_frac), wq = qd + 2 * kvd;
    const float *knw = (const float *)J->L->k_norm.data;
    for (int t = J->n * part / nparts; t < J->n * (part + 1) / nparts; t++) {
        const int set = m->fs[m->tok_seg[t]].set, p = m->tok_row[t]; /* the token's set, its cache row */
        float *kc = J->li < 0 ? J->kc : set_kv(m, set, J->li, 0), *vc = J->li < 0 ? J->vc : set_kv(m, set, J->li, 1);
        const float *row = J->qkv + (size_t)t * wq;
        for (int j = 0; j < KV; j++) {
            float *kp = kc + (size_t)p * kvd + j * D;
            rmsnorm(kp, row + qd + j * D, knw, D, m->eps, 1);
            rope_tab(kp, rot, J->cs + (size_t)t * (rot / 2), J->sn + (size_t)t * (rot / 2));
            memcpy(vc + (size_t)p * kvd + j * D, row + qd + kvd + j * D, sizeof(float) * D);
        }
    }
}

/* full attention over the pass's (token, KV head) pairs, interleaved over the parts (the causal cost grows with the
 * token): the G = H / KV query heads of a KV head together, each K / V row read once for all of them; the K / V
 * cache is already written */
static void fa_heads_part(void *c, int part, int nparts) {
    const struct fa_job *J = (const struct fa_job *)c;
    qw_model *m = J->m;
    const int H = m->heads, KV = m->kv_heads, D = m->head_dim, qd = H * D * 2, kvd = KV * D, G = H / KV;
    const int rot = (int)(D * m->rope_frac), wq = qd + 2 * kvd;
    const float *qnw = (const float *)J->L->q_norm.data, *kc = J->kc, *vc = J->vc;
    const float isd = 1.0f / sqrtf((float)D);
    if (part >= FA_PARTS)
        return;
    const int ctx = J->pos + J->n;
    float *scb = J->scr + (size_t)part * G * ctx, q[G][D], mx[G], sum[G];
#define sc(g, s_) scb[(size_t)(g) * ctx + (s_)]
    const int SL = J->n; /* one plain segment (full_attn takes fa_gemm_part for segmented forwards) */
    for (int idx = part % nparts; nparts <= FA_PARTS && idx < J->n * KV; idx += nparts) {
        const int t = idx / KV, j = idx % KV, p = J->pos + t % SL, sbase = (t / SL) * SL;
        const float *row = J->qkv + (size_t)t * wq;
        float *o = J->att + (size_t)t * H * D;
        for (int g = 0; g < G; g++) {
            rmsnorm(q[g], row + (j * G + g) * 2 * D, qnw, D, m->eps, 1);
            rope_tab(q[g], rot, J->cs + (size_t)t * (rot / 2), J->sn + (size_t)t * (rot / 2));
            mx[g] = -1e30f, sum[g] = 0;
        }
#define FA_ROW(s_) ((s_) < J->pos ? (s_) : (s_) + sbase)
        for (int s2 = 0; s2 <= p; s2++) {
            const float *kp = kc + (size_t)FA_ROW(s2) * kvd + j * D;
            for (int g = 0; g < G; g++) {
                const float v = dot(q[g], kp, D) * isd;
                sc(g, s2) = v, mx[g] = v > mx[g] ? v : mx[g];
            }
        }
        for (int g = 0; g < G; g++) {
            for (int s2 = 0; s2 <= p; s2++)
                sc(g, s2) = expf(sc(g, s2) - mx[g]), sum[g] += sc(g, s2);
            const float inv = 1.0f / sum[g];
            for (int s2 = 0; s2 <= p; s2++)
                sc(g, s2) *= inv;
            float *oh = o + (j * G + g) * D;
            for (int i = 0; i < D; i++)
                oh[i] = 0;
        }
        for (int s2 = 0; s2 <= p; s2++) {
            const float *vp = vc + (size_t)FA_ROW(s2) * kvd + j * D;
            for (int g = 0; g < G; g++) {
                const float w = sc(g, s2);
                float *oh = o + (j * G + g) * D;
                for (int i = 0; i < D; i++)
                    oh[i] += w * vp[i];
            }
        }
        for (int g = 0; g < G; g++) {
            float *oh = o + (j * G + g) * D;
            const float *gate = row + (j * G + g) * 2 * D + D;
            for (int i = 0; i < D; i++)
                oh[i] *= sigm(gate[i]);
        }
    }
#undef sc
#undef FA_ROW
}

/* fa_heads_part as matrix products: per KV head, a block of FA_TB tokens x the G query heads = 16 queries; scores
 * Y[s][16] = K Q^T over the rows the block sees, causal mask + softmax per query, then O = P V -- each K / V row read
 * once for 16 queries, NEON register tiles (dnc_gemm). Needs G * FA_TB == 16 and head_dim % 16 == 0. */
static const float *fa_rows[16][2048]; /* per part: the K row of each logical position */
static void fa_gemm_part(void *c, int part, int nparts) {
    const struct fa_job *J = (const struct fa_job *)c;
    qw_model *m = J->m;
    const int H = m->heads, KV = m->kv_heads, D = m->head_dim, qd = H * D * 2, kvd = KV * D, G = H / KV;
    const int rot = (int)(D * m->rope_frac), wq = qd + 2 * kvd, TB = FA_Q / G;
    const float *qnw = (const float *)J->L->q_norm.data;
    const float isd = 1.0f / sqrtf((float)D);
    const int ctx = J->ctx;
    if (part >= FA_PARTS || nparts > FA_PARTS)
        return;
    float *Y = J->scr + (size_t)part * (2 * (size_t)FA_Q * ctx + (size_t)FA_Q * D + (size_t)D * FA_Q);
    float *P = Y + (size_t)FA_Q * ctx, *QT = P + (size_t)FA_Q * ctx, *Ob = QT + (size_t)D * FA_Q;
    const float **rows = fa_rows[(m->part_base + part) & 15];
    const float *prow[FA_Q];
    /* blocks of up to TB tokens inside one segment, x the KV heads, interleaved over the parts. A token of segment g
     * (set, position pos_g, first cache row row_g) sees its set's rows [0, pos_g) and its own segment's rows from
     * row_g on: logical position s -> row s (s < pos_g) or row_g + s - pos_g. */
    int bi = 0;
    for (int t0 = 0; t0 < J->n;) {
        const int g0 = m->tok_seg[t0], send = m->fs_t0[g0 + 1], nt = send - t0 < TB ? send - t0 : TB;
        const int set = m->fs[g0].set, pg = m->fs[g0].pos, rg = m->fs_row[g0];
        const float *kc = J->li < 0 ? J->kc : set_kv(m, set, J->li, 0),
                    *vc = J->li < 0 ? J->vc : set_kv(m, set, J->li, 1);
        for (int j = 0; j < KV; j++, bi++) {
            if (bi % nparts != part)
                continue;
            int pmax = 0, pt[FA_Q];
            float q[256];
            for (int r = 0; r < FA_Q; r++) { /* query r = token r / G, head g = r % G; padding rows are zero */
                const int ti = r / G, g = r % G;
                if (ti >= nt) {
                    for (int d = 0; d < D; d++)
                        QT[(size_t)d * FA_Q + r] = 0;
                    pt[r] = -1;
                    continue;
                }
                const int t = t0 + ti, p = m->tok_pos[t];
                const float *row = J->qkv + (size_t)t * wq;
                rmsnorm(q, row + (j * G + g) * 2 * D, qnw, D, m->eps, 1);
                rope_tab(q, rot, J->cs + (size_t)t * (rot / 2), J->sn + (size_t)t * (rot / 2));
                for (int d = 0; d < D; d++)
                    QT[(size_t)d * FA_Q + r] = q[d] * isd;
                pt[r] = p, pmax = p > pmax ? p : pmax;
            }
            const int S = pmax + 1;
            for (int s2 = 0; s2 < S; s2++)
                rows[s2] = kc + (size_t)(s2 < pg ? s2 : rg + s2 - pg) * kvd + j * D;
            dnc_gemm(Y, FA_Q, rows, S, D, QT, FA_Q, FA_Q, 0.0f);
            for (int r = 0; r < FA_Q; r++) {
                float *pr = P + (size_t)r * ctx;
                if (pt[r] < 0) {
                    for (int s2 = 0; s2 < S; s2++)
                        pr[s2] = 0;
                    continue;
                }
                float mx = -1e30f, sum = 0;
                for (int s2 = 0; s2 <= pt[r]; s2++)
                    mx = Y[(size_t)s2 * FA_Q + r] > mx ? Y[(size_t)s2 * FA_Q + r] : mx;
                for (int s2 = 0; s2 <= pt[r]; s2++)
                    pr[s2] = Y[(size_t)s2 * FA_Q + r] - mx;
                exp_vec(pr, pr, pt[r] + 1);
                for (int s2 = 0; s2 <= pt[r]; s2++)
                    sum += pr[s2];
                const float inv = 1.0f / sum;
                for (int s2 = 0; s2 <= pt[r]; s2++)
                    pr[s2] *= inv;
                for (int s2 = pt[r] + 1; s2 < S; s2++)
                    pr[s2] = 0;
            }
            const int np = S < pg ? S : pg; /* O = P V: the set's rows [0, pos_g), then the segment's own */
            for (int r = 0; r < FA_Q; r++)
                prow[r] = P + (size_t)r * ctx;
            dnc_gemm(Ob, D, prow, FA_Q, np, vc + (size_t)j * D, kvd, D, 0.0f);
            if (S > pg) {
                for (int r = 0; r < FA_Q; r++)
                    prow[r] = P + (size_t)r * ctx + pg;
                dnc_gemm(Ob, D, prow, FA_Q, S - pg, vc + (size_t)rg * kvd + j * D, kvd, D, np > 0 ? 1.0f : 0.0f);
            }
            for (int r = 0; r < FA_Q; r++) {
                if (pt[r] < 0)
                    continue;
                const int t = t0 + r / G, g = r % G;
                float *oh = J->att + (size_t)t * H * D + (j * G + g) * D;
                const float *gate = J->qkv + (size_t)t * wq + (j * G + g) * 2 * D + D, *ob = Ob + (size_t)r * D;
                for (int i2 = 0; i2 < D; i2++)
                    oh[i2] = ob[i2] * sigm(gate[i2]);
            }
        }
        t0 += nt;
    }
}

static void full_attn(qw_model *m, const qw_layer *L, int li, float *kc, float *vc, int n, int pos) {
    const int D = m->head_dim, rot = (int)(D * m->rope_frac);
    float *qkv = m->buf0, *att = m->buf1;
    {
        PROF_T0(m);
        m->matmul(m->matmul_ctx, &L->qkv, m->xn, n, qkv);
        PROF_ADD(m, QW_P_MATMUL);
    }
    PROF_T0(m);
    float *cs = m->fa_cs, *sn = m->fa_sn; /* sized at open: max_batch x rot / 2 */
    int ctxm = 0; /* the largest position + 1 */
    for (int t = 0; t < n; t++) {
        rope_angles(cs + (size_t)t * (rot / 2), sn + (size_t)t * (rot / 2), m->tok_pos[t], rot, m->theta);
        ctxm = m->tok_pos[t] + 1 > ctxm ? m->tok_pos[t] + 1 : ctxm;
    }
    {
        struct fa_job fj = {m, L, qkv, kc, vc, att, n, pos, cs, sn, NULL, li, ctxm};
        par_run(m, fa_kv_part, &fj);
        const int G = m->heads / m->kv_heads,
                  gemm = FA_Q % G == 0 && m->head_dim % 16 == 0 && m->head_dim <= 256 && ctxm <= 2048;
        const size_t sneed = gemm ? (size_t)FA_PARTS * (2 * (size_t)FA_Q * ctxm + 2 * (size_t)FA_Q * m->head_dim)
                                  : (size_t)FA_PARTS * G * (pos + n);
        if (sneed > m->fa_scap) { /* sized at open for max_ctx; grows only for a model opened otherwise */
            free(m->fa_scr);
            m->fa_scr = (float *)malloc(sneed * sizeof(float));
            m->fa_scap = sneed;
        }
        fj.scr = m->fa_scr;
#ifdef QW_FA_CHECK /* the GEMM form against the per-head loop, every layer (plain forwards) */
        if (gemm && m->fs_n == 1 && !m->fs[0].fork && m->fs[0].set == 0) {
            const size_t na = (size_t)n * m->heads * m->head_dim;
            float *ref = (float *)malloc(na * sizeof(float));
            float *scr2 = (float *)malloc((size_t)FA_PARTS * G * (pos + n) * sizeof(float));
            struct fa_job f2 = fj;
            f2.scr = scr2;
            par_run(m, fa_heads_part, &f2);
            memcpy(ref, att, na * sizeof(float));
            par_run(m, fa_gemm_part, &fj);
            double e = 0, r = 0;
            for (size_t i = 0; i < na; i++)
                e += (att[i] - ref[i]) * (double)(att[i] - ref[i]), r += (double)ref[i] * ref[i];
            fprintf(stderr, "FACHK n %d pos %d: rel err %.3g\n", n, pos, sqrt(e / (r + 1e-30)));
            free(ref), free(scr2);
        } else
#endif
            par_run(m, gemm ? fa_gemm_part : fa_heads_part, &fj);
    }
    PROF_ADD(m, QW_P_ATTN);
    PROF_RE(m);
    m->matmul(m->matmul_ctx, &L->o, att, n, m->buf2);
    PROF_ADD(m, QW_P_MATMUL);
}

static void mlp(qw_model *m, const qw_layer *L, int n) {
    const int F = m->ffn;
    float *gu = m->buf0, *h = m->buf1;
    {
        PROF_T0(m);
        m->matmul(m->matmul_ctx, &L->mlp_gu, m->xn, n, gu);
        PROF_ADD(m, QW_P_MATMUL);
    }
    {
        PROF_T0(m);
        if (n >= 8) { /* one dispatch, tokens in parts (each row the same silu_vec call as below) */
            struct silu_rows_job rj = {h, gu, n, F};
            par_run(m, silu_rows_part, &rj);
        } else
            for (int t = 0; t < n; t++) {
                struct silu_job sj = {h + (size_t)t * F, gu + (size_t)t * 2 * F, gu + (size_t)t * 2 * F + F, F};
                par_run(m, silu_part, &sj);
            }
        PROF_ADD(m, QW_P_MLPACT);
    }
    PROF_T0(m);
    m->matmul(m->matmul_ctx, &L->mlp_down, h, n, m->buf2);
    PROF_ADD(m, QW_P_MATMUL);
}

/* one decoder layer on m->x (n tokens): attention (full or linear) and the MLP, each with its residual */
/* x += add (optional), then xn = rmsnorm(x) (optional), tokens in parts -- the same per-token operations */
struct resnorm_job {
    qw_model *m;
    const float *add, *nw;
    int n;
};
static void resnorm_part(void *c, int part, int nparts) {
    const struct resnorm_job *j = (const struct resnorm_job *)c;
    qw_model *m = j->m;
    const int Hd = m->hidden;
    for (int t = j->n * part / nparts; t < j->n * (part + 1) / nparts; t++) {
        float *x = m->x + (size_t)t * Hd;
        if (j->add)
            for (int i = 0; i < Hd; i++)
                x[i] += j->add[(size_t)t * Hd + i];
        if (j->nw)
            rmsnorm(m->xn + (size_t)t * Hd, x, j->nw, Hd, m->eps, 1);
    }
}

static void decoder_layer(qw_model *m, const qw_layer *L, int li, float *kc, float *vc, int n, int pos) {
    {
        struct resnorm_job rj = {m, NULL, (const float *)L->in_norm.data, n};
        par_run(m, resnorm_part, &rj);
    }
    if (L->full)
        full_attn(m, L, li, kc, vc, n, pos);
    else
        linear_attn(m, li, n);
    {
        struct resnorm_job rj = {m, m->buf2, (const float *)L->post_norm.data, n};
        par_run(m, resnorm_part, &rj);
    }
    mlp(m, L, n);
    {
        struct resnorm_job rj = {m, m->buf2, NULL, n};
        par_run(m, resnorm_part, &rj);
    }
}

/* the forward's token layout (m->fs / tok_*): m->nsegs segments, or one continuing segment of set 0 at pos.
 * Forks of one set get cache rows one after the other from their position. -1: an invalid table. */
static int fwd_layout(qw_model *m, int n, int pos) {
    if (m->nsegs <= 0) {
        m->fs_n = 1, m->fs[0] = (qw_seg){0, pos, n, 0};
    } else {
        if (m->nsegs > QW_MAX_SEGS || m->ckpt_t >= 0 || m->dn_chunk <= 0 || m->conv_k != 4)
            return -1;
        m->fs_n = m->nsegs;
        memcpy(m->fs, m->segs, sizeof(qw_seg) * (size_t)m->nsegs);
    }
    int t = 0;
    for (int g = 0; g < m->fs_n; g++) {
        const qw_seg *sg = &m->fs[g];
        if (sg->set < 0 || sg->set >= m->nsets || sg->len < 1 || sg->pos < 0)
            return -1;
        int row = sg->pos;
        for (int h = 0; h < g; h++) /* forks of the same set: rows after each other */
            if (m->fs[h].set == sg->set) {
                if (!m->fs[h].fork || !sg->fork || m->fs[h].pos != sg->pos)
                    return -1; /* a set continued twice, or continued and forked, in one forward */
                row += m->fs[h].len;
            }
        if (row + sg->len > m->max_ctx)
            return -1;
        m->fs_t0[g] = t, m->fs_row[g] = row;
        for (int i = 0; i < sg->len; i++, t++)
            m->tok_seg[t] = g, m->tok_pos[t] = sg->pos + i, m->tok_row[t] = row + i;
    }
    m->fs_t0[m->fs_n] = t;
    return t == n ? 0 : -1;
}

int qw_forward_ex(qw_model *m, const int *tok, int n, int pos, int nlog, int ckpt_t) {
    const int Hd = m->hidden;
    const size_t kvd = (size_t)m->kv_heads * m->head_dim;
    if (n > m->max_batch || (m->nsegs <= 0 && pos + n > m->max_ctx) || nlog < 1 || nlog > QW_MAX_LOG || nlog > n)
        return -1;
    m->ckpt_t = ckpt_t;
    if (fwd_layout(m, n, pos)) {
        m->ckpt_t = -1;
        return -1;
    }
    for (int t = 0; t < n; t++)
        embed_row(m, tok[t], m->x + (size_t)t * Hd);
    for (int li = 0; li < m->layers; li++) {
        const size_t off = (size_t)m->slot[li] * m->max_ctx * kvd;
        decoder_layer(m, &m->layer[li], li, m->kcache + off, m->vcache + off, n, pos);
    }
    m->ckpt_t = -1;
    memcpy(m->hid_pre, m->x, sizeof(float) * (size_t)n * Hd);
    for (int t = 0; t < n; t++)
        rmsnorm(m->hid + (size_t)t * Hd, m->x + (size_t)t * Hd, (const float *)m->final_norm.data, Hd, m->eps, 1);
    if (!m->no_lm) {
        PROF_T0(m);
        m->matmul(m->matmul_ctx, &m->lm_head, m->hid + (size_t)(n - nlog) * Hd, nlog, m->logits);
        PROF_ADD(m, QW_P_LM);
    }
    return 0;
}

int qw_forward(qw_model *m, const int *tok, int n, int pos) { return qw_forward_ex(m, tok, n, pos, 1, -1); }

void qw_commit(qw_model *m) {
    for (int i = 0; i < m->n_la; i++)
        m->la_cur[i] ^= 1;
}

struct rp_job {
    qw_model *m;
    int sl, j;
    qw_state_t *Slive, *Sspec;
    float *Gspec;
};

/* qw_commit_partial for a range of value heads: the forward's updates of the j kept tokens, in its order */
static void replay_part(void *c, int part, int nparts) {
    const struct rp_job *J = (const struct rp_job *)c;
    const qw_model *m = J->m;
    const int kd = m->la_kd, vd = m->la_vd, kh = m->la_kh, vh = m->la_vh, keyd = kh * kd, vald = vh * vd;
    for (int h = vh * part / nparts; h < vh * (part + 1) / nparts; h++) {
        const int hk = h / (vh / kh);
        for (int r = 0; r < J->j; r++) {
            const size_t rbase = (size_t)J->sl * QW_MAX_SPEC + r;
            const float *rk = m->rec_k + rbase * keyd, *rkv = m->rec_kv + rbase * vald;
            const float *rsig = m->rec_sig + rbase * vh, *rkeep = m->rec_keep + rbase * vh;
            const qw_state_t *Si = (r == 0 ? J->Slive : J->Sspec) + (size_t)h * kd * vd;
            dn_update(J->Sspec + (size_t)h * kd * vd, Si, rk + hk * kd, rkv + (size_t)h * vd, rsig[h], rkeep[h], kd,
                      vd);
            J->Gspec[h] = rsig[h];
        }
    }
}

void qw_commit_partial(qw_model *m, int j, int nspec) {
    if (j >= nspec) {
        qw_commit(m);
        return;
    }
    qw_rollback(m); /* the conv state back to the checkpoint, the live bank = the state after it */
    if (j <= 0)
        return;
    const int kd = m->la_kd, vd = m->la_vd, kh = m->la_kh, vh = m->la_vh, K = m->conv_k;
    const int keyd = kh * kd, vald = vh * vd, convc = 2 * keyd + vald;
    const size_t ssz = (size_t)vh * kd * vd, bank = (size_t)m->n_la * ssz, gbank = (size_t)m->n_la * vh;
    for (int li = 0; li < m->layers; li++) {
        if (m->layer[li].full)
            continue;
        const int sl = m->slot[li], cur = m->la_cur[sl];
        qw_state_t *Slive = m->la_state + cur * bank + (size_t)sl * ssz,
                   *Sspec = m->la_state + (1 - cur) * bank + (size_t)sl * ssz;
        float *Gspec = m->la_sigma + (1 - cur) * gbank + (size_t)sl * vh;
        float *cs = m->conv_state + (size_t)sl * convc * (K - 1);
        {
            struct rp_job rj = {m, sl, j, Slive, Sspec, Gspec};
            par_run(m, replay_part, &rj);
        }
        for (int r = 0; r < j; r++) {
            const size_t rbase = (size_t)sl * QW_MAX_SPEC + r;
            const float *in = m->rec_in + rbase * convc; /* the conv state: shift the token's input in */
            for (int c = 0; c < convc; c++) {
                float *st = cs + (size_t)c * (K - 1);
                for (int q = 0; q < K - 2; q++)
                    st[q] = st[q + 1];
                st[K - 2] = in[c];
            }
        }
    }
    qw_commit(m);
}

void qw_rollback(qw_model *m) { /* the live DeltaNet bank still holds the state after ckpt_t */
    const size_t convc = (size_t)2 * m->la_kh * m->la_kd + (size_t)m->la_vh * m->la_vd;
    memcpy(m->conv_state, m->conv_ckpt, sizeof(float) * (size_t)m->n_la * convc * (m->conv_k - 1));
}

/* MTP (Qwen3-Next style): x = fc([norm_e(embed(next token)), norm_h(hidden)]), one full-attention decoder
 * layer with its own KV cache, the MTP norm, the shared lm_head */
int qw_mtp(qw_model *m, const int *tok, const float *hid, int n, int pos, int want) {
    const int Hd = m->hidden;
    if (!m->mtp || n > m->max_batch || pos + n > m->max_ctx || pos < 0)
        return -1;
    float *cat = m->buf1; /* [n][2 Hd] */
    for (int t = 0; t < n; t++) {
        embed_row(m, tok[t], m->xn);
        rmsnorm(cat + (size_t)t * 2 * Hd, m->xn, (const float *)m->mtp_norm_e.data, Hd, m->eps, 1);
        rmsnorm(cat + (size_t)t * 2 * Hd + Hd, hid + (size_t)t * Hd, (const float *)m->mtp_norm_h.data, Hd, m->eps, 1);
    }
    m->matmul(m->matmul_ctx, &m->mtp_fc, cat, n, m->x);
    const int ns = m->nsegs;
    m->nsegs = 0;
    fwd_layout(m, n, pos); /* a plain pass over the MTP layer's own cache */
    m->nsegs = ns;
    decoder_layer(m, &m->mtp_layer, -1, m->mtp_k, m->mtp_v, n, pos);
    if (!want)
        return 0;
    rmsnorm(m->xn, m->x + (size_t)(n - 1) * Hd, (const float *)m->mtp_norm.data, Hd, m->eps, 1);
    qw_mat lm = m->lm_head; /* a draft vocabulary: the first rows (whole 4096-row launches) of lm_head */
    if (m->mtp_vocab > 0 && m->mtp_vocab < lm.rows) {
        lm.rows = (m->mtp_vocab + 4095) / 4096 * 4096;
        lm.prow = lm.rows;
    }
    m->matmul(m->matmul_ctx, &lm, m->xn, 1, m->mlogits);
    return qw_token(m, m->mlogits, lm.rows);
}

int qw_token(const qw_model *m, const float *logits, int rows) {
    const int i = qw_argmax(logits, rows);
    return m->lm_perm ? m->lm_perm[i] : i;
}

int qw_argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return b;
}

static int is_stop(int t, const int *stop, int nstop) {
    for (int i = 0; i < nstop; i++)
        if (t == stop[i])
            return 1;
    return 0;
}

int qw_generate(qw_model *m, const int *prompt, int n, int ngen, int spec, const int *stop, int nstop, qw_emit_fn emit,
                void *ctx, double (*now)(void), qw_gen_stats *st) {
    const int Hd = m->hidden, B = m->max_batch;
    float *last = (float *)malloc(sizeof(float) * Hd);
    memset(st, 0, sizeof *st);
    spec = spec && m->mtp;
    double t0 = now ? now() : 0;
    int pos = 0;
    for (int i = 0; i < n; i += B) {
        const int nb = n - i < B ? n - i : B;
        if (qw_forward_ex(m, prompt + i, nb, i, 1, -1))
            return -1;
        const int pairs = n - i - 1 < nb ? n - i - 1 : nb; /* MTP cache: (next token, this hidden) */
        if (spec && pairs > 0)
            qw_mtp(m, prompt + i + 1, m->mtp_hid_pre ? m->hid_pre : m->hid, pairs, i + m->mtp_pos_off, 0);
        if (i + nb == n)
            memcpy(last, (m->mtp_hid_pre ? m->hid_pre : m->hid) + (size_t)(nb - 1) * Hd, sizeof(float) * Hd);
    }
    pos = n;
    double t1 = now ? now() : 0;
    st->prefill_s = t1 - t0;
    int t = qw_token(m, m->logits, m->vocab);
    emit(ctx, t), st->emitted++;
    while (st->emitted < ngen && !is_stop(t, stop, nstop)) {
        st->steps++;
        if (!spec) {
            if (qw_forward_ex(m, &t, 1, pos++, 1, -1))
                break;
            t = qw_token(m, m->logits, m->vocab);
            emit(ctx, t), st->emitted++;
            continue;
        }
        /* k drafts: the MTP chained on its own output hidden (pre-norm), then one verify pass over [t, d1..dk] */
        const int k = m->spec_k < 1 ? 1 : m->spec_k > QW_MAX_SPEC ? QW_MAX_SPEC : m->spec_k;
        int toks[QW_MAX_SPEC + 1];
        float *dh = m->hid_pre + (size_t)(B - 1) * Hd; /* scratch row for the chained hidden (B >= 2) */
        toks[0] = t;
        const float *hsrc0 = last;
        int nd = 0;
        for (int i = 0; i < k && pos + 1 + i <= m->max_ctx; i++) {
            toks[1 + i] = qw_mtp(m, &toks[i], hsrc0, 1, pos - 1 + i + m->mtp_pos_off, 1);
            memcpy(dh, m->x, sizeof(float) * Hd); /* the MTP layer's output: the next draft's hidden */
            hsrc0 = dh;
            nd++;
        }
        st->drafted += nd;
        if (pos + 1 + nd > m->max_ctx || qw_forward_ex(m, toks, 1 + nd, pos, 1 + nd, 0))
            break;
        const float *hsrc = m->mtp_hid_pre ? m->hid_pre : m->hid;
        int j = 0, stopped = 0;
        while (j < nd && qw_token(m, m->logits + (size_t)j * m->vocab, m->vocab) == toks[1 + j]) {
            j++;
            st->accepted++;
            emit(ctx, toks[j]), st->emitted++;
            if (is_stop(toks[j], stop, nstop) || st->emitted >= ngen) {
                stopped = 1;
                break;
            }
        }
        if (stopped)
            break;
        qw_commit_partial(m, j, nd); /* the state after token j of the pass */
        t = qw_token(m, m->logits + (size_t)j * m->vocab, m->vocab);
        memcpy(last, hsrc + (size_t)j * Hd, sizeof(float) * Hd);
        pos += j + 1;
        emit(ctx, t), st->emitted++;
    }
    st->decode_s = (now ? now() : 0) - t1;
    free(last);
    return 0;
}
