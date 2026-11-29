/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* Open-Jev 9B on the baremetal A78 + AIE (milestone J2: the qwen engine, weight matmuls as qwen_gemv launches on
 * the 4 x 4 mesh). The weight blob (jev9b.qwb, Open-Jev's LoRA merged into Qwen3.5-9B) is already in DDR_LOW1
 * at QW_SEGS (qwen_board.py load). The candidate sequences come from jev_prompts.h (generated:
 * jev_lens[], jev_toks[]), the head from jev_head.h (jev_export.py head --header). Prints per sequence
 *   JEV S <i> <len> <score> <seconds>
 * and JEV PERF <tokens> <seconds> <tok/s>. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jev_engine.h"
#include "jev_head.h"    /* static const jev_head JEV_HEAD */
#include "jev_prompts.h" /* static const int jev_lens[], jev_toks[] */
#include "qwen_aie.h"
#include "qwen_smp.h"
#ifndef QW_WORKERS
#define QW_WORKERS 6 /* worker A78 cores for the CPU parts (0: single core) */
#endif
#ifdef JEV_PREFILL
#include "jev_aie.h"
extern "C" void jev_prefill_launch(int8_t *w, int8_t *x, int8_t *y);
extern "C" long jev_prefill_put_x(const int8_t *x, int8_t *dst);
extern "C" long jev_prefill_x_bytes(void);
extern "C" long jev_prefill_w_bytes(void);
void __Runtime_plan_ahead(int n);
#endif
#include "xil_cache.h"
#include "xiltimer.h"
#include "xtimer_config.h"

#ifndef JEV_PREFILL
extern "C" void qwen_gemv_launch(int8_t *w, int8_t *x, int8_t *y);
#endif
int __Runtime_buffer_device_only(void *ptr, size_t size);

#ifndef QW_SEGS
#define QW_SEGS 0x800000000ULL, 0x870000000ULL, 0x8E0000000ULL
#endif
static const uintptr_t qw_segs[] = {QW_SEGS};
#define QW_NSEG ((int)(sizeof qw_segs / sizeof qw_segs[0]))
#ifndef QW_CTX
#define QW_CTX 4096
#endif
#ifndef QW_BATCH
#ifdef JEV_PREFILL
#define QW_BATCH 320 /* JA_MT: a candidate sequence (<= 320 tokens) is one forward, one launch per weight slice */
#else
#define QW_BATCH 32
#endif
#endif

#ifdef JEV_PREFILL
static ja_ctx p; /* the prefill matmul's context */
#endif
static double now_s(void) {
    XTime t;
    XTime_GetTime(&t);
    return (double)t / (double)COUNTS_PER_SECOND;
}
void qw_dcache_invalidate(intptr_t adr, intptr_t len) { Xil_DCacheInvalidateRange((INTPTR)adr, (INTPTR)len); }
void qw_dcache_flush(intptr_t adr, intptr_t len) { Xil_DCacheFlushRange((INTPTR)adr, (INTPTR)len); }

static size_t blob_size(const uint8_t *b) {
    const struct qw_header *h = (const struct qw_header *)b;
    const struct qw_tensor_ent *e = (const struct qw_tensor_ent *)(b + h->table_off);
    size_t end = 0;
    for (uint32_t i = 0; i < h->n_tensors; i++)
        if (e[i].offset + e[i].bytes > end)
            end = e[i].offset + e[i].bytes;
    return end;
}

/* open the blob from DDR and route every weight matmul to the AIE (the qwen app's setup, src/APP/qwen/board) */
static int open_model(qw_model *m, qa_ctx *actx) {
    const uint8_t *blob = (const uint8_t *)qw_segs[0];
    const size_t seg = (size_t)((const struct qw_header *)blob)->ints[QWC_SEG_MB] << 20;
    const size_t total = (blob_size(blob) + 63) & ~(size_t)63;
    const void *segv[QW_NSEG];
    char err[160];
    for (int i = 0; i < QW_NSEG; i++)
        segv[i] = (const void *)qw_segs[i];
    if (qw_open_seg(m, segv, QW_NSEG, QW_CTX, QW_BATCH, err, sizeof err)) {
        printf("JEV ERROR %s\r\n", err);
        return -1;
    }
    for (int i = 0; i < QW_NSEG && (size_t)i * seg < total; i++) /* weights are never written: no cache work */
        __Runtime_buffer_device_only((void *)qw_segs[i], total - i * seg < seg ? total - i * seg : seg);
#ifdef JEV_PREFILL /* the prefill blob (tools/jev_prefill_blob.py) on the prefill kernel (libjev_prefill_lib.a) */
    {
        /* every launch on its own: x is rewritten in place between launches, and launch-ahead credits let the
         * shim read the next launch's x before it is written (scores wrong, the self-test never saw it) */
        __Runtime_plan_ahead(1);
        p.launch = jev_prefill_launch;
        p.put_x = jev_prefill_put_x;
        p.img_stride = (jev_prefill_w_bytes() + 16383) & ~16383L;
        p.xlog = (int8_t *)aligned_alloc(64, JA_XLOG);
        p.xbuf = (int8_t *)aligned_alloc(16384, (jev_prefill_x_bytes() + 16383) & ~16383L);
        p.ybuf = (float *)aligned_alloc(64, JA_YB);
        __Runtime_buffer_device_only(p.xbuf, jev_prefill_x_bytes());
        __Runtime_buffer_device_only(p.ybuf, JA_YB);
        p.now = now_s;
        m->matmul = jev_matmul_aie, m->matmul_ctx = &p;
#if QW_WORKERS > 0 /* the other A78 clusters' cores: DeltaNet heads, a / b, MLP activation, the x quantization */
        {
            const int nw = qw_smp_init(QW_WORKERS);
            printf("JEV SMP %d worker core(s)\r\n", nw);
            if (nw > 0)
                m->par = qw_smp_run, p.par = qw_smp_run;
        }
#endif
        m->now = now_s;
        (void)actx;
        printf(
            "JEV model %d layers, hidden %d, blob %.2f GB, AIE prefill kernel (%d tokens per launch, image %ld B)\r\n",
            m->layers, m->hidden, total / 1e9, JA_MT, p.img_stride);
        return 0;
    }
#else
    actx->launch = qwen_gemv_launch;
    actx->xbuf = (int8_t *)aligned_alloc(64, QA_XCOPIES * QA_XB);
    memset(actx->xbuf, 0, QA_XCOPIES * QA_XB);
    actx->ybuf = (float *)aligned_alloc(64, QA_YB);
    actx->xcached = actx->ycached = 1;
    __Runtime_buffer_device_only(actx->xbuf, QA_XCOPIES * QA_XB);
    __Runtime_buffer_device_only(actx->ybuf, QA_YB);
    actx->now = now_s;
    m->matmul = qw_matmul_aie, m->matmul_ctx = actx;
    m->now = now_s;
    printf("JEV model %d layers, hidden %d, blob %.2f GB, AIE qwen_gemv (%d tokens per launch)\r\n", m->layers,
           m->hidden, total / 1e9, QA_M);
#endif
    return 0;
}

int main(void) {
    static qw_model m;
    static qa_ctx actx;
    if (open_model(&m, &actx))
        return 1;
#ifdef JEV_NSEQ
    const int nseq = JEV_NSEQ;
#else
    const int nseq = (int)(sizeof jev_lens / sizeof jev_lens[0]);
#endif
    size_t off = 0, ntok = 0;
    const double t_all = now_s();
    for (int i = 0; i < nseq; i++) {
        float s = NAN;
        const double t0 = now_s();
        const int rc = jev_score(&m, &JEV_HEAD, jev_toks + off, jev_lens[i], &s);
        printf("JEV S %d %d %.6f %.3f%s\r\n", i, jev_lens[i], s, now_s() - t0, rc ? " FAIL" : "");
        off += (size_t)jev_lens[i], ntok += (size_t)jev_lens[i];
    }
    const double dt = now_s() - t_all;
    printf("JEV PERF %zu %.3f %.1f\r\n", ntok, dt, ntok / dt);
#ifdef JEV_PREFILL
    printf("JEV AIE %ld launches, %.3f s in launches, %.3f s x prep / y scatter, %.3f s rest of the engine\r\n",
           p.launches, p.aie_s, p.cpu_s, dt - p.aie_s - p.cpu_s);
#endif
    return 0;
}
