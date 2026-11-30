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
void __Runtime_plan_go_ahead(int n);
void __Runtime_set_prewait_hook(void (*fn)(void *), void *ctx);
void __Runtime_phase_cycles(unsigned long long *cyc, unsigned int *calls);
void __Runtime_wait_io_cycles(unsigned long long *cycles, unsigned int *calls);
void __Runtime_launch_words(unsigned long long *mmio_w, unsigned long long *cp_w, unsigned long long *ph_w,
                            unsigned int *bd_n, unsigned int *rst_n, unsigned long long *miss);
static unsigned long long pmc(void) {
    unsigned long long v;
    __asm__ volatile("mrs %0, pmccntr_el0" : "=r"(v));
    return v;
}
#if defined(JEV_TSEG) || defined(JEV_TSEG2)
extern "C" void jev_tprint(double hz); /* a host.cc with segment timers (debug) */
#endif
void __Runtime_host_split_wait_ticks(unsigned long long *ticks, unsigned int *calls);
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
#ifndef JEV_AHEAD
#define JEV_AHEAD 1
#endif
        __Runtime_plan_ahead(JEV_AHEAD);
#ifndef JEV_GO_AHEAD
#define JEV_GO_AHEAD 8
#endif
        /* the cores' go locks for several launches in one write (a go only lets a core wait for its data) */
        __Runtime_plan_go_ahead(JEV_GO_AHEAD);
        p.launch = jev_prefill_launch;
        p.put_x = jev_prefill_put_x;
        p.img_stride = (jev_prefill_w_bytes() + 16383) & ~16383L;
        p.xlog = (int8_t *)aligned_alloc(64, JA_XLOG);
        p.xbuf = (int8_t *)aligned_alloc(16384, (jev_prefill_x_bytes() + 16383) & ~16383L);
        p.ybuf = (float *)aligned_alloc(64, JA_YB);
        __Runtime_buffer_device_only(p.xbuf, jev_prefill_x_bytes());
        __Runtime_buffer_device_only(p.ybuf, JA_YB);
#ifndef JEV_NOPIPE
        p.ybuf2 = (float *)aligned_alloc(64, JA_YB);
        __Runtime_buffer_device_only(p.ybuf2, JA_YB);
#endif
        p.now = now_s;
        jev_aie_init(&p, jev_prefill_x_bytes());
        printf("JEV buffers xbuf %p ybuf %p ybuf2 %p\r\n", (void *)p.xbuf, (void *)p.ybuf, (void *)p.ybuf2);
        printf("JEV x %s\r\n", p.x_direct ? "quantized in place (the plan streams x in its logical order)" : "put_x");
        m->matmul = jev_matmul_aie, m->matmul_ctx = &p;
#if QW_WORKERS > 0 /* the other A78 clusters' cores: DeltaNet heads, a / b, MLP activation, the x quantization */
        {
            const int nw = qw_smp_init(QW_WORKERS);
            printf("JEV SMP %d worker core(s)\r\n", nw);
            if (nw > 0)
                m->par = qw_smp_run, p.par = qw_smp_run, p.post = qw_smp_post, p.join = qw_smp_join;
#ifndef JEV_NOPREWAIT
            p.prewait = __Runtime_set_prewait_hook;
#endif
        }
#endif
        m->now = now_s;
#ifndef JEV_DN_CHUNK
#define JEV_DN_CHUNK 64
#endif
        m->dn_chunk =
            JEV_DN_CHUNK; /* the DeltaNet heads as chunk matrix products (qwen_engine.c dn_heads_chunk_part) */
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
    int nseq = JEV_NSEQ;
#else
    int nseq = (int)(sizeof jev_lens / sizeof jev_lens[0]);
#endif
    size_t off = 0, ntok = 0;
    const double t_all = now_s();
    const unsigned long long pc_all = pmc();
#ifndef JEV_SHARED
#define JEV_SHARED 1 /* a question's candidates share their prompt: run it once (jev_score_shared) */
#endif
    size_t computed = 0; /* tokens the model actually ran (the shared prefix once per question) */
#ifndef JEV_PACK
#define JEV_PACK 1 /* several questions per forward (jev_score_packed) */
#endif
    if (JEV_PACK && JEV_SHARED) {
        static float sc[64];
        long comp = 0;
        int nfw = 0;
        if (nseq <= 64 && jev_score_packed(&m, &JEV_HEAD, jev_toks, jev_lens, nseq, sc, &comp, &nfw) == 0) {
            for (int i = 0; i < nseq; i++)
                printf("JEV S %d %d %.6f packed\r\n", i, jev_lens[i], sc[i]);
            for (int i = 0; i < nseq; i++)
                ntok += (size_t)jev_lens[i];
            computed = (size_t)comp;
            printf("JEV PACKED %d forwards\r\n", nfw);
            nseq = 0; /* done */
        } else
            printf("JEV packed scoring unavailable, one question at a time\r\n");
    }
    for (int i = 0; i < nseq;) {
        const int n = jev_lens[i];
        if (JEV_SHARED && i + 3 <= nseq && jev_lens[i + 1] == n && jev_lens[i + 2] == n) {
            float s3[3];
            const double t0 = now_s();
            const int np = jev_shared_prefix(jev_toks + off, 3, n);
            const int rc = np > 0 && np < n ? jev_score_shared(&m, &JEV_HEAD, jev_toks + off, 3, np, n - np, s3) : -1;
            if (rc == 0) {
                const double dt = now_s() - t0;
                for (int k = 0; k < 3; k++)
                    printf("JEV S %d %d %.6f %.3f shared prefix %d\r\n", i + k, n, s3[k], dt / 3, np);
                off += (size_t)3 * n, ntok += (size_t)3 * n, computed += (size_t)np + 3 * (size_t)(n - np), i += 3;
                continue;
            }
        }
        float s = NAN;
        const double t0 = now_s();
        const int rc = jev_score(&m, &JEV_HEAD, jev_toks + off, n, &s);
        printf("JEV S %d %d %.6f %.3f%s\r\n", i, n, s, now_s() - t0, rc ? " FAIL" : "");
        off += (size_t)n, ntok += (size_t)n, computed += (size_t)n, i++;
    }
    const double dt = now_s() - t_all;
    printf("JEV PERF %zu %.3f %.1f\r\n", ntok, dt, ntok / dt);
    printf("JEV TOKENS %zu candidate tokens scored, %zu computed (%.1f computed tok/s)\r\n", ntok, computed,
           computed / dt);
#ifdef JEV_PREFILL
    printf("JEV AIE %ld launches, %.3f s in launches, %.3f s x prep / y scatter, %.3f s rest of the engine\r\n",
           p.launches, p.aie_s, p.cpu_s, dt - p.aie_s - p.cpu_s);
    {
        static const char *pn[QW_P_N] = {"matmul", "ab", "deltanet", "attn",   "mlpact",
                                         "norm",   "lm", "dnconv",   "dnheads"};
        printf("JEV PROF");
        for (int k = 0; k < QW_P_N; k++)
            printf(" %s %.3f", pn[k], m.prof[k]);
        printf("\r\n");
    }
    {
        unsigned long long wt = 0;
        unsigned int wc = 0;
        __Runtime_host_split_wait_ticks(&wt, &wc);
        printf("JEV LAUNCH wait_io %.3f s in %u waits (%.1f us each); host side of the launches %.3f s\r\n",
               (double)wt / COUNTS_PER_SECOND, wc, wc ? (double)wt / COUNTS_PER_SECOND / wc * 1e6 : 0.0,
               p.aie_s - (double)wt / COUNTS_PER_SECOND);
    }
#ifdef JEV_PHASES /* a library built with aiehlc.sh --profiling: the launches' host phases */
    {
        const double hz = (double)(pmc() - pc_all) / (now_s() - t_all);
        unsigned long long cyc[4], wcy, mm, cp, phw[4], miss;
        unsigned int calls[4], wn, bdn, rstn;
        __Runtime_phase_cycles(cyc, calls);
        __Runtime_wait_io_cycles(&wcy, &wn);
        __Runtime_launch_words(&mm, &cp, phw, &bdn, &rstn, &miss);
        static const char *ph[4] = {"kload", "bdcfg", "coreen", "startio"};
        printf("JEV PHASES (pmccntr %.0f MHz)", hz / 1e6);
        for (int i = 0; i < 4; i++)
            printf(" %s %.3f s / %u calls / %llu words", ph[i], cyc[i] / hz, calls[i], phw[i]);
#ifdef JEV_TSEG
        jev_tprint(hz);
#endif
        printf(" wait_io %.3f s / %u; mmio words %llu, ctrl-packet words %llu, bd %u\r\n", wcy / hz, wn, mm, cp, bdn);
    }
#endif
#ifdef JEV_TSEG2 /* host.cc segment timers on the generic timer (debug) */
    jev_tprint((double)COUNTS_PER_SECOND);
#endif
#ifdef JEV_PREP_CHECK
    {
        extern long jev_prep_mismatch, jev_prep_checked;
        printf("JEV PREPCHECK %ld mismatches of %ld\r\n", jev_prep_mismatch, jev_prep_checked);
    }
#endif
    printf("JEV CPU x quantize %.3f s, put_x + flush %.3f s, y scatter not hidden %.3f s (%s)\r\n", p.prep_s, p.putx_s,
           p.scat_s, p.ybuf2 ? "scatter overlaps the next launch" : "serial");
#endif
    return 0;
}
