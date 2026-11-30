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
/* the workload: jev_prompts.h, or JEV_REPEAT copies of it (a larger set of questions for the stream mode) */
static const int *g_lens = jev_lens, *g_toks = jev_toks;
#ifdef JEV_PREFILL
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

#if defined(JEV_PREFILL) && defined(JEV_STREAMS) && QW_WORKERS >= 6
/* Two streams: two independent groups of questions, each a model of its own (shared weights) driven by a worker
 * core with two more workers as its pool, while core 0 only serves the AIE launches both streams request. One
 * stream's A78 work (DeltaNet, attention, ...) then overlaps the other's launches. */
struct jev_req {
    volatile int pending, done;
    int8_t *w, *x, *y;
};
static struct jev_req s_req[2];
static volatile int s_running[2];
static void remote_launch(int s, int8_t *w, int8_t *x, int8_t *y) {
    struct jev_req *r = &s_req[s];
    r->w = w, r->x = x, r->y = y, r->done = 0;
    __asm__ volatile("dmb ish" ::: "memory");
    r->pending = 1;
    while (!r->done)
        __asm__ volatile("yield");
    __asm__ volatile("dmb ish" ::: "memory");
}
static void launch_s0(int8_t *w, int8_t *x, int8_t *y) { remote_launch(0, w, x, y); }
static void launch_s1(int8_t *w, int8_t *x, int8_t *y) { remote_launch(1, w, x, y); }
static void par_s0(void (*fn)(void *, int, int), void *ctx) { qw_smp_run_on(1, 2, fn, ctx); } /* driver: worker 0 */
static void par_s1(void (*fn)(void *, int, int), void *ctx) { qw_smp_run_on(4, 2, fn, ctx); } /* driver: worker 3 */

struct jev_stream {
    qw_model *m;
    const int *tok, *lens;
    int nseq, rc, nfw;
    float *score;
    long comp;
};
static void stream_job(void *c, int part, int nparts) {
    (void)part, (void)nparts;
    struct jev_stream *S = (struct jev_stream *)c;
    S->rc = jev_score_packed(S->m, &JEV_HEAD, S->tok, S->lens, S->nseq, S->score, &S->comp, &S->nfw);
    __asm__ volatile("dmb ish" ::: "memory");
    s_running[S->m->part_base / 8] = 0;
}

/* split the questions (triples of equal length, else single sequences) over two streams, balancing the tokens the
 * model will run; returns 0 and prints the scores, -1 to fall back */
static ja_ctx s_pc[2];
static int run_streams(qw_model *m0, int nseq, size_t *ntok, size_t *computed) {
    static qw_model m1;
    qw_model *ms[2] = {m0, &m1};
    {
        const uint8_t *blob = (const uint8_t *)qw_segs[0];
        const void *segv[QW_NSEG];
        char err[160];
        for (int i = 0; i < QW_NSEG; i++)
            segv[i] = (const void *)qw_segs[i];
        if (qw_open_seg(&m1, segv, QW_NSEG, QW_CTX, QW_BATCH, err, sizeof err)) {
            printf("JEV streams: second model: %s\r\n", err);
            return -1;
        }
        (void)blob;
    }
    for (int s = 0; s < 2; s++) {
        ja_ctx *a = &s_pc[s];
        *a = p; /* launch geometry, put_x, timers */
        a->launch = s ? launch_s1 : launch_s0;
        a->xlog = (int8_t *)aligned_alloc(64, JA_XLOG);
        a->xbuf = (int8_t *)aligned_alloc(16384, (jev_prefill_x_bytes() + 16383) & ~16383L);
        a->ybuf = (float *)aligned_alloc(64, JA_YB);
        a->ybuf2 = NULL, a->post = NULL, a->join = NULL, a->prewait = NULL; /* scatter after each launch */
        a->par = s ? par_s1 : par_s0;
        a->launches = 0, a->aie_s = a->cpu_s = a->prep_s = a->putx_s = a->scat_s = 0;
        __Runtime_buffer_device_only(a->xbuf, jev_prefill_x_bytes());
        __Runtime_buffer_device_only(a->ybuf, JA_YB);
        jev_aie_init(a, jev_prefill_x_bytes());
        qw_model *mm = ms[s];
        mm->matmul = jev_matmul_aie, mm->matmul_ctx = a;
        mm->par = s ? par_s1 : par_s0, mm->now = now_s, mm->dn_chunk = JEV_DN_CHUNK, mm->part_base = 8 * s;
        if (qw_enable_sets(mm)) {
            printf("JEV streams: no memory for the state sets\r\n");
            return -1;
        }
    }
    /* questions -> streams, greedily by the tokens they run (prompt once + the candidates' suffixes) */
    static int qfirst[64], qn[64], qstream[64];
    static size_t qcost[64];
    int nq = 0;
    size_t off = 0, load[2] = {0, 0};
    for (int i = 0; i < nseq && nq < 64;) {
        const int n = g_lens[i];
        int ns = 1;
        if (i + 3 <= nseq && g_lens[i + 1] == n && g_lens[i + 2] == n && jev_shared_prefix(g_toks + off, 3, n) > 0)
            ns = 3;
        const int np = ns > 1 ? jev_shared_prefix(g_toks + off, 3, n) : n - 1;
        qfirst[nq] = i, qn[nq] = ns, qcost[nq] = (size_t)np + (size_t)ns * (n - np), qstream[nq] = -1, nq++;
        off += (size_t)ns * n, i += ns;
    }
    for (int k = 0; k < nq; k++) { /* largest first, each to the lighter stream (LPT) */
        int b = -1;
        for (int q = 0; q < nq; q++)
            if (qstream[q] < 0 && (b < 0 || qcost[q] > qcost[b]))
                b = q;
        qstream[b] = load[1] < load[0];
        load[qstream[b]] += qcost[b];
    }
    static struct jev_stream st[2];
    static float scs[2][64];
    static int map[2][64]; /* stream sequence -> golden index */
    for (int s = 0; s < 2; s++) {
        size_t tl = 0;
        int ns = 0;
        for (int q = 0; q < nq; q++)
            if (qstream[q] == s)
                for (int k = 0; k < qn[q]; k++)
                    tl += (size_t)g_lens[qfirst[q] + k];
        int *tok = (int *)malloc(sizeof(int) * (tl + 1)), *lens = (int *)malloc(sizeof(int) * 64);
        size_t o = 0;
        for (int q = 0; q < nq; q++) {
            if (qstream[q] != s)
                continue;
            size_t go = 0;
            for (int i = 0; i < qfirst[q]; i++)
                go += (size_t)g_lens[i];
            for (int k = 0; k < qn[q]; k++) {
                const int g = qfirst[q] + k;
                memcpy(tok + o, g_toks + go, sizeof(int) * (size_t)g_lens[g]);
                o += (size_t)g_lens[g], go += (size_t)g_lens[g];
                lens[ns] = g_lens[g], map[s][ns] = g, ns++;
            }
        }
        st[s].m = ms[s], st[s].tok = tok, st[s].lens = lens, st[s].nseq = ns, st[s].score = scs[s], st[s].rc = -1;
        printf("JEV stream %d: %d sequences, %zu tokens to run\r\n", s, ns, load[s]);
    }
    __asm__ volatile("dmb ish" ::: "memory");
    s_running[0] = st[0].nseq > 0, s_running[1] = st[1].nseq > 0;
    if (st[0].nseq)
        qw_smp_post_on(0, stream_job, &st[0]);
    if (st[1].nseq)
        qw_smp_post_on(3, stream_job, &st[1]);
    double busy = 0;
    while (s_running[0] || s_running[1]) /* core 0: the launch server */
        for (int s = 0; s < 2; s++)
            if (s_req[s].pending) {
                s_req[s].pending = 0;
                __asm__ volatile("dmb ish" ::: "memory");
                const double t0 = now_s();
                jev_prefill_launch(s_req[s].w, s_req[s].x, s_req[s].y);
                busy += now_s() - t0;
                __asm__ volatile("dmb ish" ::: "memory");
                s_req[s].done = 1;
            }
    if (st[0].nseq)
        qw_smp_join_on(0);
    if (st[1].nseq)
        qw_smp_join_on(3);
    static float sc[64];
    for (int s = 0; s < 2; s++) {
        if (st[s].nseq && st[s].rc) {
            printf("JEV stream %d failed\r\n", s);
            return -2;
        }
        for (int i = 0; i < st[s].nseq; i++)
            sc[map[s][i]] = scs[s][i];
        *computed += (size_t)st[s].comp;
        printf("JEV stream %d: %d forwards, %ld launches, %.3f s in launches (incl. waiting for the other stream)\r\n",
               s, st[s].nfw, s_pc[s].launches, s_pc[s].aie_s);
    }
    for (int i = 0; i < nseq; i++)
        printf("JEV S %d %d %.6f streamed\r\n", i, g_lens[i], sc[i]), *ntok += (size_t)g_lens[i];
    printf("JEV STREAMS core 0 busy launching %.3f s\r\n", busy);
    return 0;
}
#endif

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
#ifdef JEV_REPEAT
    {
        size_t tt = 0;
        for (int i = 0; i < nseq; i++)
            tt += (size_t)jev_lens[i];
        int *l = (int *)malloc(sizeof(int) * (size_t)nseq * JEV_REPEAT),
            *t = (int *)malloc(sizeof(int) * tt * JEV_REPEAT);
        for (int r = 0; r < JEV_REPEAT; r++) {
            memcpy(l + (size_t)r * nseq, jev_lens, sizeof(int) * (size_t)nseq);
            memcpy(t + (size_t)r * tt, jev_toks, sizeof(int) * tt);
        }
        g_lens = l, g_toks = t, nseq *= JEV_REPEAT;
        printf("JEV workload: %d copies of the golden set, %d sequences\r\n", JEV_REPEAT, nseq);
    }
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
#if defined(JEV_PREFILL) && defined(JEV_STREAMS) && QW_WORKERS >= 6
    if (nseq > 0 && nseq <= 64) {
        const int rc = run_streams(&m, nseq, &ntok, &computed);
        if (rc == 0)
            nseq = 0;
        else if (rc == -2)
            return 1;
    }
#endif
    if (JEV_PACK && JEV_SHARED && nseq > 0) {
        static float sc[64];
        long comp = 0;
        int nfw = 0;
        if (nseq <= 64 && jev_score_packed(&m, &JEV_HEAD, g_toks, g_lens, nseq, sc, &comp, &nfw) == 0) {
            for (int i = 0; i < nseq; i++)
                printf("JEV S %d %d %.6f packed\r\n", i, g_lens[i], sc[i]);
            for (int i = 0; i < nseq; i++)
                ntok += (size_t)g_lens[i];
            computed = (size_t)comp;
            printf("JEV PACKED %d forwards\r\n", nfw);
            nseq = 0; /* done */
        } else
            printf("JEV packed scoring unavailable, one question at a time\r\n");
    }
    for (int i = 0; i < nseq;) {
        const int n = g_lens[i];
        if (JEV_SHARED && i + 3 <= nseq && g_lens[i + 1] == n && g_lens[i + 2] == n) {
            float s3[3];
            const double t0 = now_s();
            const int np = jev_shared_prefix(g_toks + off, 3, n);
            const int rc = np > 0 && np < n ? jev_score_shared(&m, &JEV_HEAD, g_toks + off, 3, np, n - np, s3) : -1;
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
        const int rc = jev_score(&m, &JEV_HEAD, g_toks + off, n, &s);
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
