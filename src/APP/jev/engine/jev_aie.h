/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* The engine's matmul on the AIE prefill kernel (src/APP/jev/aie/jev_prefill_kernel.cc, the libjev_prefill_lib.a
 * build: 4 x 32 mesh, token rows, int8 x int8 after a per-chunk conversion, JP_M = 80 tokens per mesh row): every
 * Q4G64 matmul of the jev PREFILL blob (tools/jev_prefill_blob.py: each matrix as launch images, one per 4096-row x
 * 4096-K slice) becomes launches of up to JA_MT tokens; K slices are summed on the CPU. */
#ifndef JEV_AIE_H
#define JEV_AIE_H

#include "qwen_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#define JA_G 4              /* token groups = mesh rows */
#define JA_M 80             /* tokens per group (the library's JP_M) */
#define JA_MT (JA_G * JA_M) /* tokens per launch */
#define JA_TB (JA_M / 8)
#define JA_XCB 4160 /* an x block: [64 k-tiles][8 tokens][8 k] int8, then 8 fp32 scales (+ pad) */
#define JA_U 8      /* row blocks per mesh column */
#define JA_ROWS 4096
#define JA_XLOG ((size_t)JA_G * 4 * 2 * JA_TB * JA_XCB) /* the logical x tensor of one launch */
#define JA_YB ((size_t)JA_ROWS * JA_MT * 4)

struct ja_scat { /* one launch's y, to be scattered into the matmul's output */
    const float *ybuf;
    float *y;
    int R, l, s, t0, nt;
};

typedef void (*ja_launch_fn)(int8_t *w, int8_t *x, int8_t *y);

typedef struct {
    ja_launch_fn launch;
    long (*put_x)(const int8_t *x, int8_t *dst); /* jev_prefill_put_x: the plan's DDR order, returns bytes */
    long img_stride;                             /* bytes between launch images in the blob (16 KB aligned) */
    int8_t *xlog, *xbuf;                         /* JA_XLOG; the arranged copy (jev_prefill_x_bytes()) */
    float *ybuf;                                 /* JA_YB, written by the AIE */
    long launches;
    double aie_s, cpu_s;
    double (*now)(void);
    /* optional worker cores (qw_smp_run): the x quantization in parts, by token */
    void (*par)(void (*fn)(void *ctx, int part, int nparts), void *ctx);
    /* optional, with ybuf2: the y scatter of launch i runs on the workers (post .. join) while the calling core
     * drives launch i + 1 into the other y buffer (qw_smp_post / qw_smp_join) */
    void (*post)(void (*fn)(void *ctx, int part, int nparts), void *ctx);
    void (*join)(void);
    float *ybuf2;
    /* optional (__Runtime_set_prewait_hook): the pending scatter is posted from inside the launch, once its host
     * side is done, instead of before it (started before, the workers' memory traffic slows the config writes) */
    void (*prewait)(void (*fn)(void *), void *ctx);
    int posted; /* the hook ran */
    struct ja_scat pend; /* the pending scatter: read by the workers while the caller launches */
    /* set by jev_aie_init when put_x is the identity (the plan streams x in its logical order): the tokens are
     * quantized straight into xbuf, no put_x copy; nor a memset -- a token row past n keeps an old (finite) value
     * whose y rows are never read */
    int x_direct;
    double prep_s, putx_s, scat_s; /* cpu_s split: x quantization, put_x + flush, exposed y scatter / join wait */
} ja_ctx;

/* after launch / put_x / xlog / xbuf are set: probes put_x with a word-tagged buffer, sets x_direct, zeroes xbuf */
void jev_aie_init(ja_ctx *a, long x_bytes);
void jev_matmul_aie(void *ctx, const qw_mat *w, const float *x, int n, float *y);

#ifdef __cplusplus
}
#endif
#endif
