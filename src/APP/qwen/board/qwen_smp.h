/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/* Worker cores for the baremetal qwen app: the A78 cores of clusters 1..3 (cluster 0's two cores run the netboot
 * supervisor and the app) run parts of a job in parallel with the caller. */
#ifndef QWEN_SMP_H
#define QWEN_SMP_H
#ifdef __cplusplus
extern "C" {
#endif

#define QW_SMP_MAX 6 /* worker cores: A78 #1.0 .. #3.1 */

/* part `part` of `nparts` of a job; parts must not depend on each other */
typedef void (*qw_part_fn)(void *ctx, int part, int nparts);

/* Start (or find already running) up to `want` workers. Returns how many are usable (0: run serially). */
int qw_smp_init(int want);
int qw_smp_workers(void);
/* Run fn(ctx, p, n) for p = 0 .. n - 1, n = workers + 1: part 0 on the caller, the rest on the workers. Returns
 * when all are done. */
void qw_smp_run(qw_part_fn fn, void *ctx);
/* Start fn(ctx, p, n) for p = 0 .. n - 1, n = workers, on the workers only, and return at once: the caller keeps
 * working (e.g. drives an AIE launch) until qw_smp_join(). One job in flight at a time; 0 workers: runs here. */
void qw_smp_post(qw_part_fn fn, void *ctx);
void qw_smp_join(void);
/* A subset of the workers, for callers running at the same time on different cores (each owns its workers):
 * run_on: fn(ctx, p, nw + 1) with part 0 on the caller and parts 1 .. nw on workers w0 .. w0 + nw - 1, returns
 * when all are done; post_on / join_on: fn(ctx, 0, 1) on worker w alone, started and waited for separately. */
void qw_smp_run_on(int w0, int nw, qw_part_fn fn, void *ctx);
void qw_smp_post_on(int w, qw_part_fn fn, void *ctx);
void qw_smp_join_on(int w);

#ifdef __cplusplus
}
#endif
#endif
