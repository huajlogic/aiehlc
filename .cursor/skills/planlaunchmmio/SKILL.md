---
name: planlaunchmmio
description: A persistent dataflow-plan launch is slower in the application than in its self-test (e.g. 0.41 vs 0.37 ms), or slower when the tensor's DDR address changes between launches (double-buffered output, 0.5 ms more per launch on a column-gathered 4 x 32 output); per-launch register writes (shim BD rewrite, channel starts, go locks); AIEHLC_PLAN_AHEAD / __Runtime_plan_ahead / __Runtime_plan_go_ahead; launch-ahead gives wrong results for an input rewritten in place; a wider mesh that measures "no faster".
---

# Per-launch register writes of a persistent plan

## Symptom

- A persistent dataflow-plan kernel measures X ms per launch in its self-test and X + 0.03..0.05 ms in the
  application that launches it on a stream of different buffers (the Qwen GEMV: 0.369 vs 0.414 ms).
- A mesh with more cores / more shim columns has a faster data path (run with the compute removed) but
  the whole launch is "no faster".

## Cause

Every later launch of a persistent plan repeated, over the config bus (~372 ns per 32-bit access,
`doc/performance/register_write_cost.md`):

| per launch | writes (4 x 4 Qwen GEMV) |
|---|---|
| shim BD of every input whose DDR address moved: the whole BD | 16 x 8 words |
| MemTile / tile channel starts (`__Runtime_dma_channel_start`) | 40 |
| go lock of every core (`rt_plan_go`) | 16 |
| shim channel starts | 17 |

About 190 accesses = 70 us of a 380 us launch. BD write-once (`rt_bd_once_seen`) only skips a BD whose
address AND arguments are unchanged, so a self-test that launches one buffer never shows the BD part.

## Fix (in `src/mlir/runtime/aie_runtime.c`, on by default)

1. **Launch-ahead credits.** A core takes one go per launch and then waits for data; a started tile
   channel task waits for data too. So the go locks are set to `g_rt_plan_ahead` (8) and the tile channel
   starts are queued with `repeat x ahead` (capped so the start queue's repeat count stays <= 256) once
   every `ahead` launches (`rt_plan_go`, `rt_plan_start_ahead`). Credits are per (tile, channel, direction)
   and dropped when the partition is set up again (`g_partition_gen`).
2. **Address-only shim BD update.** `rt_bd_once_seen` returns 2 when only the address moved; the BD then
   gets its low address word alone (`rt_seq_shim_bd_addr_update`; the driver's `XAie_DmaUpdateBdAddr` when
   the upper 32 bits change too).

Measured (palmyra-14): alternating-address launch 0.409 -> 0.347 ms, same-address 0.369 -> 0.343 ms; the
9B app 0.381 -> 0.3375 ms per launch (8.04 -> 8.91 tok/s, tokens identical); gemm_plan 85.7 -> 87.0 % of
peak. The other plan examples (eltwise, conv, 4 x 2, large K) GOLDEN PASS, unchanged where data-bound.

3. **The out-of-order BD path too (2026-11-29).** `__Runtime_dma_bd_config_multidim_ooo` -- the shim S2MM
   BDs of a gathered output (4 per shim column, 128 on the Open-Jev 4 x 32 mesh) -- had no address-only
   branch: an output alternating between two buffers rewrote every gather BD whole each launch. Same
   `__once_hit == 2` branch as the in-order path now. Open-Jev prefill (y double-buffered so its CPU scatter
   overlaps the next launch): host side of the launches 2.40 -> 1.13 s over 2496 launches, end to end
   129 -> 143 tok/s, scores bit-identical. Symptom: the double-buffered run is no faster than the single-buffer
   run (`JEV_NOPIPE`) although the overlap works -- segment timers in the generated `host.cc` (see "How to see
   it") put ~28 us per shim column into the gather-BD block.
4. **Go locks ahead without the channel starts.** `__Runtime_plan_go_ahead(n)` hands the cores n launches of
   go's in one write (a go only lets a core wait for data) while the channel starts stay per launch -- for a
   kernel whose input is rewritten in place between launches, where `__Runtime_plan_ahead(> 1)` is WRONG: a
   queued MemTile start forwards the previous launch's held x (Open-Jev: every score wrong). It also lets
   `wait_io` skip the input shims. 128 go writes per launch -> 1 per 8 launches on 4 x 32.
5. **`__Runtime_set_prewait_hook(fn, ctx)`**: one-shot, runs at the next launch's first `wait_io` -- where to
   start other cores' work that should overlap the array's run without competing with the launch's config.

## Switches

- `EXTRA_DEFS="-DAIEHLC_PLAN_AHEAD=1"` (build) or `__Runtime_plan_ahead(1)` before the first launch: every
  launch on its own, as before. Use it first when a persistent plan misbehaves after this change.
- A kernel whose tile DMA must NOT run ahead (a task that is not gated by data or a lock) needs ahead = 1.

## How to see it

- Per-statement cost of the generated launch: copy the build's `aout/worklocal`, insert timers
  (`cntvct_el0`) every ~35 statements of `host_canonicalized` in `host.cc`, re-archive with
  `KERNEL_DIR=$PWD WORKLOCAL_DIR=$PWD AIE_VERSION=5 PLATFORM=baremetal AIEHLC_DIR=<repo> bash
  <repo>/script/hostcompile.sh rebuild` (without `rebuild` it keeps the old runtime objects) and print the
  accumulated segments from the app. `__Runtime_host_split_wait_ticks` splits a launch into wait vs host.

- Self-test with two buffers, alternating (`QGH_ALT_W` in `src/APP/qwen/aie/qwen_gemv_host.h`): the
  difference to the one-buffer run is the BD re-arm.
- Run with the compute removed (`QG_NOCOMPUTE`): the data path alone. If that is much faster than the
  full launch on a wider mesh but the full launch is not, the cores are the limit -- add cores (the 4 x 8
  mesh on 8 zoned shim columns: 0.27-0.29 ms where 2 x 8 gave 0.34).

## Related trap found on the way

The kernel-analysis harness cannot take a `/* ... */` comment that starts on an `#ifdef` / `#if` line and
continues on the next line (`unterminated #ifdef` in `/tmp/aiehlc_trace_*/harness.cc`), nor an apostrophe
in such a comment. Put the comment on its own `//` lines above the directive.
