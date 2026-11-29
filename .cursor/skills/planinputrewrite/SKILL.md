---
name: planinputrewrite
description: A persistent dataflow-plan kernel passes its self-test but gives wrong / input-independent results inside an application (identical scores for different inputs, outputs that track an earlier launch's input) -- the input is held across launches (`.keep`) or prefetched ahead by launch-ahead credits while the host rewrites the same buffer between launches.
---
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# An input the host rewrites between launches

Found running the Open-Jev prefill kernel (`src/APP/jev/aie/jev_prefill_kernel.cc`) inside the engine
(`src/APP/jev/engine/jev_aie.c`): the self-test passed bit-exact, the board scored every candidate identically.

| symptom | cause | fix |
|---|---|---|
| outputs do not depend on the input after launch 0 | x staged with `{.stage = memtile, .keep = true}`: **held across launches** -- the MemTile loads it on the first launch only | `.keep` only for operands that are constant across launches (a GEMM B); a per-launch input: `.stage = memtile` without `.keep` (`JP_X_HELD`) |
| outputs plausible but wrong, an x86 emulation of the same launches is right | launch-ahead credits (skill planlaunchmmio, `g_rt_plan_ahead` 8): the next launch's input DMA is started early and reads the buffer before the host has written the next input into it | `__Runtime_plan_ahead(1)` before the first launch when an input buffer is rewritten in place (or give every launch its own input buffer) |

## How to catch it in a self-test

Launch 0 with input A, every later launch with input B **written into the same buffer between launches**, and check
against B (`jev_prefill_host.h` runs launch 0 on x, later ones on x2 = -x). A test that prepares every input before
the first launch, or never changes it, passes either bug.

## How it was found

Whole model on x86 with the AIE launch EMULATED from the plan's DDR images (`src/APP/jev/tools/jev_aie_check.c`:
inverse of `aiehlc_plan_arrange` from word-tagged buffers + the kernel's integer arithmetic) matched the MI210 --
so the host side and numerics were right and the board-only behaviour was the suspect.
