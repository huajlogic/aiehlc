---
name: plancopyslots
description: Dataflow plan with two or more per-core copy streams (`.share = broadcast` / `.stage` without `.share`, both `.depth = 2`) computes garbage -- a core's w block holds x bytes, even rows `inf`, rows of one mesh row wrong for a fixed range of row blocks; `[DataflowPlan] copy slots: the args' windows interleave`; an x DDR image many times the tensor (`aiehlc_plan_bytes`); a copy BD hang after slots are placed far apart (13-bit D2 step).
---
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# Per-core copy streams: core slots and DDR images

Found bringing up the Open-Jev prefill GEMM (`src/APP/jev/aie/jev_prefill_kernel.cc`: w per core through a MemTile
ring, x one broadcast stream re-read per row block, both `.depth = 2`). Three separate defects, each silent.

| symptom | cause | fix (in the tree) |
|---|---|---|
| even output rows `inf`, odd rows wrong; a diagnostic copy of the core's `w` block shows x's bytes | `assignCopyCores` put a stream's `slots` chunks at `lowest window of its arg + k x stride`. The core allocator places a pong window **below** the buffer area once the area is full, so x's windows were `[0x75e00, 0x7c400]` around w's: x's slot 1 **was** w's slot 0 | `planresource.cpp placeCopySlots`: every stream in a contiguous run of its own windows (what earlier plans got -- byte-identical), else first-fit over all streams' windows; a 2-slot stream may take two separate windows (any stride) |
| copy BD hangs once slots are far apart | the copy BD's third dim carries `slots x slotStride` as its step; it is a 13-bit field in a core BD (max 8191 words, `*_D2_STEPSIZE_WIDTH`) and overflowed into the neighbouring fields | `plandma.cpp`: that dim only interleaves parts (wrap 0) -- step 0 when it would not fit |
| one mesh row wrong for 8 of its 16 row blocks, the same every launch | x's DDR image is one copy **per re-read per mesh column** (16 x 4 copies = 35.6 MB for a 557 KB tensor on 4 x 4); the test allocated the tensor size and `aiehlc_plan_arrange` wrote over y | the plan header emits `aiehlc_plan_bytes(arg)`: allocate the DDR image with it (`jev_prefill_host.h`). On a mesh wider than tall the plan re-reads one round instead (4.5 MB on 4 x 8) |

## Check

- Build log: `[DataflowPlan] copy slots: the args' windows interleave -- slots placed first-fit ...: arg 0 @0x.. stride ..`
  when the fallback was needed; `copy/<s>/bd/<k>` addresses in `ir/dfschedule/*DataflowPlanToDfschedule(kernel).mlir`
  must not overlap across streams.
- `grep -A6 aiehlc_plan_bytes aout/worklocal/aiehlc_plan.h` -- compare with the tensor size; an ASan run of
  `aiehlc_plan_arrange(arg, src, malloc(aiehlc_plan_bytes(arg)))` on x86 proves the size.
- Board: put a `#ifdef` diagnostic in the kernel that copies the first bytes of each held block into the output
  **just before the commit** (writing them earlier gets overwritten by the compute) -- it tells w from x at once.
