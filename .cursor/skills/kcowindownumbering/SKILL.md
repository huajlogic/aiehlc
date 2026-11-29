---
name: kcowindownumbering
description: A KERNELCONFIGOFFLOAD + dataflow-plan kernel hangs only with a column-gathered output (or any build where the output flow is lowered before the inputs) -- cores' MM2S Stalled_Stream_Backpressure, shim S2MM starving, every switch register right; `[KernelConfigOffload] plan ... MM2S ... bd=0/1` while kernel.cc programs BDs 4/5; core output BDs without a packet header (dma_bd4_1 = 0); meshes wider than 8 columns (load_kernel_group > 32 tiles with the control plane, `aiehlc_ctrlpkt: encode failed`, `ctrl_plan: planner rc=3`).
---
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# KCO window numbering and the limits of a wide mesh

Found scaling the Open-Jev prefill GEMM (`src/APP/jev/aie/jev_prefill_kernel.cc`) from 4 x 8 to 4 x 32.

| symptom | cause | fix (in the tree) |
|---|---|---|
| column gather hangs; `aiedump`: core MM2S backpressured, shim S2MM starving, switches as generated; the cores' output BDs have no packet header | the kernel (passblueprinttoschedulekernel.cpp) numbers windows inputs first by func arg -- BDs and locks 2k / 2k+1. The host accounting (helper/flowtransfer_kernel.cpp) put outputs after "the inputs seen so far" and took the next free BDs: with the output as flow 0 it booked 0/1, the dataflow plan avoided those and gave a copy stream the kernel's 4/5 | `kernelInputCount` (inputs still in the module + seen) for the lock base; `reserveOffloadedCoreBds` reserves exactly the kernel's ids (`ResourceMgr::reserveTileBd`) |
| `too many tiles (64) for load_kernel_group with the control-packet plane (at most 32)` | positional `_ctrl` loaders stop at 32 | `__Runtime_load_kernel_group_accum_ctrl` (passdfscheduletoapi.cpp) |
| `aiehlc_ctrlpkt: encode failed rc=-1` | kernel program > 16 KB (core PM): one KCO dispatch arm per core | > 8 tiles with one BD length: table-driven dispatch (passdfscheduletokernelapi.cpp) |
| every core in reset, `ctrl_plan: planner rc=3 row=3 [1..32]` | `ACR_MAX_OPS` 256 (ACR_ERR_BOUNDS) | 1024 |

## Check

- `grep 'KernelConfigOffload\] plan tile' build.log` and `grep aie_kc_encode_bd aout/worklocal/kernel.cc`: the BD ids
  must agree; `[DataflowPlan] resources ... core BDs` must not include them.
- A hang that looks like routing: dump a PASSING build's registers with `script/aiedump.py` too and diff the tiles
  on the path -- the BD words, not the switches, told the difference here.
