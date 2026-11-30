<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# Open-Jev 9B on palmyra (4 x 36 AIE mesh): plan, budget and log

Goal (user, 2026-11-28): deploy Open-Jev 9B (a System One decision model) on the MI210 with a demo page, then
on palmyra's whole AIE array (4 rows x 36 columns), reaching **4000 input tokens/s** on the AIE. Tutorial:
`http://<host>:8099/jev.html`. Scratch space: `/content/jev` (`/scratch` is nearly full).

## 1. The model

Open-Jev 9B (`ZefanCai/Open-Jev-9B`, Apache-2.0) = Qwen3.5-9B (pinned revision `c2022362`) + a rank-8 LoRA on the
attention projections (`in_proj_qkv`, `q/k/v/o_proj`, `out_proj`; alpha 16) + a 4096 -> 1 linear head + a
temperature (1.897). It never generates text: every candidate answer is its own prompt

```
Context: <state>  Question: <question>  Proposed answer: <option>  Is this proposed answer correct? Answer Yes or No.
```

run through the backbone; the last token's hidden state (after the final RMSNorm) goes through the head, and the
scores of one question's candidates are softmaxed (Noul: softmax of [0, score]). Max length 4096 tokens.

The backbone is the Qwen3.5-9B the qwen app already runs (`src/APP/qwen`): 32 layers, 24 Gated DeltaNet +
8 gated full attention, hidden 4096, FFN 12288. Without `lm_head` and embedding (a lookup), the work per input
token is the body: ~6.9 B parameters = **7.25 G MAC per token** (+ a little attention).

## 2. Budget for 4000 tok/s

| resource | available | needed at 4000 tok/s | note |
|---|---|---|---|
| int8 x int4 MACs | 144 cores x `mmul<4,16,16,int8,int4>` (1024 MAC/instr, to verify) ~ 147 TMAC/s; int8 x int8 512 MAC/cycle = 73.7 TMAC/s | 29 TMAC/s | 20 % / 39 % of peak |
| DDR read | **42.7 GB/s** measured (24 west columns, one DRAM channel per column, NMU limit 0x14, 8533 4 KB-interleave PDI) | weights 3.67 GB per chunk of M tokens | M = 1024: 3.6 MB/token = 14.6 GB/s; M = 512: 29 GB/s |
| activations | MemTiles: 36 columns x 2 rows x 512 KB = 36 MB | M x 4096 x 1 B per hidden tensor (M = 1024: 4 MB) | must stay on chip: through DDR they cost ~2-4 MB/token |
| A78 | 8 cores | elementwise ~2 M ops/token = 8 G ops/s, ~96 GB/s of DDR traffic if done there | does not fit: norms, SiLU, quantize, DeltaNet, attention go to the AIE |

So: weights streamed from DDR once per chunk of >= 512-1024 tokens (several candidate sequences batched), int8
activations resident in the MemTiles, every nonlinearity on the AIE, the A78 only orchestrating.

## 3. DDR layout (from the 2026-11-26 GMIO root-cause runs, `amit/tasks/2026-11-24_palmyra213-gmiobw`)

- PDI `palmyra_2mc_8533_ilv4k_vr2.pdi` (md5 607cf1d3) + run-time NMU outstanding-read limit 0x14 (all 36 AIE NMUs,
  NPI base + 0x474), or the `_ot10` PDI (limit 0x10 baked in).
- `zone = (addr >> 12) & 3` picks the DRAM channel (C0 p0 / C0 p1 / C1 p0 / C1 p1). A column reads only pages
  of its zone: `byte o of a column's stream -> B + zone*4096 + (o/4096)*16384 + (o%4096)`; shim BD
  D0 512/1, D1 2/512, D2 step 4096 (words).
- Read through the **24 west columns 0..23** (zones: 0 = 8,15,17,19,22,23; 1 = 2,7,10,16,20,21; 2 = 1,4,6,12,14,18;
  3 = 0,3,5,9,11,13). East columns 24..35 lower the total (36 reading columns: 32-33 GB/s), so they compute on
  data forwarded on chip, not read from DDR.

## 4. Milestones (each one measured, each one a tutorial chapter)

| | milestone | gate |
|---|---|---|
| J0 | MI210 reference: Open-Jev's own code, ROCm | example request answered; input tok/s per length; golden file |
| J1 | MI210 demo page | page answers typed questions live |
| J2 | palmyra functional: existing qwen engine (4 x 4 GEMV, A78 nonlinear), merged LoRA, int4, head | probabilities vs MI210 golden (top choice equal, max abs diff) |
| J3 | prefill GEMM on 4 x 36, weights streamed, activations resident, DDR zone plan | GEMM tok/s at M = 512 / 1024 |
| J4 | nonlinearities + DeltaNet chunked + attention on the AIE | whole forward on the AIE; tok/s |
| J5 | optimisation to 4000 tok/s | measured |

## 5. Log

- 2026-11-28: plan; MI210 (`xsjsswsip51`, gfx90a, ROCm 6.4.3) set up in `/content/jev/venv`.
- J0 (MI210, Open-Jev's own code): ~4,100 input tok/s with the PyTorch DeltaNet fallback; **~5,600 tok/s** with
  `flash-linear-attention` 0.5.2 (Triton on ROCm). Example request correct; golden file of 12 sequences.
- J1: demo page on port 8102 (`src/APP/jev/web`), 284 ms for the example request.
- J2 (palmyra-22): LoRA merged (`tools/jev_merge.py`), blob `jev9b.qwb` 4.85 GB via `qwen_convert.py --no-mtp`,
  engine `no_lm` + `jev_engine.c`. **10.0 tok/s**; vs MI210 max |dprob| 5.9 points, top choice 3/4 (W4A8). The
  x86 check needed `qw_q4_perm`: v7 blobs are in the plan's DDR order, the CPU reference assumed `[pn][jj][pm]`.
  palmyra-24's supervisor did not answer ARP (farm network), work moved to palmyra-22.
- J3 probe: `gemm_plan_4x36.cc`. A 36-wide mesh leaves no control-packet column; `gemm_plan_body.cc`'s partition
  `{start, start + cols}` was 37 columns -> SIGSEGV in routing. Fixes: `GP_PART_END`, and the pipeline now rejects a
  partition past the array (`plantarget.h` arrayCols). Kernel trace of 144 cores needs `AIEHLC_TRACE_TIMEOUT`.
- Next limit after the GEMM: the Gated DeltaNet recurrence is token-sequential on the A78 (~25 M FMA/token, ~13 ms
  per token per core in the qwen measurements) -> J4 runs it in the chunked (WY) form on the AIE (64-token chunks,
  ~46 M MAC/token, < 1 % of the GEMM work).
- 2026-11-28 (afternoon): rebased onto the Qwen branch (`gemm_dmaphop` uncommitted work on 75950d3b: DDR zones,
  wide-mesh packet-id runs, launch-ahead) as `huaj/jev-palmyra2`; my parallel 4 x 36 compiler fixes from the morning
  are superseded except the partition bound check, the 160-tile kernel group and `GP_PART_END`.
- J3 prefill kernel `src/APP/jev/aie/jev_prefill_kernel.cc` (+ `jev_prefill_host.h`, self test `jev_prefill.cc`):
  per core one weight chunk held, x token blocks streamed, the M x 16 fp32 output block is the accumulator; same
  Q4G64 bytes as the decode blob. Compiler fixes on the way: plan copy slots overlapped (`placeCopySlots`), copy BD
  D2 step overflow, `aiehlc_plan_bytes` (x's DDR image is 64 x the tensor on 4 x 4). Skill **plancopyslots**.
- fp32 epilogue is emulated on AIE2PS (297 bundles / group) -> bf16 epilogue (66), `conv_even` rounding. Skill
  **aie2psfp32epilogue**. Model-level check (CPU engine `QW_EPI_BF16` / `QW_W8A8C`, 6 golden sequences vs MI210):
  6.3 / 6.6 / 6.6 points max dprob -- inside the W4 noise.
- Board (palmyra-22, 4 KB-interleave PDI): 4 x 4 10.71 ms (fp32) -> 3.15 ms (bf16); **4 x 8 zoned 2.07 ms per
  4096 x 4096 x 128 launch = 1.04 TMAC/s = 143 GEMM-equivalent tok/s** (434 launches per token); GOLDEN PASS vs a
  bf16-faithful reference (3.8e-6).
- Open: wider than 8 columns. Row gathers are capped (~12 shim BDs, 15 consecutive packet ids). Column gather
  (`-DJP_YCOL=1`, `trace_routing.cpp` "Col" layout) builds and passes flowcheck but hangs on the board: cores' y
  MM2S backpressured, shim S2MM starving, every switch register on the path as generated (aiedump of crimini13).
- Next: int8 `mmul<8,8,8>` with a per-1024 epilogue (numerics verified on the model); x held in a MemTile instead
  of re-read from DDR; then the column gather or several 4 x 8 partitions side by side.
- x held in the column's MemTile (`-DJP_X_KEEP`, `.stage = memtile, .keep`, M = 112 so x fits 512 KB):
  **1.372 ms per 4096 x 4096 x 112 launch on 4 x 8 zoned = 188 GEMM-equivalent tok/s**, GOLDEN PASS. Data path alone
  0.86 ms: the per-core x stream (U x 4 x M x 1 KB per launch through one ~4 GB/s port) -- caps this structure at
  ~290 tok/s on 4 x 8 whatever the math.
- int8 path `-DJP_W8` (per-chunk conversion to int8 with a power-of-two row scale, `mmul<8,8,8>`, int32 over 1024 K):
  model check 5.95 points max dprob / cos 0.987 (CPU `QW_W8A8C QW_W8_POW2`); board GOLDEN PASS (7.6e-6) after
  `conv_even` (floor rounding biased every srs); fits only at M = 64 (the converted chunk is 16 KB): 0.931 ms.
- Did not work yet: `JP_R = 2` (two row blocks per x pass; builds, wrong values); the column gather (hangs).
- Next: output-stationary core tiles (~64 rows x 64 tokens, x and converted weights streamed in small K steps) so a
  core reuses x for more than 16 rows; then more columns.
- Column gather fixed (KCO window numbering: host booked output BDs/locks by flow order, kernel by inputs-first;
  skill **kcowindownumbering**), plus `__Runtime_load_kernel_group_accum_ctrl`, table-driven KCO dispatch (64-arm
  kernel was 20.6 KB > 16 KB PM), `ACR_MAX_OPS` 1024. **4 x 16 0.707 ms (365 tok/s), 4 x 32 0.466 / 0.507 ms best /
  mean = 4.04 TMAC/s = 554 / 509 GEMM-equivalent tok/s**, GOLDEN PASS; zones: DDR team table cols 1-23, extended
  24-32 (8 per zone). Data path alone 0.415 ms: x read once per mesh column (139 KB/token vs weights 79 KB).
  Per-row x (`AIEHLC_BCAST_AXIS=row`) as a ring 0.620 ms; with `.keep` the plan cannot replay one MemTile to 4 rows yet.
- Token rows (`-DJP_TR=1`: mesh rows = token groups, columns split rows; w multicast per column, x per row):
  plan held-broadcast per row (`MemtileUse::groups`, arrange one pass), `JP_R = 2` fixed (one y block per pair --
  the output window API returns the same buffer to a second acquire). **4 x 32: 448 tokens in 1.465 / 1.484 ms
  = 705 / 696 GEMM-equivalent tok/s** (best so far), int8 variant 696, R = 2 626; fixed cost 0.335 ms (weight
  read). Bound: each row's x multicast ~2.6 GB/s, or the bf16 math. Next: int8 + R = 2 with 512-K conversion halves.
- int8 + R = 2 + K halves (`JP_W8H`), precomputed conversion (`JP_W8PRE`, prefill blob format), weights stored in
  K halves (`JP_W8HC`): **4 x 32, 320 tokens in 0.799 / 0.820 ms = 923 / 899 GEMM-equivalent tok/s, 6.72 TMAC/s**,
  GOLDEN PASS. Build dir /content/jev/jpb/w8hc80. Next: R = 4 with quarter-K conversion; weights via the 24 west
  shim columns only.
- `AIEHLC_PLAN_BCAST_SHIM_COLS` (plansynth.cpp `bcastShimCol`; a shim reading a second part uses its other MM2S
  channel): weights via the 24 west columns + 8 doubled (DDR team zones) -- 0.802 ms, unchanged: not weight-bound at
  M = 80. Ceiling of the structure ~1,000-1,400 tok/s (R x M <= ~160 from fp32 accumulators).
- int8 config without math (`JP_NOCOMPUTE` now covers the W8 macros): 0.563 ms vs 0.799 -- the math is not hidden
  behind the x multicast. x depth 3 (kernel_trace.cpp now allows up to 4 for plan streams) blocked: the plan's copy
  slots must fit the replaced ping/pong windows. Next: size the replaced windows by the plan's slots.
- Plan copy streams with > 2 slots: one core buffer sized for the slot run (flowtransfer_kernel.cpp). x depth 3
  does not fit next to w8h even at M = 48. Best stays 923 tok/s (w8hc80).
- END TO END (J3 done): prefill blob (`tools/jev_prefill_blob.py`, 4.90 GB), `libjev_prefill_lib.a` (`JP_X_HELD`),
  `engine/jev_aie.c`, `board/jev_main.c -DJEV_PREFILL` (batch 320, `__Runtime_plan_ahead(1)`). Fixed: x `.keep`
  across launches; launch-ahead read x before the host rewrote it (skill **planinputrewrite**; found with the x86
  emulated-launch check `tools/jev_aie_check.c`). palmyra-22, 11/12 golden: max |dprob| 7.7 pts vs MI210 (CPU W4A8
  6.3), within 0.3 of the CPU W4A8 scores. **26 tok/s (107 tokens) .. 12 tok/s (1543)**; split (321 tokens 12.35 s):
  AIE 13 %, x prep / y scatter 36 %, A78 rest 51 %. Next: A78 parts on all cores, DeltaNet / attention on the AIE.
- Worker cores (qwen_smp, 6 workers): engine parts + x prep + y scatter (per-part ybuf invalidate) in parallel:
  **87 tok/s end to end** (6 golden sequences, 1,050 tokens in 12.04 s; scores bit-identical). Split: AIE 26 %,
  x prep / y scatter 36 %, rest 38 %. Launch 1.25 ms with launch-ahead off.
- 2026-11-29, end to end 87 -> 145 tok/s (palmyra-22, 6 golden sequences, 1,050 tokens 12.04 -> 7.24 s), each step
  measured on the board; scores rounding-level (per-layer checks, not the head score, are the correctness test --
  the score amplifies 1e-7 differences to ~0.4):
  y double-buffered so the workers' scatter overlaps the next launch; x quantized in place (`jev_aie_init` probes
  that the plan's x arrange is the identity); NEON quantization in cache-line-owning units (verified byte-exact
  on the board against the serial reference, `JEV_PREP_CHECK`); `__Runtime_plan_go_ahead(8)` (go locks ahead,
  channel starts per launch); token-outer scatter + exact invalidation; chunked DeltaNet (`m->dn_chunk = 64`,
  `dn_heads_chunk_part`, NEON 4 x 16 GEMM tiles, <= 5.4e-7 vs the recurrence, `QW_DN_CHUNK_CHECK`); attention
  RoPE angles once per token + query heads grouped by KV head; DeltaNet l2norm parallel; and a runtime fix:
  `__Runtime_dma_bd_config_multidim_ooo` had no address-only path, so the double-buffered y rewrote 128 gather BDs
  whole every launch (host side 2.40 -> 1.13 s; skill planlaunchmmio). Split at 145 tok/s: launches 3.01 s (wait
  1.89, host 1.13), x prep 0.35, scatter not hidden 0.38, engine 3.5 (dnheads 1.37, attn 0.43, dnconv 0.39, ab
  0.31, mlpact 0.31). Not helping: full launch-ahead (wrong), BD-once hash index, pre-wait posting.
  `control_plan_shim_bd_ctrl` is limited to 5 mesh columns (one control-shim BD per data column).
- Shared prompt: a question's 3 candidates differ only in their last 22 tokens (prefix 85 / 221 / 621 / 1521).
  `jev_score_shared`: the prefix once, then the 3 suffixes as ONE segmented forward (`qw_model.seg_n / seg_len`:
  conv state restored per segment, DeltaNet heads on a per-segment copy of the state, attention rows
  [0, pos) + the segment's own, RoPE at pos + t % seg_len). x86: hidden state bit-identical (max diff 0) to running
  each candidate as prefix forward + suffix forward.
- DeltaNet / attention on the AIE set aside (user decision 2026-11-29): the 4 x 32 GEMM uses 33 of 36 columns and
  a DeltaNet kernel needs >= 64 cores, so they would share the array with a partition re-init per layer. Instead
  `jev_score_packed`: segments as a table (`qw_model.segs {set, pos, len, fork}`, `fwd_layout`), a second state set
  (`qw_enable_sets`), several questions per forward -- golden 12: 13 -> 10 forwards, **440 candidate tok/s**
  (17.29 s), max |dprob| 5.2 pts vs MI210.
- Two streams (`-DJEV_STREAMS`, core 0 a launch server, 2 x (driver + 2 pool workers), `qw_model.part_base`):
  24 sequences 35.79 s vs one stream packed 35.26 s -- no gain; the run is A78-bound (168 core-seconds on 6 cores
  vs 7 + the launches). Kept, off by default. Remaining lever: A78 arithmetic or AIE columns for it.
- NEON exp for the DeltaNet decay weights and the attention softmax: golden 12 packed 17.09 s, 445 candidate tok/s.
- Gram matrices lower triangle only (dnc_gemm_l): 16.88 s, 451 candidate tok/s, scores bit-identical.
- Tried: scatter by work stealing (the launching core joins after its launch): 1 column per take 422, 4 columns 446 vs 451 tok/s -- the extra core competes for the same memory; reverted.
- a / b projection as 4 x 4 NEON tiles over token parts: ab 0.78 -> 0.36 s, 16.38 s, 464 candidate tok/s.
- Option A measured: prefill self-test on 4 x 16 = 1.49 ms vs 0.80 ms on 4 x 32 (compute-bound), +2.9 s over the golden run's 4,160 launches -- more than attention (the only op that fits 64 cores) could save. Not pursued.
