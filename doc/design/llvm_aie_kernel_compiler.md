<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# llvm-aie as the kernel compiler (`--use-llvm-aie`)

aiehlc compiles the generated `kernel.cc` with Synopsys chess (`xchesscc` + `xchessmk`) by default.
`aiehlc.sh --use-llvm-aie` compiles it with llvm-aie (Peano, `clang++ --target=aie2ps-none-unknown-elf` + lld)
instead. The dataflow-plan GEMM `example/tileprogram/ccode/gemm_plan/gemm_plan.cc` reaches the same share of
the VEK385 peak with either compiler:

| kernel compiler (vek385-7, 2026-12-04, GOLDEN PASS every run) | steady launch | % of peak |
|---|---|---|
| chess (Vitis 2026.2) | 1.128-1.132 ms | 86.9-87.0 % |
| llvm-aie 22 nightly `f09f544d`, unpatched, before the changes below | 1.792 ms | 54.8 % |
| llvm-aie 22 nightly + this document's changes (runtime headers, one compiler patch) | 1.150-1.152 ms | **85.3-85.5 %** |

Compile time of that `kernel.cc` (compile + link, same host, load ~70): chess ~126 s, llvm-aie ~40 s (the
compiler patch costs nothing: the unpatched nightly takes the same). Nearly all of it is the block's fully
unrolled k loop; `--define GP_K4_UNROLL=0` keeps the loop (~7 s, ~55-60 % of peak) for functional work. Tune and
sign off with the default: the accumulator register pressure the patch fixes exists only in the unrolled form.
The whole `aiehlc.sh` run (front end, trace, pipeline, control packets, host compile) is ~76 s / ~108 s.
kc.sh prints the program-memory headroom (`program memory N / 16384 B`): unrolled 11,008 B, rolled 8,480 B --
check it before unrolling more loops in one kernel.

## Using it

```bash
script/build_llvm_aie.sh --prefix /path/llvmaie --work /local/disk/build     # once (~15 GB, local disk)
export LLVM_AIE_PATH=/path/llvmaie/llvm-aie
source script/aiehlc.sh --aie-version 5 --use-llvm-aie --runtime-source-file $PWD/example/tileprogram/ccode/gemm_plan/gemm_plan.cc
```

`--use-llvm-aie` without a clang at `$LLVM_AIE_PATH/bin/clang++` is an error (it used to build with chess
silently). Extra compiler flags: `AIEHLC_LLVM_AIE_FLAGS` (part of the kernel-object cache key, as are the
compiler binary's hash, `bcf2ldscript.py` and `thirdparty/llvm-aie-extra.h`).

## What had to change (each one measured on the board)

| step | where | % of peak |
|---|---|---|
| the build works at all: an lld script from the chess bridge file, TM writes, no silent chess fallback | `script/bcf2ldscript.py`, `kc.sh`, `kernel_tm.h`, `hostcompile.sh` | 54.8 |
| a block's k loop fully unrolled (`chess_flatten_loop` is an empty macro in llvm-aie) | `gemm_plan_tile.h` `K4_FLATTEN` | 65.6 |
| plan buffers get an object of their own (`aiehlc_plan_dm + address`), so accumulator stores no longer fence operand loads | `aie_block_io_plan.h` `AIEHLC_PLAN_PTR` | 74.4 |
| per-core plan values as tables (llvm-aie turned the `?:` chains into branches) | `aie_block_io_plan.h` | 75.2 |
| pointer-coupled locks (`acquire_greater_equal(ptr, id, v)`): a lock orders only plan-buffer accesses | `aie_block_io_plan.h` `AIEHLC_PLAN_ACQ/REL` | 78.2 |
| compiler: accumulator-chain register hints (patch 0001) | `thirdparty/llvm-aie-patches/` | 85.3-85.5 |

All source changes are under `defined(__AIENGINE__) && defined(__clang__) && !defined(__chess__)`; the chess
build's `kernel.cc` is unchanged and still runs at 87.0 %.

### The build

* **Linker script.** The tiling pipeline describes the core memory only as a chess bridge file (`aieml.bcf`:
  fixed-address port buffers, stack). `script/bcf2ldscript.py` turns it into an lld script: each port buffer in its
  own section at its address (the kernel is compiled with `-fdata-sections`), `.bss` sorted by alignment (an
  `alignas(8192)` accumulator lands on a bank boundary), then `.data`, then the stack with everything left. The
  aie2ps stack grows **up** (llvm-aie's crt1: `paddxm [sp], #0x40`, frame at `[sp, #-64]`), so
  `_sp_start_value_DM_stack` is the stack's bottom. (`aiehybrid.h`'s single-kernel `LdScript` sets it to the
  top; not changed here.)
* **TM writes.** `chess_storage(TM:...)` is an empty macro in llvm-aie, so the KERNELCONFIGOFFLOAD anchor became a
  plain DM variable and every `TM_W` a plain store into data memory -- the DMA would never start. llvm-aie has
  `write_tm` / `read_tm` builtins; `kernel_tm.h` uses them (`st.tm` in the listing).
* **Memory fence.** llvm-aie has no fence (inline asm and `G_FENCE` do not lower on aie2ps) and needs none where
  chess does: the lock intrinsics order every load / store around them. `chess_memory_fence()` stays empty
  (`thirdparty/llvm-aie-extra.h`).

### The kernel (`gemm_plan_tile.h`, `aie_block_io_plan.h`)

The core-loss counters (skill **coreloss**) split the gap: unpatched llvm-aie spent 15.5 % of the launch on
non-MAC instructions (chess 6.1 %) and 6.5 % in bank conflicts (4.7 %).

* The plan's operand pointers were `(int8_t *)integer`: no underlying object, so LLVM had to assume they alias
  `acc`, and a block's 16 accumulator stores fenced the next block's operand loads (16 serial VSTs per block).
* At every chunk boundary the lock ids were reloaded from the stack one at a time behind the lock before them:
  the plain lock intrinsics order every memory access. The pointer-coupled forms (`aie2ps_locks.h`) are
  `IntrArgMemOnly` and `mayLockOrderWithMemOp` drops the ordering for accesses that cannot alias the buffer --
  every plan buffer is `aiehlc_plan_dm`-based, so all of them stay ordered; stack, accumulators and tables move.

### The compiler patch (`thirdparty/llvm-aie-patches/0001-aie2ps-accumulator-chain-allocation-hints.patch`)

The GEMM block keeps 8 accumulators live -- every `dm` register of the core. A MAC may write another register
than the one it reads; the greedy allocator, without hints, rotated accumulators between registers, and with
all eight occupied a rotation has to be undone at the loop back edge through the stack (`vst` x4 to a spill slot,
`vlda` x4 into the other register, every iteration; plus the bank conflicts of that traffic). The patch adds
`AIE2PSRegisterInfo::getRegAllocationHints`: for an accumulator (ACC2048) virtual register it walks the
accumulator chain (an instruction's whole-register accumulator def <-> use, breadth first, up to 64 registers)
and hints the physical registers already assigned along it, nearest first. Soft hints; other classes keep the
default. Result on the GEMM block: 128 bundles for 128 MACs, no spill (was 137 with 13 spill lines), the chunk
loop 305 bundles (was 340). With it `-mllvm -aie-loop-aware=false` (worth 2 % before) no longer helps.

## Dead ends (measured, kept out)

| tried | result |
|---|---|
| `__builtin_assume_separate_storage`, `-aie-enable-alias-analysis` and friends | no change (the pointer was an integer) |
| the lock word read `volatile` at each use | worse (volatile is a scheduling barrier) |
| lock base from the slot address (`(addr >> 12) & 0x30`) | worse (more ALU than the reload it saved) |
| store / load one accumulator at a time; an opaque zero to keep loads after stores | worse / no change |
| chess-like data layout (stack at 0x70000) | worse: the conflicts follow the spill traffic, not the layout |
| block 14's stores before the next chunk's locks | neutral |
| `-aie-premisched-*`, `-aie-gpr-realloc`, `-misched=*` | no change or worse |
| `-aie-enable-outer-loop-pipelining` | compiler crash (`surviving use of an original-loop value would become poison`) |
