---
name: llvmaiekernel
description: Build the AIE kernel with llvm-aie (Peano) instead of chess (aiehlc.sh --use-llvm-aie, LLVM_AIE_PATH, AIEHLC_LLVM_AIE_FLAGS); the log says "using chess" although --use-llvm-aie was given; no main.ld.script; KERNELCONFIGOFFLOAD kernel builds with llvm-aie but its DMA never starts; an llvm-aie kernel much slower than the chess one (spills, serial VSTs, lock-id reloads at chunk boundaries); rebuilding the patched llvm-aie (script/build_llvm_aie.sh, thirdparty/llvm-aie-patches)
---
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# llvm-aie as the kernel compiler

Design and every measured step: `doc/design/llvm_aie_kernel_compiler.md`. gemm_plan (2 x 8 int8 GEMM) on VEK385:
chess 87.0 %, llvm-aie 85.3-85.5 % (unpatched llvm-aie before the fixes: 54.8 %).

## Build

```bash
script/build_llvm_aie.sh --prefix /path/llvmaie --work /local/disk/build   # nightly f09f544d + our patch, clang only
export LLVM_AIE_PATH=/path/llvmaie/llvm-aie
source script/aiehlc.sh --aie-version 5 --use-llvm-aie --runtime-source-file $PWD/<app>.cc
```

Check the log for `[hostcompile] Using llvm-aie (<path>)` and `[kc.sh] llvm-aie: linker script from aieml.bcf`.

## Traps

| symptom | cause / fix |
|---|---|
| `--use-llvm-aie` but the log says `Compiling kernel (using chess)` | old hostcompile.sh fell back to chess when `$LLVM_AIE_PATH/bin/clang++` was missing; now an error. The Vitis env script may export a stale `LLVM_AIE_PATH` (another checkout): set it explicitly |
| `no such file or directory: .../main.ld.script` | the tiling pipeline writes only `aieml.bcf`; kc.sh now derives the lld script with `script/bcf2ldscript.py` |
| builds and links, then `wait_io TIMEOUT` on a KERNELCONFIGOFFLOAD kernel | `chess_storage(TM:...)` is empty in llvm-aie: TM writes went to data memory. `kernel_tm.h` uses `write_tm` / `read_tm` under llvm-aie; check `grep -c st.tm` on `llvm-objdump -d build/kernel` |
| `.bss` "will not fit in region data" by exactly an alignment | an `alignas(8192)` static after small ones; bcf2ldscript sorts `.bss` by alignment |
| stack placed at the top, crash / garbage locks | the aie2ps stack grows UP (crt1 `paddxm [sp], #0x40`): `_sp_start_value_DM_stack` is the stack's bottom |
| `chess_memory_fence()` as inline asm or `__atomic_signal_fence`: `unable to translate instruction: call` / `cannot select: G_FENCE` | no fence lowers on aie2ps; none is needed -- lock intrinsics order memory accesses |
| a rebuilt llvm-aie in the same `LLVM_AIE_PATH` shows no change | fixed: the kernel-object cache key now includes the clang binary's hash; force with `HOSTCOMPILE_KERNEL_REBUILD=1` |
| llvm-aie kernel far slower than chess | measure with the core-loss table (skill **coreloss**) and `llvm-objdump -d` loop bundles, then see the design doc: integer-cast plan pointers alias everything (`AIEHLC_PLAN_PTR`), `?:` chains become branches (tables), plain locks order every access (pointer-coupled locks), accumulators rotated through the stack (patch 0001) |
| llvm-aie build of gemm_plan takes ~40 s in the kernel step | the full k unroll (`K4_FLATTEN`); `--define GP_K4_UNROLL=0` -> ~7 s for functional / GOLDEN work only (~55-60 % of peak): measure performance with the default |
| a multi-mode kernel out of program memory after unrolling | kc.sh prints `program memory N / 16384 B`; unroll only the hot compute-bound loop |
| `failed to compile: host aie_runtime ...` with no compiler message, `aout/worklocal` gone | a second `aiehlc.sh` started in the same cwd wiped `aout/`; one build per directory |
| `-mllvm -aie-enable-outer-loop-pipelining` crashes | llvm-aie bug (`surviving use of an original-loop value would become poison`); do not use |
| a `/home` checkout of llvm-aie fails half way (`Disk quota exceeded`) | the NFS home quota; build on a local disk (`/var/tmp`) -- the build script says `--work` |
