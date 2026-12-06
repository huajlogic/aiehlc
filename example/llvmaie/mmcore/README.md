<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# One-core kernels in plain llvm-aie style: do the compiler patches help?

`thirdparty/llvm-aie-patches/` (0001-0003) change llvm-aie's AIE2PS register allocation hints and add a
load-sinking pass (design: `doc/design/llvm_aie_kernel_compiler.md`). This example checks them on kernels that
have nothing to do with aiehlc's GEMM: seven kernels, each a single `extern "C"` function, run on ONE core,
written the way llvm-aie (Peano / mlir-aie) kernels usually are, and compiled with three compilers:

| compiler | what |
|---|---|
| nightly | llvm-aie nightly `22.0.0.2026120415+f09f544d`, unmodified |
| 0001 | nightly + patch 0001 (accumulator-chain register hints) |
| 0001-0003 ("patched") | nightly + patches 0001, 0002, 0003 -- what `script/build_llvm_aie.sh` builds |

The full analysis (why each number moved, where the remaining cycles go, what was tried) is
**[REPORT.md](REPORT.md)**. This page says what is tested, how to run the tests, and what the results mean.

## Files

| file | what |
|---|---|
| `mm_i8.h`, `mm_i8.cc` | int8 GEMM C[32 x 64] int32 = A[32 x 192] . B[192 x 64] (768 `mac_8x8_8x8` per call), operands pre-tiled in mmul order, in three forms: `mm_i8_2x2` (4 accumulators), `mm_i8_2x4` (8 = every `dm` register, K loop), `mm_i8_2x4_unrolled` (8 accumulators, K fully unrolled -- the form of gemm_plan's kernel) |
| `kmore.h`, `kmore.cc` | four kernels in other directions: `gemm_i16` (int16 GEMM 16 x 32 x 96, `mmul<4,4,8>`, 2 x 4), `gemm_bf16` (bf16 GEMM 16 x 32 x 96 -> fp32, `mmul<8,8,8>`, 2 x 4, K unrolled), `fir_i16` (16-tap FIR over 1024 int16 samples, acc64, unaligned sliding loads), `ew_i8` (element-wise int8 `sat8((a*b + 3a) >> 4)` over 2048 elements: no long accumulator chains, the control kernel) |
| `mmcore_bench.cc`, `mmcore_host.h` | board bench of the three `mm_i8` forms on one core (1 x 1 mesh, operands resident in the core's memory), 4 calls each; klogs the cycles of every call (`CYC0..2`) and a checksum of each output (`SUM0..2`); the host checks every output element |
| `kbench.cc`, `kbench_host.h` | the same for the four `kmore.h` kernels (`CYC0..3`, `SUM0..3`) |
| `build.sh`, `lstcount.py` | compile both kernel files with one or more llvm-aie installs; per function: bundles, MAC instructions, accumulator / operand stack stores and loads |
| `test.sh`, `check_static.py` | **static regression test (no board)**: every kernel's counts against `expected.json`, and no kernel longer than with the nightly |
| `bundlemix.py` | one function's bundles by class (MAC / nop / stack move / other), stack moves hidden in MAC bundles or exposed, MAC destination registers |
| `benchlog.py` | board logs -> one table (cycles per call, MAC efficiency, checksum, GOLDEN); with `--expect` also the **board test** against `expected.json` |
| `expected.json` | the reference numbers of both tests (nightly and patched) |
| `REPORT.md` | the test analysis report |

## What each kernel tests

| kernel | direction | which patch it exercises |
|---|---|---|
| `mm_i8_2x2` | int8 GEMM, few accumulators (4 of 8 `dm`) | none should change it: control for "no harm when registers are not scarce" |
| `mm_i8_2x4` | int8 GEMM, all 8 `dm` live, K loop pipelined | 0001 (chain hints) and 0002's tail steering, which removes a regression 0001 caused here |
| `mm_i8_2x4_unrolled` | int8 GEMM, all 8 `dm` live, K unrolled (192 MACs straight-line) | 0001 (no accumulator rotation through the stack) and 0003 (A vectors not hoisted out of the column loop) |
| `gemm_i16` | int16 GEMM, other mmul shape (`4 x 4 x 8`, 128 MACs / instruction) | 0001 on a second data type |
| `gemm_bf16` | float GEMM, fp32 accumulation in 1024-bit `cm` registers | 0002's extension of the hints to 1024-bit accumulators |
| `fir_i16` | signal processing: 64-bit accumulators, unaligned sliding window | none should change it: different register pressure (operand vectors, not accumulators) |
| `ew_i8` | element-wise, short accumulator lives | none should change it: control for "no harm without MAC chains" |

gemm_plan (16-core int8 GEMM, `example/tileprogram/ccode/gemm_plan/`) is the eighth check: it must stay above
85 % of the core peak.

## Tests

```bash
export XILINX_VITIS=/path/Vitis                  # AIE API headers
export LLVM_AIE_NIGHTLY=/path/llvm-aie           # llvm-aie nightly f09f544d
export LLVM_AIE_PATCHED=/path/llvm-aie-patched   # the same + patches 0001-0003 (script/build_llvm_aie.sh)

# 1. static regression test, no board (~30 s): PASS / FAIL, exit code 0 / 1
example/llvmaie/mmcore/test.sh $LLVM_AIE_PATCHED $LLVM_AIE_NIGHTLY

# 2. board test: one build per compiler and bench, each in its own directory (aiehlc.sh writes aout/ in the cwd)
for c in nightly patched; do for b in mmcore_bench kbench; do
  d=/tmp/mm_${c}_$b; mkdir -p $d; L=LLVM_AIE_${c^^}
  (cd $d && LLVM_AIE_PATH=${!L} bash -c "source $REPO/script/aiehlc.sh --aie-version 5 --use-llvm-aie \
      --runtime-source-file $REPO/example/llvmaie/mmcore/$b.cc")
done; done
# run each on a VEK385 (hws hold first; a netload run ends the hold, so take it again before the next run)
python3 script/test/apppaltest.py -board vek385 -host <farm host> -y --netload \
    /tmp/mm_patched_kbench/aout/worklocal/build/host > patched_kbench.log
...
# table + check: the labels "nightly" / "patched" select the expected.json column
python3 example/llvmaie/mmcore/benchlog.py --expect nightly=nightly_mm.log patched=patched_mm.log \
    nightly=nightly_kbench.log patched=patched_kbench.log
```

What the tests check:

* **`test.sh`** compiles `mm_i8.cc` and `kmore.cc` with the patched compiler and compares, per kernel, bundles,
  MAC instructions and the four stack-traffic counts with `expected.json` exactly -- any change in the generated
  code of any of the seven kernels fails it. With the nightly given as well, it also checks the nightly against
  its own column and fails if a kernel has more bundles with the patches than with the nightly (the "no loss"
  rule). It fails, for example, on the 0001-only compiler: `mm_i8_2x4` 100 bundles instead of 95.
* **`benchlog.py --expect`** fails unless every call of every kernel gives exactly the expected cycles, every
  checksum matches the host's reference and the run says GOLDEN PASS. Cycle counts are exact because a one-core
  kernel with resident operands is deterministic: the four calls of each kernel gave the same count in every run.
* The compiler's own lit tests (in the patches): `acc-chain-tail-steer.ll` (`mm_i8_2x4`'s IR: 0 accumulator
  spills with the steering, 4 without), `acc-chain-fp32-hints.ll` (`gemm_bf16`'s IR: with the 1024-bit hints
  fewer than 70 MACs on `cml0` and fewer than 60 nop bundles, without them at least 90 of each) and
  `sink-preheader-loads.ll`.

The console of a netload run can start with the PREVIOUS run's tail: `benchlog.py` reads only the klog block
after the last `[netboot] run`.

## Results (vek385-7, 2026-12-05; GOLDEN PASS and every checksum right in every build)

Core cycles per call, fewer is better (in brackets: MAC instructions / cycles, 100 % = one MAC instruction every
cycle, the core's peak):

| kernel | nightly | 0001 | 0001-0003 | 0001-0003 vs nightly |
|---|---|---|---|---|
| `mm_i8_2x2` | 1713 (44.8 %) | 1713 | 1713 | same |
| `mm_i8_2x4` | 1154 (66.6 %) | 1174 (65.4 %) | **1154 (66.6 %)** | same (0001's +20 removed) |
| `mm_i8_2x4_unrolled` | 1164 (66.0 %) | 1064 (72.2 %) | **1021 (75.2 %)** | **-12.3 %** |
| `gemm_i16` | 526 (73.0 %) | 508 (75.6 %) | 508 (75.6 %) | **-3.4 %** |
| `gemm_bf16` | 581 (33.0 %) | 581 | **453 (42.4 %)** | **-22.0 %** |
| `fir_i16` | 3027 | 3027 | 3027 | same |
| `ew_i8` | 581 | 581 | 581 | same |
| gemm_plan, 4 x 4 cores | 54.8 % of peak | 85.3-85.5 % | 85.39 % median, 85.45 % best | core kernel byte-identical to 0001 |

Static code per call (bundles; accumulator stack stores + loads; operand stack stores + loads):

| kernel | nightly | 0001-0003 |
|---|---|---|
| `mm_i8_2x2` | 69; 0; 0 | 69; 0; 0 |
| `mm_i8_2x4` | 95; 0; 0 | 95; 0; 0 |
| `mm_i8_2x4_unrolled` | 305; 16+16; 57+65 | **239; 0; 7+7** |
| `gemm_i16` | 78; 4+4; 1+1 | **72; 0; 1+1** |
| `gemm_bf16` | 483; 72+72; 18+18 | **347**; 96+96; 18+18 |
| `fir_i16` | 392; 0; 115+115 | same |
| `ew_i8` | 27; 0; 0 | same |

## What the results mean

**No kernel got slower, four got faster.** Not slower than the nightly and not slower than 0001, on the board and
in the static code; the three controls (`mm_i8_2x2`, `fir_i16`, `ew_i8`) compile to instruction-for-instruction
the same code with the nightly and with 0001-0003, so the patches do nothing where they have nothing to do
(`mm_i8_2x4` is identical to the nightly too).

* **`mm_i8_2x4_unrolled`, -12.3 %.** Two separate losses in the nightly. (1) With all 8 accumulators live the
  allocator rotated MAC chains between registers and moved accumulators through the stack (16 + 16 stack moves);
  0001 keeps each chain in one register. (2) LLVM's loop-invariant code motion hoisted all 48 A vectors of a row
  block out of the column loop; they cannot all stay in registers, so they were loaded, stored to the stack and
  loaded back (57 + 65); 0003 moves such loads back next to their use (7 + 7 left). 305 -> 239 bundles.
* **`mm_i8_2x4`, back to the nightly's 1154.** 0001 alone made it 20 cycles slower: the last MAC of one chain
  (only stored afterwards) was allocated before another chain and took that chain's register, which then went
  through the stack (4 + 4). 0002 steers such a chain tail away from registers still needed. The K loop is
  already 8 bundles for 8 MACs, so the kernel cannot gain from register allocation; what remains is outside the
  loop (REPORT.md section 5).
* **`gemm_i16`, -3.4 %.** The same rotation as above on an int16 mmul: 4 + 4 accumulator stack moves gone,
  78 -> 72 bundles. 0001 already gives it; 0002 / 0003 keep it.
* **`gemm_bf16`, -22 %.** bf16 matmuls accumulate in fp32, in the 1024-bit `cm` registers, which 0001 did not
  cover. With 0002's extension the chains stay in place, 483 -> 347 bundles. The stack traffic does not go down
  (72 -> 96 moves): eight `mmul<8,8,8>` fp32 accumulators need all 16 1024-bit registers and the conversion needs
  more, so some spilling is unavoidable. What decides is where the moves sit (`bundlemix.py`): without the hints
  105 of the 192 MACs write the same register `cml0` (the other chains wait in `cmh*` registers and are moved in
  and out), consecutive MACs depend on each other and the schedule fills the MAC latency with 88 nop-only bundles.
  With the hints each chain keeps its register: 28 nop bundles, and 94 of the 192 accumulator stack moves ride in
  a bundle that also issues a MAC (free), so only 98 cost a bundle against 109 before. The 136 bundles saved
  (60 nops, 25 stack-only, 51 other) match the 128 cycles the board saves. This is why the "no loss" rule
  compares bundles, not spill counts. Full table: REPORT.md section 5.
* **gemm_plan stays at 85.4 %.** Its core kernel compiles byte-identically with 0001-0003 and with 0001: an
  earlier, broader version of 0002 changed it and cost 0.7 points (84.71 %), and was restricted until it did not.

What is not improved and why: `mm_i8_2x2` is bound by its B address arithmetic (7 bundles for 4 MACs in the K
loop -- loop strength reduction, not register allocation), `fir_i16` by the unaligned sliding loads (115 + 115
operand stack moves in every compiler), and part of the int8 kernels' remaining cycles are memory bank stalls
that a per-kernel option can remove but a default cannot (it costs gemm_plan 15 points). Details: REPORT.md
sections 5 and 6.
