<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# llvm-aie patches

Applied by `script/build_llvm_aie.sh` on top of Xilinx/llvm-aie commit `f09f544d` (the nightly
`22.0.0.2026120415+f09f544d`); `doc/design/llvm_aie_kernel_compiler.md` says what each is for.

| patch | origin | license |
|---|---|---|
| `0001-aie2ps-accumulator-chain-allocation-hints.patch` | our own change to llvm-aie (`AIE2PSRegisterInfo::getRegAllocationHints` + the lit test `acc-chain-regalloc-hints.ll`); also on github.com/huajlogic/llvm-aie, branch `aie2ps-acc-chain-hints`. Its diff context lines are llvm-aie source | Apache-2.0 WITH LLVM-exception (llvm-aie's license) |
| `0002-aie2ps-acc-chain-hints-tails-and-fp32.patch` | our own change on top of 0001: steers an unhinted accumulator chain tail away from registers of chains still being allocated (skipping the allocator's split pieces), extends the hints to 1024-bit (fp32) accumulators, adds the `-aie2ps-acc-chain-hints[-1024]` / `-aie2ps-acc-tail-steer` switches; new lit tests `acc-chain-tail-steer.ll` (IR of `example/llvmaie/mmcore/mm_i8.h`'s `mm_i8_2x4`, our code) and `acc-chain-fp32-hints.ll` (IR of `kmore.h`'s `gemm_bf16`, our code), three existing tests pinned to hints off | Apache-2.0 WITH LLVM-exception |
| `0003-aie2ps-sink-preheader-loads.patch` | our own change: new IR pass `AIESinkPreheaderLoads` (invariant preheader vector loads back into the loop when they exceed the vector register file), lit test `sink-preheader-loads.ll`, pipeline test updated | Apache-2.0 WITH LLVM-exception |

Measured effect of each, kernel by kernel, and how the series was tested (lit, one-core kernels, gemm_plan on the
board): `example/llvmaie/mmcore/REPORT.md`.

