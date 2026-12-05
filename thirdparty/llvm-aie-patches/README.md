<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# llvm-aie patches

Applied by `script/build_llvm_aie.sh` on top of Xilinx/llvm-aie commit `f09f544d` (the nightly
`22.0.0.2026120415+f09f544d`); `doc/design/llvm_aie_kernel_compiler.md` says what each is for.

| patch | origin | license |
|---|---|---|
| `0001-aie2ps-accumulator-chain-allocation-hints.patch` | our own change to llvm-aie (`AIE2PSRegisterInfo::getRegAllocationHints` + the lit test `acc-chain-regalloc-hints.ll`); also on github.com/huajlogic/llvm-aie, branch `aie2ps-acc-chain-hints`. Its diff context lines are llvm-aie source | Apache-2.0 WITH LLVM-exception (llvm-aie's license) |
