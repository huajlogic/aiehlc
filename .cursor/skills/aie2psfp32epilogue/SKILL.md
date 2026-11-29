---
name: aie2psfp32epilogue
description: An int8 x int4 (or int8) AIE2PS kernel with a per-group float scale is many times slower than its MACs (e.g. 297 bundles per 64-K group, 54 VMUL + 51 VADD for 7 VMAC); a bf16 rewrite of the scaling is off by a biased amount (floor rounding); choosing between fp32, bf16 and integer epilogues for quantized GEMM on the AIE.
---
<!-- Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
     SPDX-License-Identifier: Apache-2.0 -->

# fp32 vector math on AIE2PS is emulated

AIE2PS (palmyra) has no fp32 vector multiplier: `aie::mul` / `aie::mac` on `float` vectors and
`aie::to_float(int32 vector)` are built from several bf16 passes (`aie_api/detail/aie2ps/emulated_mul_intrinsics.hpp`,
the magic-number `Fix2Float` in `detail/aie2p/elementary.hpp`). A Q4G64 GEMM that scales every 64-K group in fp32
(`acc += float(dot) * (w_scale * x_scale)`, 64 lanes) spends ~10x more cycles on the scaling than on the
`mmul<4,16,16,int8,int4>`: measured `jev_prefill` 297 bundles per group, 10.7 ms per 4096 x 4096 x 128 launch,
2.27 ms of it data movement.

## Fix used (jev_prefill_kernel.cc `JP_EPI_BF16`)

- the group's int32 dot narrowed to int16 (`to_vector<int16_t>(2)`, |dot| < 2^17) and converted natively
  (`aie::to_float<bfloat16>(v, -2)`);
- the scale `w_scale x x_scale` formed as bf16 x bf16 -> `to_vector<bfloat16>()`;
- `aie::mac(accum<accfloat,64>, bf16, bf16)` -- native.
66 bundles per group, 3.15 ms (4 x 4), 2.07 ms (4 x 8 zoned).

## Trap: the core's default rounding is floor

Every float -> bf16 and every `srs` then rounds the same way, and the 64 groups of a row ADD the bias: max error 0.6
instead of 0.21. Set `aie::set_rounding(aie::rounding_mode::conv_even)` at kernel entry (chess only). Prove the
result against a host reference that reproduces the rounding (`jev_prefill_host.h jph_term`): the board then
matches to ~4e-6.

## Is it accurate enough?

Judge on the model, not on one GEMM: put the same arithmetic in the CPU engine (`qwen_engine.c QW_EPI_BF16`) and
score a golden set. Open-Jev 9B: max |dprob| vs the MI210 6.3 -> 6.6 points, hidden cos unchanged (0.9899) --
inside the W4 noise. An int8-per-1024-chunk variant (`QW_W8A8C`, what `mmul<8,8,8,int8,int8>` with one scale per
1024 K would compute) measured the same (6.6 points, cos 0.9872).

## The int8 form (JP_W8) has the same rounding trap

Converting int4 weights to int8 on the core with `aie::mul(...).to_vector<int8_t>(7)` (srs) also rounds by the core's
mode: without `conv_even` the board was off by up to 0.8 against the exact integer reference, with it 7.6e-6. Set
the rounding once at kernel entry for every path that narrows.
