/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The Open-Jev prefill GEMM as an aiehlc library (no main(): aiehlc archives libjev_prefill_lib.a), linked by the
// board app src/APP/jev/board/jev_main.c. One launch: y = W . x for one 4096 x 4096 slice of a Q4G64 matrix and up
// to JP_MR x JP_M tokens (see jev_prefill_kernel.cc for the layouts; the weights come pre-arranged in the jev
// prefill blob, tools/jev_prefill_blob.py).
#include "jev_prefill_host.h"
#include "jev_prefill_kernel.cc"

/* x for one launch, as the plan reads it: the logical x tensor (JP_NXB x JP_XCB bytes) put where the plan's shim
 * BDs read it (the generated aiehlc_plan_arrange, operand 1). Returns the bytes written (what the caller flushes). */
extern "C" long jev_prefill_put_x(const int8_t *x, int8_t *dst) {
    aiehlc_plan_arrange(1, x, dst);
    return aiehlc_plan_bytes(1);
}
extern "C" long jev_prefill_x_bytes(void) { return aiehlc_plan_bytes(1); }
extern "C" long jev_prefill_w_bytes(void) { return aiehlc_plan_bytes(0); }
