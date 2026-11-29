/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// Self test ELF of the Open-Jev prefill GEMM: one launch is y[JP_M][4096] = x[JP_M][4096] . W^T with W in the
// qwen blob's Q4G64 chunks (see jev_prefill_kernel.cc), checked against the scalar reference and timed.
#include "jev_prefill_host.h"
#include "jev_prefill_kernel.cc"

int main() { return jp_selftest(jev_prefill_launch); }
