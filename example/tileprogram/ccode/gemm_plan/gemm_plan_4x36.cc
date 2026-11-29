// Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// gemm_plan on the whole palmyra array: 4 rows x 36 columns, partition columns 0..35. The control-packet plane
// needs a column outside the mesh (planControlColumn: partition cols >= mesh cols + 1), and a 36-wide mesh
// leaves none, so this entry drops gemm_plan.cc's control-plane pragmas (with them the data plane is placed at
// columns 1..36, past the array's last column 35) and configures over the host bus once; the persistent kernel
// keeps that one-time. Open-Jev's roles (doc/plan/jev_palmyra.md, milestone J3): A = a weight matrix,
// B = 2 x 36 x 64 = 4608 activation tokens (one 64-token tile per core), C = Y^T.
#pragma aie_debug_level(AIE_DEBUG_FLAG_DISABLE_PARTITIONTEARDOWN)
#ifndef GP_NO_TILE_MAJOR
#pragma output_tile_major
#endif
#pragma persistent_kernel
#ifndef GP_HW_COLS
#define GP_HW_COLS 36
#endif
#define GP_PART_START 0
#ifndef GP_PART_END
#define GP_PART_END (GP_HW_COLS - 1) /* columns 0..cols-1, no control column (36: the whole array) */
#endif
#define GP_N (2 * GP_HW_COLS * 64)
#define GP_M 4096
#define GP_K 4096
#include "gemm_plan_body.cc"
