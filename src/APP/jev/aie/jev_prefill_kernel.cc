/******************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// jev_prefill_kernel.cc -- included by jev_prefill.cc (self test ELF) and jev_prefill_lib.cc (library).
// Prefill int4 GEMM: one launch is y[JP_M tokens][4096 rows] = x[JP_M][4096 K] . W[4096 x 4096]^T, W in the
// qwen blob's Q4G64 chunks (src/APP/qwen/engine/qwen_blob.h: per row block of 16 rows, 4 chunks of 16 K groups
// of 64, a chunk = 16 x 512 B int4 tiles then 16 x 32 B bf16 row scales) -- the same weight bytes the decode
// GEMV (src/APP/qwen/aie/qwen_gemv_kernel.cc) reads, but each weight byte now serves JP_M tokens, not 4.
//
// Why this loop order: a core has 64 KB. It cannot hold x (JP_M x 4096 B), so x is streamed: the core holds
// ONE weight chunk (16 rows x 1024 K) and the x blocks of that K chunk pass by -- 8 tokens x 1024 K int8 + their
// per-64 scales = 8704 B, the size of a weight chunk. The fp32 accumulators of all JP_M tokens x 16 rows are the
// row block's output buffer (JP_M x 64 B), held until its 4 K chunks are done (one output block per row block:
// a shim BD iterates at most 64 times, so 512 B blocks per token block overflowed it). x is the same for every core:
// one broadcast stream, re-read once per row block of the core (JP_U times per launch).
//
// x block (k chunk kc, token block tb) = row kc * JP_TB + tb: int8 tiles [16 groups][2 token quads][4 k16][4][16],
// then fp32 scales [16 groups][2 quads][4]. y row rb = row block rb:
// [token block][2 quads][4 tokens][16 rows] fp32 (JP_M x 64 B), the block a core accumulates into. The math per group
// is qw_matmul_cpu's: int32 dot, times w_scale x x_scale, summed in fp32 in group order.
#include "jev_prefill_host.h"
#pragma aie_debug_level(AIE_DEBUG_FLAG_DISABLE_PARTITIONTEARDOWN)
#ifndef JP_NO_CTRL /* diagnostic: configure over the config bus (no control-packet plane, no kernel config offload) */
#pragma control_plan_op_control_packet
#pragma control_packet_mode(aot)
#ifndef JP_NO_KCO
#pragma KERNELCONFIGOFFLOAD
#endif
#ifdef JP_SBC /* shim BDs, channel enables and the start queue over the control plane (control column 0) */
#pragma control_plan_shim_bd_ctrl
#pragma control_plan_dedicated_shim
#endif
#endif
#ifdef JP_PERSISTENT
#pragma persistent_kernel
#endif

#ifndef JP_M /* tokens per launch: a multiple of 8 */
#define JP_M 128
#endif
#define JP_TB (JP_M / 8) /* token blocks */
#ifndef JP_MR            /* the mesh: JP_MR rows x JP_MC columns of cores; JP_MR x JP_MC x JP_U = 256 row blocks */
#define JP_MR 4
#endif
#ifndef JP_MC
#define JP_MC 4
#endif
#ifndef JP_TR /* 1: mesh rows take TOKEN groups (row pm: tokens [pm JP_M, (pm + 1) JP_M)), columns split the rows */
#define JP_TR 0
#endif
#define JP_XG (1 + JP_TR * (JP_MR - 1))                      /* token groups (x blocks per K chunk x JP_TB) */
#define JP_U (256 / (JP_MC * (JP_MR - JP_TR * (JP_MR - 1)))) /* row blocks per core */
#ifndef JP_R /* row blocks per x pass (1 or 2; JP_U must be a multiple) */
#define JP_R 1
#endif
// w's chunk of (row block rb, K chunk kc): a pair's chunks interleaved, so a core's blocks stay an affine sequence
// (the kernel analysis needs base + i step_i + j step_j). JP_R = 1: rb x 4 + kc, the decode blob's order.
#define JP_WIDX(rb, kc) (((rb) / JP_R * 4 + (kc)) * JP_R + (rb) % JP_R)
#define JP_WIDXH(rb, kc, h) ((((rb) / JP_R * 4 + (kc)) * 2 + (h)) * JP_R + (rb) % JP_R) /* JP_W8HC */
#ifndef JP_PCOL /* the partition's first column (the control-packet column), the mesh in the columns after it */
#define JP_PCOL 2
#endif
#ifndef JP_PCOL_END
#define JP_PCOL_END (JP_PCOL + JP_MC)
#endif
// JP_W8PRE = 1 (with JP_W8H): the chunk carries its int8 conversion precomputed by the converter -- 256 int16
// factors Fq [group][row] at 8192 and 16 fp32 row scales 2^(p-4) at 8704 (8768 B)
#ifndef JP_W8PRE
#define JP_W8PRE 0
#endif
// JP_W8HC = 1 (with JP_W8PRE): w is stored in K halves -- per (row block, K chunk, half): 4096 B of int4 tiles, the
// half's 128 int16 factors [group][row], the 16 fp32 row scales (4416 B) -- loaded, converted and released one by one
#ifndef JP_W8HC
#define JP_W8HC 0
#endif
#define JP_CB (8704 + JP_W8PRE * 64 - JP_W8HC * 4352)
#define JP_NCH (1024 * (1 + JP_W8HC)) /* weight chunks per launch: 256 row blocks x 4 K chunks (x 2 halves) */
#ifndef JP_W8H /* 1 (with JP_W8, JP_R = 2): weight chunks converted in two 512-K halves, x blocks of 512 K */
#define JP_W8H 0
#endif
#define JP_XCB (8704 - JP_W8H * 4544) /* an x block: 8704 B, or 4096 B of A tiles + 64 B (8 fp32 scales) */
#define JP_NXB (JP_XG * 4 * (1 + JP_W8H) * JP_TB)
#define JP_YB (JP_M * 64) /* one row block: JP_M tokens x 16 rows fp32 */

#if JP_TR       /* the column's 4 cores read the same w: one multicast stream per column */
#ifndef JP_RING /* MemTile ring depth of the multicast streams: slack between the cores a stream feeds */
#define JP_RING 2
#endif
#define JP_OPTS_W                                                                                                      \
    {.depth = 2, .share = aie::share::broadcast, .stage = aie::stage::memtile_ring, .ring = JP_RING, .align = 64}
#else
#define JP_OPTS_W {.depth = 2, .stage = aie::stage::memtile_ring, .align = 64}
#endif
#ifndef JP_XDEPTH /* core buffers of x: slack for the 32 cores a row's multicast feeds in lockstep */
#define JP_XDEPTH 2
#endif
#ifdef JP_X_DIRECT /* x straight from the shim, multicast (no MemTile ring) */
#define JP_OPTS_X {.depth = 2, .share = aie::share::broadcast, .align = 64}
#elif defined(JP_X_HELD) /* x read from DDR once PER LAUNCH and held in the MemTile for the launch (no .keep) */
#define JP_OPTS_X {.depth = JP_XDEPTH, .share = aie::share::broadcast, .stage = aie::stage::memtile, .align = 64}
// JP_X_KEEP: x held in the MemTile ACROSS launches (.keep) -- only for a test whose x never changes: the engine's
// next launch would read the first launch's x
#elif defined(JP_X_KEEP)
#define JP_OPTS_X                                                                                                      \
    {.depth = JP_XDEPTH, .share = aie::share::broadcast, .stage = aie::stage::memtile, .keep = true, .align = 64}
#else
#define JP_OPTS_X                                                                                                      \
    {.depth = 2, .share = aie::share::broadcast, .stage = aie::stage::memtile_ring, .ring = JP_RING, .align = 64}
#endif

#if defined(__chess__)
// one 64-K group for 4 tokens: 4 x mmul<4,16,16> int8 x int4, then acc += float(c) * (w_scale x x_scale)
#define JP_GROUP(acc, wt, ws, xt, xs)                                                                                  \
    do {                                                                                                               \
        aie::mmul<4, 16, 16, int8_t, int4> mm_;                                                                        \
        mm_.mul(aie::load_v<64>(xt), aie::load_v<128>(wt).cast_to<int4>());                                            \
        mm_.mac(aie::load_v<64>((xt) + 64), aie::load_v<128>((wt) + 128).cast_to<int4>());                             \
        mm_.mac(aie::load_v<64>((xt) + 128), aie::load_v<128>((wt) + 256).cast_to<int4>());                            \
        mm_.mac(aie::load_v<64>((xt) + 192), aie::load_v<128>((wt) + 384).cast_to<int4>());                            \
        const aie::vector<float, 64> cf_ = aie::to_float(mm_.to_vector<int32_t>(), 0);                                 \
        const aie::accum<accfloat, 16> wsa_(aie::load_v<16>((const bfloat16 *)(ws)));                                  \
        const aie::vector<float, 16> wsf_ = wsa_.to_vector<float>();                                                   \
        const aie::vector<float, 64> sv_ =                                                                             \
            aie::concat(aie::mul(wsf_, (xs)[0]).to_vector<float>(), aie::mul(wsf_, (xs)[1]).to_vector<float>(),        \
                        aie::mul(wsf_, (xs)[2]).to_vector<float>(), aie::mul(wsf_, (xs)[3]).to_vector<float>());       \
        acc = aie::mac(acc, cf_, sv_);                                                                                 \
    } while (0)
// JP_EPI_BF16: the per-group scaling in native bf16 x bf16 -> fp32 accumulate instead of emulated fp32 multiplies
// (AIE2PS has no fp32 vector multiplier: aie::mul on floats is several bf16 passes, ~10x the int4 MACs per group).
// The group's int32 dot is narrowed to int16 (shift 2: |dot| < 2^17) and rounded to bf16, the scale w_s x x_s to
// bf16: ~2^-9 relative per group, averaging over the 64 groups -- below the int8 activation quantization.
#ifdef JP_EPI_BF16
#undef JP_GROUP
#define JP_GROUP(acc, wt, ws, xt, xs)                                                                                  \
    do {                                                                                                               \
        aie::mmul<4, 16, 16, int8_t, int4> mm_;                                                                        \
        mm_.mul(aie::load_v<64>(xt), aie::load_v<128>(wt).cast_to<int4>());                                            \
        mm_.mac(aie::load_v<64>((xt) + 64), aie::load_v<128>((wt) + 128).cast_to<int4>());                             \
        mm_.mac(aie::load_v<64>((xt) + 128), aie::load_v<128>((wt) + 256).cast_to<int4>());                            \
        mm_.mac(aie::load_v<64>((xt) + 192), aie::load_v<128>((wt) + 384).cast_to<int4>());                            \
        const aie::vector<bfloat16, 64> db_ = aie::to_float<bfloat16>(mm_.to_vector<int16_t>(2), -2);                  \
        const aie::vector<bfloat16, 16> wsb_ = aie::load_v<16>((const bfloat16 *)(ws));                                \
        const aie::vector<bfloat16, 64> sb_ = aie::concat(aie::mul(wsb_, (bfloat16)(xs)[0]).to_vector<bfloat16>(),     \
                                                          aie::mul(wsb_, (bfloat16)(xs)[1]).to_vector<bfloat16>(),     \
                                                          aie::mul(wsb_, (bfloat16)(xs)[2]).to_vector<bfloat16>(),     \
                                                          aie::mul(wsb_, (bfloat16)(xs)[3]).to_vector<bfloat16>());    \
        acc = aie::mac(acc, db_, sb_);                                                                                 \
    } while (0)
#endif
#ifdef JP_NOCOMPUTE /* diagnostic: the same data movement, no math (results are wrong) */
#undef JP_GROUP
#define JP_GROUP(acc, wt, ws, xt, xs) (void)(wt)
#endif
#define JP_ACC_LOAD(acc, p) aie::accum<accfloat, 64> acc(aie::load_v<64>(p))
#define JP_ACC_SAVE(p, acc) aie::store_v((p), (acc).to_vector<float>())
#else
// the same math, scalar (x86 trace / emulation)
#define JP_GROUP(acc, wt, ws, xt, xs)                                                                                  \
    do {                                                                                                               \
        for (int m_ = 0; m_ < 4; m_++)                                                                                 \
            for (int n_ = 0; n_ < 16; n_++) {                                                                          \
                int32_t d_ = 0;                                                                                        \
                for (int k_ = 0; k_ < 64; k_++) {                                                                      \
                    const int e_ = (k_ % 16) * 16 + n_, b_ = (wt)[(k_ / 16) * 128 + e_ / 2];                           \
                    const int v_ = (e_ & 1) ? ((b_ >> 4) & 15) : (b_ & 15);                                            \
                    d_ += (v_ >= 8 ? v_ - 16 : v_) * (xt)[(k_ / 16) * 64 + m_ * 16 + k_ % 16];                         \
                }                                                                                                      \
                const uint32_t u_ = (uint32_t)((const uint8_t *)(ws))[2 * n_ + 1] << 24 |                              \
                                    (uint32_t)((const uint8_t *)(ws))[2 * n_] << 16;                                   \
                float w_;                                                                                              \
                memcpy(&w_, &u_, 4);                                                                                   \
                acc[m_ * 16 + n_] += (float)d_ * (w_ * (xs)[m_]);                                                      \
            }                                                                                                          \
    } while (0)
#define JP_ACC_LOAD(acc, p) float *acc = (p)
#define JP_ACC_SAVE(p, acc) (void)(acc)
#endif

// JP_W8: int8 x int8 mmul<8,8,8> (512 MAC per instruction) with ONE scale per (row, 1024-K chunk) instead of one per
// 64-K group. Each arriving weight chunk is converted once (it serves all JP_M tokens): row scale P = 2^p, the
// smallest power of two >= the row's largest group scale; w8 = rne(q4 x Fq / 128) with Fq = s x 2^(11-p) (exact:
// a bf16 times a power of two), so |w8| <= 128 and the effective weight is w8 x 2^(p-4). x is int8 per (token,
// K chunk), laid out as the mmul A tiles: block (kc, tb) = [128 k-tiles][8 tokens][8 k], then 8 fp32 scales.
// Per x block: 2 x 128 mac_8x8_8x8 into int32 (|dot| < 2^24), then out += float(dot) x (x_s x 2^(p-4)).
// The model-level check of these numerics: doc/plan/jev_palmyra.md (QW_W8A8C + QW_W8_POW2 in the CPU engine).
#ifdef JP_W8
#undef JP_OPTS_W
#if JP_TR /* converted, then released at once; one multicast stream per column */
#define JP_OPTS_W                                                                                                      \
    {.depth = JP_R, .share = aie::share::broadcast, .stage = aie::stage::memtile_ring, .ring = JP_RING, .align = 64}
#else
#define JP_OPTS_W {.depth = 1, .stage = aie::stage::memtile_ring, .align = 64} /* converted, then released at once */
#endif
// q = the int16 factor rne(s x 2^(11-p)) of a bf16 scale with bits b, pf = the biased exponent of 2^p
#define JP_W8_FQ(q, b, pf)                                                                                             \
    do {                                                                                                               \
        const int e_ = ((b) >> 7) & 0xFF, m_ = e_ ? (((b) & 0x7F) | 0x80) : 0, sh_ = e_ - (pf) + 4;                    \
        (q) = 0;                                                                                                       \
        if (sh_ >= 0)                                                                                                  \
            (q) = m_ << sh_;                                                                                           \
        else if (sh_ > -16) {                                                                                          \
            const int k_ = -sh_, h_ = 1 << (k_ - 1), r_ = m_ & ((1 << k_) - 1);                                        \
            (q) = (m_ >> k_) + (r_ > h_ || (r_ == h_ && ((m_ >> k_) & 1)));                                            \
        }                                                                                                              \
    } while (0)
// one weight chunk -> w8 [half][k-tile][8 k][8 rows] (the mmul B tiles of rows 0..7 / 8..15), pw[16] = 2^(p-4)
#define JP_W8_SCALES(wb, fq, pw)                                                                                       \
    do {                                                                                                               \
        const uint16_t *sb_ = (const uint16_t *)((wb) + 8192);                                                         \
        for (int n_ = 0; n_ < 16; n_++) {                                                                              \
            int mx_ = 0;                                                                                               \
            for (int g_ = 0; g_ < 16; g_++)                                                                            \
                mx_ = (int)sb_[g_ * 16 + n_] > mx_ ? (int)sb_[g_ * 16 + n_] : mx_;                                     \
            const int pf_ = ((mx_ >> 7) & 0xFF) + ((mx_ & 0x7F) != 0);                                                 \
            const uint32_t pb_ = (uint32_t)(pf_ - 4 > 0 ? pf_ - 4 : 0) << 23;                                          \
            memcpy(&(pw)[n_], &pb_, 4);                                                                                \
            for (int g_ = 0; g_ < 16; g_++) {                                                                          \
                int q_;                                                                                                \
                JP_W8_FQ(q_, (int)sb_[g_ * 16 + n_], pf_);                                                             \
                (fq)[g_ * 16 + n_] = (int16_t)q_;                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
#if defined(__chess__)
#define JP_W8_CONVERT(wb, w8, fq, pw)                                                                                  \
    do {                                                                                                               \
        JP_W8_SCALES(wb, fq, pw);                                                                                      \
        for (int g_ = 0; g_ < 16; g_++) {                                                                              \
            const aie::vector<int16_t, 16> f16_ = aie::load_v<16>((fq) + g_ * 16);                                     \
            const aie::vector<int16_t, 64> f64_ = aie::concat(f16_, f16_, f16_, f16_);                                 \
            for (int kb_ = 0; kb_ < 8; kb_++) {                                                                        \
                const aie::vector<int16_t, 128> v_ =                                                                   \
                    aie::unpack(aie::unpack(aie::load_v<64>((wb) + g_ * 512 + kb_ * 64).cast_to<int4>()));             \
                const aie::vector<int8_t, 64> r0_ = aie::mul(v_.extract<64>(0), f64_).to_vector<int8_t>(7);            \
                const aie::vector<int8_t, 64> r1_ = aie::mul(v_.extract<64>(1), f64_).to_vector<int8_t>(7);            \
                const auto hz_ = aie::interleave_unzip(r0_, r1_, 8);                                                   \
                aie::store_v((w8) + (g_ * 8 + kb_) * 64, hz_.first);                                                   \
                aie::store_v((w8) + 8192 + (g_ * 8 + kb_) * 64, hz_.second);                                           \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
#define JP_W8_BLOCK(xb, w8, pw, acc)                                                                                   \
    do {                                                                                                               \
        aie::mmul<8, 8, 8, int8_t, int8_t> c0_, c1_;                                                                   \
        {                                                                                                              \
            const aie::vector<int8_t, 64> a_ = aie::load_v<64>(xb);                                                    \
            c0_.mul(a_, aie::load_v<64>(w8));                                                                          \
            c1_.mul(a_, aie::load_v<64>((w8) + 8192));                                                                 \
        }                                                                                                              \
        for (int kt_ = 1; kt_ < 128; kt_++)                                                                            \
            chess_prepare_for_pipelining {                                                                             \
                const aie::vector<int8_t, 64> a_ = aie::load_v<64>((xb) + kt_ * 64);                                   \
                c0_.mac(a_, aie::load_v<64>((w8) + kt_ * 64));                                                         \
                c1_.mac(a_, aie::load_v<64>((w8) + 8192 + kt_ * 64));                                                  \
            }                                                                                                          \
        const float *xs_ = (const float *)((xb) + 8192);                                                               \
        const aie::vector<float, 64> xp_ =                                                                             \
            aie::concat(aie::concat(aie::broadcast<float, 8>(xs_[0]), aie::broadcast<float, 8>(xs_[1]),                \
                                    aie::broadcast<float, 8>(xs_[2]), aie::broadcast<float, 8>(xs_[3])),               \
                        aie::concat(aie::broadcast<float, 8>(xs_[4]), aie::broadcast<float, 8>(xs_[5]),                \
                                    aie::broadcast<float, 8>(xs_[6]), aie::broadcast<float, 8>(xs_[7])));              \
        const aie::vector<float, 8> p0_ = aie::load_v<8>(pw), p1_ = aie::load_v<8>((pw) + 8);                          \
        const aie::vector<float, 64> s0_ =                                                                             \
            aie::mul(xp_, aie::concat(aie::concat(p0_, p0_, p0_, p0_), aie::concat(p0_, p0_, p0_, p0_)))               \
                .to_vector<float>();                                                                                   \
        const aie::vector<float, 64> s1_ =                                                                             \
            aie::mul(xp_, aie::concat(aie::concat(p1_, p1_, p1_, p1_), aie::concat(p1_, p1_, p1_, p1_)))               \
                .to_vector<float>();                                                                                   \
        const aie::vector<float, 64> o0_ = aie::mul(aie::to_float(c0_.to_vector<int32_t>()), s0_).to_vector<float>();  \
        const aie::vector<float, 64> o1_ = aie::mul(aie::to_float(c1_.to_vector<int32_t>()), s1_).to_vector<float>();  \
        const auto z_ = aie::interleave_zip(o0_, o1_, 8); /* [token][16 rows] */                                       \
        aie::store_v((acc), aie::add(aie::load_v<64>(acc), z_.first));                                                 \
        aie::store_v((acc) + 64, aie::add(aie::load_v<64>((acc) + 64), z_.second));                                    \
    } while (0)
// JP_W8H: half h (512 K: groups 8h .. 8h + 7) of a chunk -> w8h [row half][64 k-tiles][8 k][8 rows], and one x
// half-block (64 k-tiles, scales at + 4096) through it
#define JP_W8_CONVH(wb, h, w8h, fq)                                                                                    \
    do {                                                                                                               \
        for (int g_ = 8 * (h); g_ < 8 * (h) + 8; g_++) {                                                               \
            const aie::vector<int16_t, 16> f16_ = aie::load_v<16>((fq) + g_ * 16);                                     \
            const aie::vector<int16_t, 64> f64_ = aie::concat(f16_, f16_, f16_, f16_);                                 \
            for (int kb_ = 0; kb_ < 8; kb_++) {                                                                        \
                const aie::vector<int16_t, 128> v_ =                                                                   \
                    aie::unpack(aie::unpack(aie::load_v<64>((wb) + g_ * 512 + kb_ * 64).cast_to<int4>()));             \
                const aie::vector<int8_t, 64> r0_ = aie::mul(v_.extract<64>(0), f64_).to_vector<int8_t>(7);            \
                const aie::vector<int8_t, 64> r1_ = aie::mul(v_.extract<64>(1), f64_).to_vector<int8_t>(7);            \
                const auto hz_ = aie::interleave_unzip(r0_, r1_, 8);                                                   \
                aie::store_v((w8h) + ((g_ - 8 * (h)) * 8 + kb_) * 64, hz_.first);                                      \
                aie::store_v((w8h) + 4096 + ((g_ - 8 * (h)) * 8 + kb_) * 64, hz_.second);                              \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
#define JP_W8_BLOCKH(xb, w8h, pw, acc)                                                                                 \
    do {                                                                                                               \
        aie::mmul<8, 8, 8, int8_t, int8_t> c0_, c1_;                                                                   \
        {                                                                                                              \
            const aie::vector<int8_t, 64> a_ = aie::load_v<64>(xb);                                                    \
            c0_.mul(a_, aie::load_v<64>(w8h));                                                                         \
            c1_.mul(a_, aie::load_v<64>((w8h) + 4096));                                                                \
        }                                                                                                              \
        for (int kt_ = 1; kt_ < 64; kt_++)                                                                             \
            chess_prepare_for_pipelining {                                                                             \
                const aie::vector<int8_t, 64> a_ = aie::load_v<64>((xb) + kt_ * 64);                                   \
                c0_.mac(a_, aie::load_v<64>((w8h) + kt_ * 64));                                                        \
                c1_.mac(a_, aie::load_v<64>((w8h) + 4096 + kt_ * 64));                                                 \
            }                                                                                                          \
        const float *xs_ = (const float *)((xb) + 4096);                                                               \
        const aie::vector<float, 64> xp_ =                                                                             \
            aie::concat(aie::concat(aie::broadcast<float, 8>(xs_[0]), aie::broadcast<float, 8>(xs_[1]),                \
                                    aie::broadcast<float, 8>(xs_[2]), aie::broadcast<float, 8>(xs_[3])),               \
                        aie::concat(aie::broadcast<float, 8>(xs_[4]), aie::broadcast<float, 8>(xs_[5]),                \
                                    aie::broadcast<float, 8>(xs_[6]), aie::broadcast<float, 8>(xs_[7])));              \
        const aie::vector<float, 8> p0_ = aie::load_v<8>(pw), p1_ = aie::load_v<8>((pw) + 8);                          \
        const aie::vector<float, 64> s0_ =                                                                             \
            aie::mul(xp_, aie::concat(aie::concat(p0_, p0_, p0_, p0_), aie::concat(p0_, p0_, p0_, p0_)))               \
                .to_vector<float>();                                                                                   \
        const aie::vector<float, 64> s1_ =                                                                             \
            aie::mul(xp_, aie::concat(aie::concat(p1_, p1_, p1_, p1_), aie::concat(p1_, p1_, p1_, p1_)))               \
                .to_vector<float>();                                                                                   \
        const aie::vector<float, 64> o0_ = aie::mul(aie::to_float(c0_.to_vector<int32_t>()), s0_).to_vector<float>();  \
        const aie::vector<float, 64> o1_ = aie::mul(aie::to_float(c1_.to_vector<int32_t>()), s1_).to_vector<float>();  \
        const auto z_ = aie::interleave_zip(o0_, o1_, 8);                                                              \
        aie::store_v((acc), aie::add(aie::load_v<64>(acc), z_.first));                                                 \
        aie::store_v((acc) + 64, aie::add(aie::load_v<64>((acc) + 64), z_.second));                                    \
    } while (0)
#else
#define JP_W8_CONVERT(wb, w8, fq, pw)                                                                                  \
    do {                                                                                                               \
        JP_W8_SCALES(wb, fq, pw);                                                                                      \
        for (int k_ = 0; k_ < 1024; k_++)                                                                              \
            for (int n_ = 0; n_ < 16; n_++) {                                                                          \
                const int g_ = k_ / 64, e_ = (k_ % 64) * 16 + n_, b_ = (wb)[g_ * 512 + e_ / 2];                        \
                const int v_ = (e_ & 1) ? ((b_ >> 4) & 15) : (b_ & 15), q4_ = v_ >= 8 ? v_ - 16 : v_;                  \
                const int pr_ = q4_ * (fq)[g_ * 16 + n_], q0_ = pr_ >> 7, rm_ = pr_ & 127;                             \
                const int w_ = q0_ + (rm_ > 64 || (rm_ == 64 && (q0_ & 1)));                                           \
                (w8)[(n_ / 8) * 8192 + (k_ / 8) * 64 + (k_ % 8) * 8 + n_ % 8] = (int8_t)w_;                            \
            }                                                                                                          \
    } while (0)
#define JP_W8_BLOCK(xb, w8, pw, acc)                                                                                   \
    do {                                                                                                               \
        const float *xs_ = (const float *)((xb) + 8192);                                                               \
        for (int t_ = 0; t_ < 8; t_++)                                                                                 \
            for (int n_ = 0; n_ < 16; n_++) {                                                                          \
                int32_t d_ = 0;                                                                                        \
                for (int k_ = 0; k_ < 1024; k_++)                                                                      \
                    d_ += (xb)[(k_ / 8) * 64 + t_ * 8 + k_ % 8] *                                                      \
                          (w8)[(n_ / 8) * 8192 + (k_ / 8) * 64 + (k_ % 8) * 8 + n_ % 8];                               \
                (acc)[t_ * 16 + n_] += (float)d_ * (xs_[t_] * (pw)[n_]);                                               \
            }                                                                                                          \
    } while (0)
#define JP_W8_CONVH(wb, h, w8h, fq)                                                                                    \
    do {                                                                                                               \
        for (int k_ = 512 * (h); k_ < 512 * (h) + 512; k_++)                                                           \
            for (int n_ = 0; n_ < 16; n_++) {                                                                          \
                const int g_ = k_ / 64, e_ = (k_ % 64) * 16 + n_, b_ = (wb)[g_ * 512 + e_ / 2];                        \
                const int v_ = (e_ & 1) ? ((b_ >> 4) & 15) : (b_ & 15), q4_ = v_ >= 8 ? v_ - 16 : v_;                  \
                const int pr_ = q4_ * (fq)[g_ * 16 + n_], q0_ = pr_ >> 7, rm_ = pr_ & 127;                             \
                const int kl_ = k_ - 512 * (h);                                                                        \
                (w8h)[(n_ / 8) * 4096 + (kl_ / 8) * 64 + (kl_ % 8) * 8 + n_ % 8] =                                     \
                    (int8_t)(q0_ + (rm_ > 64 || (rm_ == 64 && (q0_ & 1))));                                            \
            }                                                                                                          \
    } while (0)
#define JP_W8_BLOCKH(xb, w8h, pw, acc)                                                                                 \
    do {                                                                                                               \
        const float *xs_ = (const float *)((xb) + 4096);                                                               \
        for (int t_ = 0; t_ < 8; t_++)                                                                                 \
            for (int n_ = 0; n_ < 16; n_++) {                                                                          \
                int32_t d_ = 0;                                                                                        \
                for (int k_ = 0; k_ < 512; k_++)                                                                       \
                    d_ += (xb)[(k_ / 8) * 64 + t_ * 8 + k_ % 8] *                                                      \
                          (w8h)[(n_ / 8) * 4096 + (k_ / 8) * 64 + (k_ % 8) * 8 + n_ % 8];                              \
                (acc)[t_ * 16 + n_] += (float)d_ * (xs_[t_] * (pw)[n_]);                                               \
            }                                                                                                          \
    } while (0)
#endif
#endif

#if defined(JP_NOCOMPUTE) && defined(JP_W8) /* diagnostic: the int8 path's data movement alone */
#undef JP_W8_CONVH
#undef JP_W8_BLOCKH
#define JP_W8_CONVH(wb, h, w8h, fq) (void)(wb)
#define JP_W8_BLOCKH(xb, w8h, pw, acc) (void)(xb)
#endif

// Core (pm, pn) computes row blocks rb = (JP_MC pm + pn) JP_U + u, u < JP_U (w's chunk (rb, kc) at
// JP_WIDX(rb, kc) x 8704). JP_YCOL = 0 (default): y = [256 row blocks][JP_YB], gathered per mesh ROW (proven up to 4 x
// 8; a row gather of more than ~12 cores runs out of shim BDs, of more than 15 out of packet ids -- id 16 is the
// control plane's). JP_YCOL = 1: y declared [mesh column][...] with row block rb at (JP_MR pn + pm) JP_U + u, so dim 0
// follows the mesh column and the output is gathered per mesh COLUMN -- builds, flowcheck OK, but HANGS on the board (y
// never reaches the shim S2MM though every switch register on the path reads right; open, see doc/plan/jev_palmyra.md).
// Shape macros are arithmetic, not #if: aiehlc reads `aie::shape<...>` and the #defines from the text.
#ifndef JP_YCOL
#define JP_YCOL 0
#endif
// JP_TR = 1: the 4 cores of a mesh column compute the same row blocks for 4 token groups -- they share w (one
// multicast stream up the column, read from DDR once) and each mesh row reads only its token group's x: per token
// 1/4 of the weight traffic and 1/32 ... of the x copies of JP_TR = 0 on 4 x 32 (x was 139 KB/token, read per column).
#define JP_RB(pm, pn, u) (((1 - JP_TR) * (pm) * JP_MC + (pn)) * JP_U + (u))
#define JP_Y_D0 (JP_YCOL * JP_MC + (1 - JP_YCOL) * (256 / JP_R))
#define JP_Y_D1 (JP_YCOL * JP_MR * JP_U * JP_YB + (1 - JP_YCOL) * JP_R * JP_YB)
__global__ void jev_prefill(aie::port<input_window_int8 *, aie::shape<JP_NCH, JP_CB>> w,
                            aie::port<input_window_int8 *, aie::shape<JP_NXB, JP_XCB>> x,
                            aie::port<output_window_int8 *, aie::shape<JP_Y_D0, JP_Y_D1>> y) {
    const int pm = aie::program_id(0), pn = aie::program_id(1);
#if defined(__chess__) && (defined(JP_EPI_BF16) || defined(JP_W8))
    /* the core's default rounding is floor: every bf16 conversion biased the same way, so the error of the 64 groups
     * ADDED (max 0.6 on the board vs 0.25 with round-to-nearest in the x86 emulation) */
    aie::set_rounding(aie::rounding_mode::conv_even);
#endif
    // JP_R row blocks per x pass: each x block serves JP_R x 16 rows. The core's x stream (~4 GB/s, one 32-bit port)
    // carried JP_U x 4 x JP_TB blocks per launch -- with JP_R = 2 half as many. The JP_R weight chunks and JP_R
    // output accumulators are the w / y ports' two slots, so core memory does not grow.
#if defined(JP_W8) && JP_W8H
    alignas(64) static int8_t w8h[JP_R][8192]; /* per row block: the converted K half [row half][64 k-tiles][64] */
#if !JP_W8PRE
    alignas(32) static int16_t fqr[JP_R][256];
#endif
    alignas(32) static float pwr[JP_R][16];
#elif defined(JP_W8)
    alignas(64) static int8_t w8[2 * 8192]; /* the converted chunk: [half][k-tile][8 k][8 rows] */
    alignas(32) static int16_t fq[256];     /* its factors [group][row] */
    alignas(32) static float pw[16];        /* its row scales 2^(p-4) */
#endif
    for (int u = 0; u < JP_U; u += JP_R) {
        // The JP_R row blocks' outputs are their accumulators, held from the first K chunk to the commit -- as ONE
        // y block of JP_R x JP_YB (adjacent in y in both layouts): the output window API hands out the same buffer
        // to a second acquire before a release, so two store_buffer calls made the pair share one accumulator.
        float *acc_y[JP_R];
        {
            const int y0 = JP_YCOL ? pn : JP_RB(pm, pn, u) / JP_R, y1 = JP_YCOL ? (pm * JP_U + u) * JP_YB : 0;
            float *yb = (float *)aie::store_buffer(y, {y0, y1}, {1, JP_R * JP_YB}, {.depth = 2});
            for (int r = 0; r < JP_R; r++)
                acc_y[r] = yb + r * (JP_YB / 4);
            for (int i = 0; i < JP_R * JP_TB * 128; i++)
                yb[i] = 0;
        }
        for (int kc = 0; kc < 4; kc++) {
#if defined(JP_W8) && JP_W8HC
            for (int h = 0; h < 2; h++) {
                const int8_t *wh[JP_R];
                for (int r = 0; r < JP_R; r++)
                    wh[r] = aie::load_buffer(w, {JP_WIDXH(JP_RB(pm, pn, u + r), kc, h), 0}, {1, JP_CB}, JP_OPTS_W);
                for (int r = 0; r < JP_R; r++) {
                    for (int i = 0; i < 16; i++)
                        pwr[r][i] = ((const float *)(wh[r] + 4096 + 256))[i];
                    /* the half's tiles start at 0 and its factors at 4096: present them as a chunk whose half h
                       sits at group 8h (CONVH reads groups 8h.. at wb + g 512 and fq + g 16) */
                    JP_W8_CONVH(wh[r] - h * 4096, h, w8h[r], (const int16_t *)(wh[r] + 4096) - h * 128);
                }
                for (int r = 0; r < JP_R; r++)
                    aie::release(w);
                for (int tb = 0; tb < JP_TB; tb++) {
                    const int8_t *xb =
                        aie::load_buffer(x, {((JP_TR * pm * 4 + kc) * 2 + h) * JP_TB + tb, 0}, {1, JP_XCB}, JP_OPTS_X);
                    for (int r = 0; r < JP_R; r++)
                        JP_W8_BLOCKH(xb, w8h[r], pwr[r], acc_y[r] + tb * 128);
                    aie::release(x);
                }
            }
#else
            const int8_t *wb[JP_R];
            for (int r = 0; r < JP_R; r++)
                wb[r] = aie::load_buffer(w, {JP_WIDX(JP_RB(pm, pn, u + r), kc), 0}, {1, JP_CB}, JP_OPTS_W);
#if defined(JP_W8) && JP_W8H
#if JP_W8PRE
            for (int r = 0; r < JP_R; r++) /* the factors and row scales come with the chunk */
                for (int i = 0; i < 16; i++)
                    pwr[r][i] = ((const float *)(wb[r] + 8704))[i];
#define JP_FQ(r) ((const int16_t *)(wb[r] + 8192))
#else
            for (int r = 0; r < JP_R; r++)
                JP_W8_SCALES(wb[r], fqr[r], pwr[r]);
#define JP_FQ(r) (fqr[r])
#endif
            for (int h = 0; h < 2; h++) {
                for (int r = 0; r < JP_R; r++)
                    JP_W8_CONVH(wb[r], h, w8h[r], JP_FQ(r));
                if (h == 1)
                    for (int r = 0; r < JP_R; r++)
                        aie::release(w);
                for (int tb = 0; tb < JP_TB; tb++) {
                    const int8_t *xb =
                        aie::load_buffer(x, {((JP_TR * pm * 4 + kc) * 2 + h) * JP_TB + tb, 0}, {1, JP_XCB}, JP_OPTS_X);
                    for (int r = 0; r < JP_R; r++)
                        JP_W8_BLOCKH(xb, w8h[r], pwr[r], acc_y[r] + tb * 128);
                    aie::release(x);
                }
            }
#elif defined(JP_W8)
            JP_W8_CONVERT(wb[0], w8, fq, pw);
            aie::release(w);
            for (int tb = 0; tb < JP_TB; tb++) {
                const int8_t *xb = aie::load_buffer(x, {(JP_TR * pm * 4 + kc) * JP_TB + tb, 0}, {1, JP_CB}, JP_OPTS_X);
                JP_W8_BLOCK(xb, w8, pw, acc_y[0] + tb * 128);
                aie::release(x);
            }
#else
            for (int tb = 0; tb < JP_TB; tb++) {
                const int8_t *xb = aie::load_buffer(x, {(JP_TR * pm * 4 + kc) * JP_TB + tb, 0}, {1, JP_CB}, JP_OPTS_X);
                for (int r = 0; r < JP_R; r++)
                    for (int q = 0; q < 2; q++) {
                        JP_ACC_LOAD(acc, acc_y[r] + (tb * 2 + q) * 64);
                        for (int gg = 0; gg < 16; gg++)
                            JP_GROUP(acc, wb[r] + gg * 512, wb[r] + 8192 + gg * 32, xb + gg * 512 + q * 256,
                                     (const float *)(xb + 8192) + gg * 8 + q * 4);
                        JP_ACC_SAVE(acc_y[r] + (tb * 2 + q) * 64, acc);
                    }
                aie::release(x);
            }
            for (int r = 0; r < JP_R; r++)
                aie::release(w);
#endif
#endif
        }
        aie::commit(y);
    }
}

/* one launch */
extern "C" void jev_prefill_launch(int8_t *w, int8_t *x, int8_t *y) {
    __Runtime_ctrl_high_throughput_enable(1);
    __Runtime_ctrl_pmap_enable(0);
    aieSetDevice(0);
    aieArray device;
    aieMesh mesh = device.partition({JP_PCOL, JP_PCOL_END, 0, 6}, JP_MR, JP_MC); // + the control-packet column
    jev_prefill<<<mesh>>>(w, x, y);
}
