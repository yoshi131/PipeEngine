// Portions adapted from Strata 0.2.42, engine/src/glimmer/glimmer_tc16_wide.cuh
// Copyright (c) 2026 Niko1221 and the Strata contributors
// MIT License. See notices/Strata.txt for the full terms.
template <int QTYPE, int RM, int NTILES, bool SPLIT_K = false, bool USE_RAW592 = false>
__global__ void __launch_bounds__(256) k_tc16_iq3_pack24(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 860) && (__CUDA_ARCH__ != 890)
    static_assert(QTYPE == 18 || QTYPE == 21, "IQ3_XXS or IQ3_S");
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (USE_RAW592 || NTILES != 1) ? 1 : 2;
    constexpr int ACT_BN = USE_RAW592 ? 1 : BN;
    constexpr int RAW_BN = USE_RAW592 ? BN : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = (QTYPE == 18) ? 98 : 110;
    constexpr int PAIR_BYTES = CHUNK_BYTES * 2;
    constexpr int SEGS = (QTYPE == 18) ? 13 : 15;
    constexpr int STRIDE = (QTYPE == 18) ? 208 : 240;
    constexpr int GRID_U32 = (QTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][ACT_BN][528];
            alignas(16) __half dx[ACT_STAGES][16][ACT_BN];
        } act;
        struct {
            alignas(16) uint8_t raw[RAW_BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_tc16_iq3_pack24 SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (QTYPE == 18) {
        stage_u32_grid<256>(s_grid, strata::nemochonk::iq::c_iq3xxs_grid, tid);
        stage_ksigns_iq2xs(s_ksigns, tid);
    } else {
        stage_u32_grid<512>(s_grid, strata::nemochonk::iq::c_iq3s_grid, tid);
    }
    const bool tile_has_edge = false;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = 0;
        row_off1[rm] = 0;
    }
    load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    if constexpr (USE_RAW592) {
        stage_act_raw592_k512<RAW_BN>(xraw_tile, p_beg, tid, xrow_bytes, T_cur, u.ract.raw);
    } else {
        stage_act_k512<ACT_BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    }
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, p_lo = tig >> 1, s_sh = 4 * (tig & 1);

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (!USE_RAW592 && ACT_STAGES == 2) {
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (USE_RAW592) {
                        const int boff = b_act * 36;
                        b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][boff + 4 + tig * 4]);
                        b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][boff + 4 + 16 + tig * 4]);
                        dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][boff]));
                        dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][boff]));
                    } else {
                        b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_h[nt] = __low2float(hdx);
                        dx1_h[nt] = __high2float(hdx);
                    }
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                float dw0 = 0.0f, dw1 = 0.0f;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if constexpr (QTYPE == 18) {
                    const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                    const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                    const uint32_t aux0 = v0 ? ((hf == 0) ? smem_u32_m2(blk0 + 66 + 4 * b) : smem_u32_a4(blk0 + 66 + 4 * b)) : 0u;
                    const uint32_t aux1 = v1 ? ((hf == 0) ? smem_u32_m2(blk1 + 66 + 4 * b) : smem_u32_a4(blk1 + 66 + 4 * b)) : 0u;
                    dw0 = v0 ? (d0_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux0 >> 28) + 1u))) : 0.0f;
                    dw1 = v1 ? (d1_all * tc16_i32_to_f32(static_cast<int32_t>(2u * (aux1 >> 28) + 1u))) : 0.0f;
                    a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                              s_ksigns[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                    a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                              s_ksigns[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                    a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                              s_ksigns[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                    a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                              s_ksigns[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                } else {
                    const float d0_all = v0 ? smem_f16_a2(blk0) : 0.0f;
                    const float d1_all = v1 ? smem_f16_a2(blk1) : 0.0f;
                    const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                    const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                    dw0 = d0_all * tc16_i32_to_f32(static_cast<int32_t>(ls0));
                    dw1 = d1_all * tc16_i32_to_f32(static_cast<int32_t>(ls1));
                    const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
                    const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
                    a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                              blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                    a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                              blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                    a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                              blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                    a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                              blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (USE_RAW592) {
                __syncthreads();
                stage_act_raw592_k512<RAW_BN>(xraw_tile, p + 1, tid, xrow_bytes, T_cur, u.ract.raw);
            } else if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}
template <int RM, int NTILES, bool SPLIT_K = false, bool USE_RAW592 = false>
__global__ void __launch_bounds__(256) k_tc16_iq2s_pack24(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800) && (__CUDA_ARCH__ != 860) && (__CUDA_ARCH__ != 890)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = 1;
    constexpr int ACT_BN = USE_RAW592 ? 1 : BN;
    constexpr int RAW_BN = USE_RAW592 ? BN : 1;
    constexpr bool USE_SMEM_GRID = (NTILES <= 4);
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 82;
    constexpr int PAIR_BYTES = 164;
    constexpr int SEGS = 11;
    constexpr int STRIDE = 176;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][USE_SMEM_GRID ? 1024 : 1];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][ACT_BN][528];
            alignas(16) __half dx[ACT_STAGES][16][ACT_BN];
        } act;
        struct {
            alignas(16) uint8_t raw[RAW_BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "k_tc16_iq2s_pack24 SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    if constexpr (USE_SMEM_GRID) {
        stage_grid_split_u64<1024>(s_grid, strata::nemochonk::iq::c_iq2s_grid, tid);
    }
    const bool tile_has_edge = false;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = 0;
        row_off1[rm] = 0;
    }
    load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    if constexpr (USE_RAW592) {
        stage_act_raw592_k512<RAW_BN>(xraw_tile, p_beg, tid, xrow_bytes, T_cur, u.ract.raw);
    } else {
        stage_act_k512<ACT_BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    }
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const uint32_t* const g_half = reinterpret_cast<const uint32_t*>(strata::nemochonk::iq::c_iq2s_grid) + half_w;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (!USE_RAW592 && ACT_STAGES == 2) {
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = 0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (USE_RAW592) {
                        const int boff = b_act * 36;
                        dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][boff]));
                        dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][boff]));
                    } else {
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_h[nt] = __low2float(hdx);
                        dx1_h[nt] = __high2float(hdx);
                    }
                }
            }
            float d0_r[RM], d1_r[RM];
            uint8_t scb0_r[RM], scb1_r[RM], qh0_r[RM], qh1_r[RM];
            uint8_t off0_r[RM], off1_r[RM];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                off0_r[rm] = v0 ? static_cast<uint8_t>((row_off0[rm] + p_mod) & 15u) : 0u;
                off1_r[rm] = v1 ? static_cast<uint8_t>((row_off1[rm] + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                d0_r[rm] = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                d1_r[rm] = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                scb0_r[rm] = v0 ? blk0[74 + b] : 0u;
                scb1_r[rm] = v1 ? blk1[74 + b] : 0u;
                qh0_r[rm] = v0 ? blk0[66 + b] : 0u;
                qh1_r[rm] = v1 ? blk1[66 + b] : 0u;
            }
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const int l = h16 * 2 + l_lo;
                uint32_t b0_h[HOIST_N];
                if constexpr (RM > 1) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        if constexpr (USE_RAW592) {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][b_act * 36 + 4 + h16 * 16 + tig * 4]);
                        } else {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                        }
                    }
                }
#pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    const float dw0 = v0 ? (d0_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb0_r[rm] >> 4) : (scb0_r[rm] & 0xFu)))) : 0.0f;
                    const float dw1 = v1 ? (d1_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb1_r[rm] >> 4) : (scb1_r[rm] & 0xFu)))) : 0.0f;
                    const uint32_t i0 = v0 ? (static_cast<uint32_t>(blk0[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh0_r[rm] >> (2 * l)) & 3u) << 8)) : 0u;
                    const uint32_t i1 = v1 ? (static_cast<uint32_t>(blk1[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh1_r[rm] >> (2 * l)) & 3u) << 8)) : 0u;
                    const uint32_t g0 = v0 ? (USE_SMEM_GRID ? my_grid[i0] : __ldg(g_half + (i0 << 1))) : 0u;
                    const uint32_t g1 = v1 ? (USE_SMEM_GRID ? my_grid[i1] : __ldg(g_half + (i1 << 1))) : 0u;
                    const uint8_t sb0 = v0 ? blk0[34 + 4 * b + l] : 0u;
                    const uint8_t sb1 = v1 ? blk1[34 + 4 * b + l] : 0u;
                    const uint32_t a0 = v0 ? apply_sign_nib4(g0, half_w ? (sb0 >> 4) : (sb0 & 0xFu)) : 0u;
                    const uint32_t a1 = v1 ? apply_sign_nib4(g1, half_w ? (sb1 >> 4) : (sb1 & 0xFu)) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v;
                        float dx0_v, dx1_v;
                        if constexpr (RM > 1) {
                            b0_v = b0_h[nt];
                            dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                            const int t0 = nt * 8 + 2 * tig;
                            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                            dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        }
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0_v);
                        acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (USE_RAW592) {
                __syncthreads();
                stage_act_raw592_k512<RAW_BN>(xraw_tile, p + 1, tid, xrow_bytes, T_cur, u.ract.raw);
            } else if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}
template <int RM, int NTILES, bool SPLIT_K = false, bool USE_RAW592 = false>
__global__ void __launch_bounds__(256) k_tc16_iq2xs_pack24(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ != 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (!USE_RAW592 && NTILES <= 2) ? 2 : 1;
    constexpr int ACT_BN = USE_RAW592 ? 1 : BN;
    constexpr int RAW_BN = USE_RAW592 ? BN : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 74;
    constexpr int PAIR_BYTES = 148;
    constexpr int SEGS = 10;
    constexpr int STRIDE = 176;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][512];
    __shared__ alignas(16) uint8_t s_ksigns[128];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][ACT_BN][528];
            alignas(16) __half dx[ACT_STAGES][16][ACT_BN];
        } act;
        struct {
            alignas(16) uint8_t raw[RAW_BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(s_ksigns) + sizeof(u) <= 49152u, "k_tc16_iq2xs_pack24 SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    stage_grid_split_u64<512>(s_grid, strata::nemochonk::iq::c_iq2xs_grid, tid);
    stage_ksigns_iq2xs(s_ksigns, tid);
    const bool tile_has_edge = false;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = 0;
        row_off1[rm] = 0;
    }
    load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    if constexpr (USE_RAW592) {
        stage_act_raw592_k512<RAW_BN>(xraw_tile, p_beg, tid, xrow_bytes, T_cur, u.ract.raw);
    } else {
        stage_act_k512<ACT_BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    }
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (!USE_RAW592 && ACT_STAGES == 2) {
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int t0 = nt * 8 + 2 * tig;
                    if constexpr (USE_RAW592) {
                        const int boff = b_act * 36;
                        dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][boff]));
                        dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][boff]));
                    } else {
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_h[nt] = __low2float(hdx);
                        dx1_h[nt] = __high2float(hdx);
                    }
                }
            }
            float d0_r[RM], d1_r[RM];
            uint8_t scb0_r[RM], scb1_r[RM], off0_r[RM], off1_r[RM];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                off0_r[rm] = v0 ? static_cast<uint8_t>((row_off0[rm] + p_mod) & 15u) : 0u;
                off1_r[rm] = v1 ? static_cast<uint8_t>((row_off1[rm] + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                d0_r[rm] = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                d1_r[rm] = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                scb0_r[rm] = v0 ? blk0[66 + b] : 0u;
                scb1_r[rm] = v1 ? blk1[66 + b] : 0u;
            }
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                const int l = h16 * 2 + l_lo;
                uint32_t b0_h[HOIST_N];
                if constexpr (RM > 1) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        if constexpr (USE_RAW592) {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][b_act * 36 + 4 + h16 * 16 + tig * 4]);
                        } else {
                            b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                        }
                    }
                }
#pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    const float dw0 = v0 ? (d0_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb0_r[rm] >> 4) : (scb0_r[rm] & 0xFu)))) : 0.0f;
                    const float dw1 = v1 ? (d1_r[rm] * (0.5f + tc16_i32_to_f32(h16 ? (scb1_r[rm] >> 4) : (scb1_r[rm] & 0xFu)))) : 0.0f;
                    const uint16_t q0 = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l) * 2) : 0u;
                    const uint16_t q1 = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l) * 2) : 0u;
                    const uint32_t g0 = v0 ? my_grid[q0 & 511u] : 0u;
                    const uint32_t g1 = v1 ? my_grid[q1 & 511u] : 0u;
                    const uint8_t s0 = v0 ? s_ksigns[q0 >> 9] : 0u;
                    const uint8_t s1 = v1 ? s_ksigns[q1 >> 9] : 0u;
                    const uint32_t a0 = v0 ? apply_sign_nib4(g0, half_w ? (s0 >> 4) : (s0 & 0xFu)) : 0u;
                    const uint32_t a1 = v1 ? apply_sign_nib4(g1, half_w ? (s1 >> 4) : (s1 & 0xFu)) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v;
                        float dx0_v, dx1_v;
                        if constexpr (RM > 1) {
                            b0_v = b0_h[nt];
                            dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                            const int t0 = nt * 8 + 2 * tig;
                            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                            dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        }
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0_v);
                        acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (USE_RAW592) {
                __syncthreads();
                stage_act_raw592_k512<RAW_BN>(xraw_tile, p + 1, tid, xrow_bytes, T_cur, u.ract.raw);
            } else if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<ACT_BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_q2k_pack24(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (NTILES <= 2) ? 2 : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 84;
    constexpr int PAIR_BYTES = 168;
    constexpr int SEGS = 12;
    constexpr int STRIDE = 208;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = false;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
            alignas(16) int16_t xs16[ACT_STAGES][32][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q2k_pack24 SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = 0;
        row_off1[rm] = 0;
    }
    load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 2>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], nullptr, u.act.xs16[0]);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 2>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot], nullptr, u.act.xs16[next_slot]);
            }
        }
        const uint32_t p_mod = 0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            uint32_t b0_h[HOIST_N], b1_h[HOIST_N];
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            int32_t s0l_h[HOIST_N], s0h_h[HOIST_N], s1l_h[HOIST_N], s1h_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                    b1_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                    s0l_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0]);
                    s1l_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0 + 1]);
                    s0h_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0]);
                    s1h_h[nt] = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0 + 1]);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint32_t off0 = v0 ? ((static_cast<uint32_t>(row_off0[rm]) + p_mod) & 15u) : 0u;
                const uint32_t off1 = v1 ? ((static_cast<uint32_t>(row_off1[rm]) + p_mod) & 15u) : 0u;
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0 = __low2float(dm0), dm_0 = __high2float(dm0);
                const float d1 = __low2float(dm1), dm_1 = __high2float(dm1);
                const uint16_t sc16_0 = v0 ? smem_u16_a2(blk0 + 2 * b) : 0u;
                const uint16_t sc16_1 = v1 ? smem_u16_a2(blk1 + 2 * b) : 0u;
                const uint32_t sc0_lo = sc16_0 & 0xFu, mn0_lo = (sc16_0 >> 4) & 0xFu;
                const uint32_t sc0_hi = (sc16_0 >> 8) & 0xFu, mn0_hi = (sc16_0 >> 12) & 0xFu;
                const uint32_t sc1_lo = sc16_1 & 0xFu, mn1_lo = (sc16_1 >> 4) & 0xFu;
                const uint32_t sc1_hi = (sc16_1 >> 8) & 0xFu, mn1_hi = (sc16_1 >> 12) & 0xFu;
                const uint32_t raw0_lo = v0 ? smem_u32_a4(blk0 + 16 + 32 * n + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? smem_u32_a4(blk0 + 16 + 32 * n + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? smem_u32_a4(blk1 + 16 + 32 * n + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? smem_u32_a4(blk1 + 16 + 32 * n + 16 + tig * 4) : 0u;
                const uint32_t a0 = ((raw0_lo >> shift) & 0x03030303u) * sc0_lo;
                const uint32_t a2 = ((raw0_hi >> shift) & 0x03030303u) * sc0_hi;
                const uint32_t a1 = ((raw1_lo >> shift) & 0x03030303u) * sc1_lo;
                const uint32_t a3 = ((raw1_hi >> shift) & 0x03030303u) * sc1_hi;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    uint32_t b0_v, b1_v;
                    float dx0_v, dx1_v;
                    int32_t s0l, s0h, s1l, s1h;
                    if constexpr (RM > 1) {
                        b0_v = b0_h[nt]; b1_v = b1_h[nt];
                        dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        s0l = s0l_h[nt]; s0h = s0h_h[nt];
                        s1l = s1l_h[nt]; s1h = s1h_h[nt];
                    } else {
                        const int tg = nt * 8 + g;
                        b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + tig * 4]);
                        b1_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + 16 + tig * 4]);
                        const int t0 = nt * 8 + 2 * tig;
                        const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                        dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        s0l = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0]);
                        s1l = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 0][t0 + 1]);
                        s0h = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0]);
                        s1h = static_cast<int32_t>(u.act.xs16[act_slot][b_act * 2 + 1][t0 + 1]);
                    }
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_v, b1_v);
                    const int32_t m00 = static_cast<int32_t>(mn0_lo) * s0l + static_cast<int32_t>(mn0_hi) * s0h;
                    const int32_t m01 = static_cast<int32_t>(mn0_lo) * s1l + static_cast<int32_t>(mn0_hi) * s1h;
                    const int32_t m10 = static_cast<int32_t>(mn1_lo) * s0l + static_cast<int32_t>(mn1_hi) * s0h;
                    const int32_t m11 = static_cast<int32_t>(mn1_lo) * s1l + static_cast<int32_t>(mn1_hi) * s1h;
                    acc[rm][nt][0] = fmaf(dx0_v, fmaf(d0, tc16_i32_to_f32(d[0]), -dm_0 * tc16_i32_to_f32(m00)), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dx1_v, fmaf(d0, tc16_i32_to_f32(d[1]), -dm_0 * tc16_i32_to_f32(m01)), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dx0_v, fmaf(d1, tc16_i32_to_f32(d[2]), -dm_1 * tc16_i32_to_f32(m10)), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dx1_v, fmaf(d1, tc16_i32_to_f32(d[3]), -dm_1 * tc16_i32_to_f32(m11)), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 2>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0], nullptr, u.act.xs16[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}
template <int RM, int NTILES, bool SPLIT_K = false>
__global__ void __launch_bounds__(256) k_tc16_q3k_pack24(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T, int num_splits = 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int ACT_STAGES = (NTILES <= 2) ? 2 : 1;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 110;
    constexpr int PAIR_BYTES = 220;
    constexpr int SEGS = 15;
    constexpr int STRIDE = 240;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int p_per = SPLIT_K ? ((pairs + num_splits - 1) / num_splits) : pairs;
    const int p_beg = SPLIT_K ? (sk * p_per) : 0;
    const int p_end = SPLIT_K ? min(pairs, p_beg + p_per) : pairs;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const bool tile_has_edge = false;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + (SPLIT_K ? (static_cast<size_t>(sk) * T + t_base) : static_cast<size_t>(t_base)) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[ACT_STAGES][BN][528];
            alignas(16) __half dx[ACT_STAGES][16][BN];
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(u) <= 49152u, "k_tc16_q3k_pack24 SMEM <= 48 KiB");

    if (m0 >= n_out) {
        pdl::wait();
        pdl::trigger();
        return;
    }
    if constexpr (SPLIT_K) {
        if (p_beg >= p_end) {
            pdl::wait();
            pdl::trigger();
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_rm = m0 + rm * 16;
                for (int idx = tid; idx < T_cur * 16; idx += 256) {
                    const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                    if (row < n_out) y_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
                }
            }
            return;
        }
    }
    const int w_row0 = tid >> 4, w_seg = tid & 15;
    uint8_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = 0;
        row_off1[rm] = 0;
    }
    load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    pdl::wait();
    pdl::trigger();
    stage_act_k512<BN, 0>(xq_tile, p_beg, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, p_beg, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, s = b & 3;
    const uint32_t hshift = static_cast<uint32_t>(4 * n + s);
    const int t_sc0 = 8 * n + 2 * s;
    auto q3k_sc_pair = [](const uint8_t* p, int t0, float d_all, float& dw_lo, float& dw_hi) {
        const uint16_t lo_pair = smem_u16_a2(p + 96 + (t0 & 7));
        const uint16_t hi_pair = smem_u16_a2(p + 104 + (t0 & 3));
        const int sb_lo0 = lo_pair & 0xFF, sb_lo1 = lo_pair >> 8;
        const int sb_hi0 = hi_pair & 0xFF, sb_hi1 = hi_pair >> 8;
        const int lo4_0 = (t0 < 8) ? (sb_lo0 & 15) : (sb_lo0 >> 4);
        const int lo4_1 = (t0 < 8) ? (sb_lo1 & 15) : (sb_lo1 >> 4);
        const int hsh = 2 * (t0 >> 2);
        const int hi2_0 = (sb_hi0 >> hsh) & 3;
        const int hi2_1 = (sb_hi1 >> hsh) & 3;
        dw_lo = d_all * tc16_i32_to_f32((lo4_0 | (hi2_0 << 4)) - 32);
        dw_hi = d_all * tc16_i32_to_f32((lo4_1 | (hi2_1 << 4)) - 32);
    };

    for (int p = p_beg; p < p_end; ++p) {
        const int slot = (p - p_beg) & 1, next_slot = slot ^ 1;
        const int act_slot = (ACT_STAGES == 2) ? slot : 0;
        if (p + 1 < p_end) {
            load24<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            if constexpr (ACT_STAGES == 2) {
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[next_slot], u.act.dx[next_slot]);
            }
        }
        const uint32_t p_mod = 0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            constexpr int HOIST_N = (RM > 1) ? NTILES : 1;
            float dx0_h[HOIST_N], dx1_h[HOIST_N];
            if constexpr (RM > 1) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int t0 = nt * 8 + 2 * tig;
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                }
            }
            float dw0_r[RM][2], dw1_r[RM][2];
            uint8_t off0_r[RM], off1_r[RM];
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                off0_r[rm] = v0 ? static_cast<uint8_t>((row_off0[rm] + p_mod) & 15u) : 0u;
                off1_r[rm] = v1 ? static_cast<uint8_t>((row_off1[rm] + p_mod) & 15u) : 0u;
                if (v0) {
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    q3k_sc_pair(blk0, t_sc0, smem_f16_a2(blk0 + 108), dw0_r[rm][0], dw0_r[rm][1]);
                } else {
                    dw0_r[rm][0] = 0.0f; dw0_r[rm][1] = 0.0f;
                }
                if (v1) {
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    q3k_sc_pair(blk1, t_sc0, smem_f16_a2(blk1 + 108), dw1_r[rm][0], dw1_r[rm][1]);
                } else {
                    dw1_r[rm][0] = 0.0f; dw1_r[rm][1] = 0.0f;
                }
            }
#pragma unroll
            for (int h16 = 0; h16 < 2; ++h16) {
                uint32_t b0_h[HOIST_N];
                if constexpr (RM > 1) {
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        b0_h[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                    }
                }
#pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                    const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                    const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0_r[rm] + hf * CHUNK_BYTES;
                    const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1_r[rm] + hf * CHUNK_BYTES;
                    const float dw0 = dw0_r[rm][h16];
                    const float dw1 = dw1_r[rm][h16];
                    const uint32_t hmw0 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 16 * h16 + tig * 4) : smem_u32_m2(blk0 + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t qsw0 = v0 ? ((hf == 0) ? smem_u32_a4(blk0 + 32 + 32 * n + 16 * h16 + tig * 4) : smem_u32_m2(blk0 + 32 + 32 * n + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t hmw1 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 16 * h16 + tig * 4) : smem_u32_m2(blk1 + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t qsw1 = v1 ? ((hf == 0) ? smem_u32_a4(blk1 + 32 + 32 * n + 16 * h16 + tig * 4) : smem_u32_m2(blk1 + 32 + 32 * n + 16 * h16 + tig * 4)) : 0u;
                    const uint32_t a0 = ((qsw0 >> (2 * s)) & 0x03030303u) | (((~((hmw0 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                    const uint32_t a1 = ((qsw1 >> (2 * s)) & 0x03030303u) | (((~((hmw1 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        uint32_t b0_v;
                        float dx0_v, dx1_v;
                        if constexpr (RM > 1) {
                            b0_v = b0_h[nt];
                            dx0_v = dx0_h[nt]; dx1_v = dx1_h[nt];
                        } else {
                            const int tg = nt * 8 + g;
                            b0_v = *reinterpret_cast<const uint32_t*>(&u.act.xq[act_slot][tg][b_act * 32 + h16 * 16 + tig * 4]);
                            const int t0 = nt * 8 + 2 * tig;
                            const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[act_slot][b_act][t0]);
                            dx0_v = __low2float(hdx); dx1_v = __high2float(hdx);
                        }
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0_v);
                        acc[rm][nt][0] = fmaf(dw0 * dx0_v, tc16_i32_to_f32(d[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(dw0 * dx1_v, tc16_i32_to_f32(d[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(dw1 * dx0_v, tc16_i32_to_f32(d[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(dw1 * dx1_v, tc16_i32_to_f32(d[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < p_end) {
            if constexpr (ACT_STAGES == 1) {
                __syncthreads();
                stage_act_k512<BN, 0>(xq_tile, p + 1, tid, nb32, T_cur, u.act.xq[0], u.act.dx[0]);
            }
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}
