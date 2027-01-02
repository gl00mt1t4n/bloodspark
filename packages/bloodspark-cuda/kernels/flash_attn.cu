#include <cuda_bf16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

// Tile constants for WMMA BF16 causal FlashAttention (sm_80, <= 48 KB static smem).
#define FA_WMMA_FWD_BR 64u
#define FA_WMMA_FWD_BC 32u
#define FA_WMMA_BWD_BR 32u
#define FA_WMMA_BWD_BC 32u
#define FA_WMMA_MAX_D 128u
#define FA_WMMA_LD_D 136u       // multiple of 8 bf16 (16-byte aligned, bank-conflict padded)
#define FA_WMMA_LD_BC_F32 36u   // multiple of 4 float (16-byte aligned, bank-conflict padded)
#define FA_WMMA_LD_BC_BF16 40u  // multiple of 8 bf16 (16-byte aligned, bank-conflict padded)
#define FA_WMMA_LD_OUT 20u      // multiple of 4 float (16-byte aligned, bank-conflict padded)

// Tile constants for F32 reference causal FlashAttention (<= 48 KB static smem).
#define FA_F32_BR 32u
#define FA_F32_BC 32u
#define FA_F32_MAX_D 128u
#define FA_F32_LD_D 132u        // padded float stride to avoid shared-memory bank conflicts

__device__ __forceinline__ float fa_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float fa_max_nan(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : (a > b ? a : b));
}

__device__ __forceinline__ float fa_warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fa_max_nan(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float fa_sub4_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    return val;
}

__device__ __forceinline__ float fa_sub4_reduce_max(float val) {
    val = fa_max_nan(val, __shfl_xor_sync(0xffffffffu, val, 1));
    val = fa_max_nan(val, __shfl_xor_sync(0xffffffffu, val, 2));
    return val;
}

__device__ __forceinline__ uint32_t fa_cvta_shared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t fa_pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void fa_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void fa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void fa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void fa_cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, int src_size
) {
    const uint32_t smem_addr = fa_cvta_shared(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
        : "memory"
    );
}

__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void fa_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <unsigned int ROWS, unsigned int DH, unsigned int LD>
__device__ __forceinline__ void fa_load_tile_bf16_async(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ head_ptr,
    unsigned int row_start,
    unsigned int T,
    unsigned int tid,
    unsigned long long row_stride = DH
) {
    constexpr unsigned int D_VEC = DH >> 3; // 8 bf16 per 16-byte cp.async
    constexpr unsigned int ROWS_PER_STEP = 128u / D_VEC;
    const unsigned int r_local = tid / D_VEC;
    const unsigned int vc = tid & (D_VEC - 1u);
    #pragma unroll
    for (unsigned int r_base = 0u; r_base < ROWS; r_base += ROWS_PER_STEP) {
        const unsigned int r = r_base + r_local;
        const unsigned int row_g = row_start + r;
        const bool valid = (row_g < T);
        const void* src_ptr = valid
            ? static_cast<const void*>(head_ptr + (unsigned long long)row_g * row_stride + vc * 8u)
            : static_cast<const void*>(head_ptr);
        fa_cp_async_cg_16(&dst[r * LD + vc * 8u], src_ptr, valid ? 16 : 0);
    }
}

__device__ __forceinline__ void fa_load_tile_bf16_async_generic(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ head_ptr,
    unsigned int row_start,
    unsigned int rows,
    unsigned int T,
    unsigned int Dh,
    unsigned long long row_stride,
    unsigned int tid
) {
    const unsigned int d_vec = Dh >> 3;
    const unsigned int total_vec = rows * d_vec;
    for (unsigned int idx = tid; idx < total_vec; idx += 128u) {
        const unsigned int r = idx / d_vec;
        const unsigned int vc = idx - r * d_vec;
        const unsigned int row_g = row_start + r;
        const bool valid = (row_g < T);
        const void* src_ptr = valid
            ? static_cast<const void*>(head_ptr + (unsigned long long)row_g * row_stride + vc * 8u)
            : static_cast<const void*>(head_ptr);
        fa_cp_async_cg_16(&dst[r * FA_WMMA_LD_D + vc * 8u], src_ptr, valid ? 16 : 0);
    }
}

template <unsigned int ROWS, unsigned int DH, unsigned int LD>
__device__ __forceinline__ void fa_load_tile_bf16_vec(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ head_ptr,
    unsigned int row_start,
    unsigned int T,
    unsigned int tid,
    unsigned long long row_stride = DH
) {
    constexpr unsigned int D_VEC = DH >> 3; // 8 bf16 per uint4 (16 bytes)
    if ((((uintptr_t)head_ptr) & 15u) == 0u && (row_stride & 7u) == 0u) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        constexpr unsigned int ROWS_PER_STEP = 128u / D_VEC;
        const unsigned int r_local = tid / D_VEC;
        const unsigned int vc = tid & (D_VEC - 1u);
        #pragma unroll
        for (unsigned int r_base = 0u; r_base < ROWS; r_base += ROWS_PER_STEP) {
            const unsigned int r = r_base + r_local;
            const unsigned int row_g = row_start + r;
            uint4 v = zero4;
            if (row_g < T) {
                v = reinterpret_cast<const uint4*>(head_ptr + (unsigned long long)row_g * row_stride)[vc];
            }
            reinterpret_cast<uint4*>(&dst[r * LD + vc * 8u])[0] = v;
        }
        return;
    }

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    for (unsigned int r = tid >> 4; r < ROWS; r += 8u) {
        const unsigned int row_g = row_start + r;
        const __nv_bfloat16* src = (row_g < T) ? (head_ptr + (unsigned long long)row_g * row_stride) : nullptr;
        for (unsigned int d = tid & 15u; d < DH; d += 16u) {
            dst[r * LD + d] = (src != nullptr) ? src[d] : zero_bf16;
        }
    }
}

__device__ __forceinline__ void fa_load_tile_bf16_strided(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ head_ptr,
    unsigned int row_start,
    unsigned int rows,
    unsigned int T,
    unsigned int Dh,
    unsigned long long row_stride,
    unsigned int tid
) {
    if ((((uintptr_t)head_ptr) & 15u) == 0u && (row_stride & 7u) == 0u && (Dh & 7u) == 0u) {
        const unsigned int d_vec = Dh >> 3;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        const unsigned int total_vec = rows * d_vec;
        for (unsigned int idx = tid; idx < total_vec; idx += 128u) {
            const unsigned int r = idx / d_vec;
            const unsigned int vc = idx - r * d_vec;
            const unsigned int row_g = row_start + r;
            uint4 v = zero4;
            if (row_g < T) {
                v = reinterpret_cast<const uint4*>(head_ptr + (unsigned long long)row_g * row_stride)[vc];
            }
            reinterpret_cast<uint4*>(&dst[r * FA_WMMA_LD_D + vc * 8u])[0] = v;
        }
        return;
    }

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    for (unsigned int r = tid >> 4; r < rows; r += 8u) {
        const unsigned int row_g = row_start + r;
        const __nv_bfloat16* src = (row_g < T) ? (head_ptr + (unsigned long long)row_g * row_stride) : nullptr;
        for (unsigned int d = tid & 15u; d < Dh; d += 16u) {
            dst[r * FA_WMMA_LD_D + d] = (src != nullptr) ? src[d] : zero_bf16;
        }
    }
}

__device__ __forceinline__ void fa_load_tile_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ head_ptr,
    unsigned int row_start,
    unsigned int rows,
    unsigned int T,
    unsigned int Dh,
    unsigned int tid
) {
    fa_load_tile_bf16_strided(dst, head_ptr, row_start, rows, T, Dh, (unsigned long long)Dh, tid);
}

__device__ __forceinline__ void fa_load_tile_f32(
    float* __restrict__ dst,
    const float* __restrict__ head_ptr,
    unsigned int row_start,
    unsigned int rows,
    unsigned int T,
    unsigned int Dh,
    unsigned int tid
) {
    for (unsigned int r = tid >> 2; r < rows; r += 32u) {
        const unsigned int row_g = row_start + r;
        const float* src = (row_g < T) ? (head_ptr + (unsigned long long)row_g * Dh) : nullptr;
        for (unsigned int d = tid & 3u; d < Dh; d += 4u) {
            dst[r * FA_F32_LD_D + d] = (src != nullptr) ? src[d] : 0.0f;
        }
    }
}

// ============================================================================
// 1. WMMA BF16 Tensor-Core Causal FlashAttention (sm_80)
// ============================================================================

// Register-resident PTX m16n8k16 FlashAttention-2 forward fast path for DH in {64, 128}.
// Zero shared-memory traffic for S, P, or O accumulators; 100% in-register online softmax.
template <unsigned int DH, unsigned int BC, unsigned int LD>
__device__ __forceinline__ void fa_fwd_bf16_ptx_fixed(
    __nv_bfloat16* __restrict__ smem_bf16,
    const __nv_bfloat16* __restrict__ Q_head,
    const __nv_bfloat16* __restrict__ K_head,
    const __nv_bfloat16* __restrict__ V_head,
    __nv_bfloat16* __restrict__ O_head,
    float* __restrict__ L_head,
    unsigned int q_start,
    unsigned int T,
    float scale,
    unsigned int tid,
    unsigned long long row_stride_qkv = DH,
    unsigned long long row_stride_o = DH
) {
    constexpr unsigned int BR = FA_WMMA_FWD_BR; // 64
    constexpr unsigned int D_TILES = DH >> 4;   // 4 (Dh=64) or 8 (Dh=128)
    constexpr unsigned int N_O = DH >> 3;       // 8 (Dh=64) or 16 (Dh=128)
    constexpr unsigned int N_S = BC >> 3;       // 8 (Bc=64) or 4 (Bc=32)
    constexpr float LOG2E = 1.44269504088896340736f;
    constexpr float LN2 = 0.69314718055994530942f;

    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int group = lane >> 2;
    const unsigned int tid4 = lane & 3u;
    const unsigned int row0_g = q_start + warp * 16u + group;
    const unsigned int row1_g = row0_g + 8u;
    const float scale_log2 = scale * LOG2E;

    constexpr unsigned int STAGE_ELEMS = 9216u; // 18,432 bytes per stage
    __nv_bfloat16* stage0 = smem_bf16;
    __nv_bfloat16* stage1 = smem_bf16 + STAGE_ELEMS;

    // Stage Q into smem stage 0, load permanently into q_reg via ldmatrix.x4, then reuse smem for K/V.
    fa_load_tile_bf16_vec<BR, DH, LD>(stage0, Q_head, q_start, T, tid, row_stride_qkv);
    __syncthreads();

    uint32_t q_reg[D_TILES][4];
    const unsigned int q_ldm_r = warp * 16u + (lane & 15u);
    const unsigned int q_ldm_c = (lane >> 4) * 8u;
    #pragma unroll
    for (unsigned int dt = 0u; dt < D_TILES; ++dt) {
        const uint32_t addr = fa_cvta_shared(&stage0[q_ldm_r * LD + dt * 16u + q_ldm_c]);
        fa_ldmatrix_x4(q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3], addr);
    }
    __syncthreads();

    float o_acc[N_O][4];
    #pragma unroll
    for (unsigned int nt = 0u; nt < N_O; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const unsigned int q_end_excl = (q_start + BR < T) ? (q_start + BR) : T;
    const unsigned int num_kv_tiles = (q_end_excl + BC - 1u) / BC;
    const bool kv_aligned16 =
        ((((uintptr_t)K_head | (uintptr_t)V_head) & 15u) == 0u) && ((row_stride_qkv & 7u) == 0u);
    const unsigned int k_ldm_r_off = (lane & 7u) + ((lane >> 4) * 8u);
    const unsigned int k_ldm_c_off = ((lane >> 3) & 1u) * 8u;
    const unsigned int v_ldm_r_off = lane & 15u;
    const unsigned int v_ldm_c_off = (lane >> 4) * 8u;

    // Prologue: load tile 0 (K_0, V_0) into stage 0.
    if (kv_aligned16) {
        fa_load_tile_bf16_async<BC, DH, LD>(stage0, K_head, 0u, T, tid, row_stride_qkv);
        fa_load_tile_bf16_async<BC, DH, LD>(stage0 + BC * LD, V_head, 0u, T, tid, row_stride_qkv);
        fa_cp_async_commit();
        fa_cp_async_wait_group<0>();
    } else {
        fa_load_tile_bf16_vec<BC, DH, LD>(stage0, K_head, 0u, T, tid, row_stride_qkv);
        fa_load_tile_bf16_vec<BC, DH, LD>(stage0 + BC * LD, V_head, 0u, T, tid, row_stride_qkv);
    }
    __syncthreads();

    for (unsigned int step = 0u; step < num_kv_tiles; ++step) {
        const unsigned int kv_start = step * BC;
        __nv_bfloat16* cur_stage = ((step & 1u) == 0u) ? stage0 : stage1;
        __nv_bfloat16* nxt_stage = ((step & 1u) == 0u) ? stage1 : stage0;
        __nv_bfloat16* sK = cur_stage;
        __nv_bfloat16* sV = cur_stage + BC * LD;

        // 1. Issue async prefetch of tile (step + 1) into alternate smem stage.
        if (kv_aligned16 && (step + 1u) < num_kv_tiles) {
            const unsigned int next_kv = kv_start + BC;
            fa_load_tile_bf16_async<BC, DH, LD>(nxt_stage, K_head, next_kv, T, tid, row_stride_qkv);
            fa_load_tile_bf16_async<BC, DH, LD>(nxt_stage + BC * LD, V_head, next_kv, T, tid, row_stride_qkv);
            fa_cp_async_commit();
        }

        // 2. S = Q @ K^T directly into registers.
        float s_acc[N_S][4];
        #pragma unroll
        for (unsigned int jt = 0u; jt < N_S; ++jt) {
            s_acc[jt][0] = 0.0f;
            s_acc[jt][1] = 0.0f;
            s_acc[jt][2] = 0.0f;
            s_acc[jt][3] = 0.0f;
        }

        #pragma unroll
        for (unsigned int jp = 0u; jp < (N_S >> 1); ++jp) {
            const unsigned int jt0 = jp * 2u;
            const unsigned int jt1 = jt0 + 1u;
            const unsigned int k_r = jp * 16u + k_ldm_r_off;
            #pragma unroll
            for (unsigned int dt = 0u; dt < D_TILES; ++dt) {
                uint32_t k0_0, k1_0, k0_1, k1_1;
                const uint32_t addr = fa_cvta_shared(&sK[k_r * LD + dt * 16u + k_ldm_c_off]);
                fa_ldmatrix_x4(k0_0, k1_0, k0_1, k1_1, addr);
                fa_mma_m16n8k16_bf16(
                    s_acc[jt0][0], s_acc[jt0][1], s_acc[jt0][2], s_acc[jt0][3],
                    q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3],
                    k0_0, k1_0
                );
                fa_mma_m16n8k16_bf16(
                    s_acc[jt1][0], s_acc[jt1][1], s_acc[jt1][2], s_acc[jt1][3],
                    q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3],
                    k0_1, k1_1
                );
            }
        }

        // 3. Causal mask + online softmax in base-2 log space, 100% in registers.
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
        const bool full_causal_tile = (kv_start + BC <= q_start);

        if (full_causal_tile) {
            #pragma unroll
            for (unsigned int jt = 0u; jt < N_S; ++jt) {
                s_acc[jt][0] *= scale_log2;
                s_acc[jt][1] *= scale_log2;
                s_acc[jt][2] *= scale_log2;
                s_acc[jt][3] *= scale_log2;
                m0_blk = fa_max_nan(m0_blk, fa_max_nan(s_acc[jt][0], s_acc[jt][1]));
                m1_blk = fa_max_nan(m1_blk, fa_max_nan(s_acc[jt][2], s_acc[jt][3]));
            }
        } else {
            #pragma unroll
            for (unsigned int jt = 0u; jt < N_S; ++jt) {
                const unsigned int col_e = kv_start + jt * 8u + tid4 * 2u;
                const unsigned int col_o = col_e + 1u;
                s_acc[jt][0] = (row0_g < T && col_e < T && col_e <= row0_g) ? (s_acc[jt][0] * scale_log2) : -INFINITY;
                s_acc[jt][1] = (row0_g < T && col_o < T && col_o <= row0_g) ? (s_acc[jt][1] * scale_log2) : -INFINITY;
                s_acc[jt][2] = (row1_g < T && col_e < T && col_e <= row1_g) ? (s_acc[jt][2] * scale_log2) : -INFINITY;
                s_acc[jt][3] = (row1_g < T && col_o < T && col_o <= row1_g) ? (s_acc[jt][3] * scale_log2) : -INFINITY;
                m0_blk = fa_max_nan(m0_blk, fa_max_nan(s_acc[jt][0], s_acc[jt][1]));
                m1_blk = fa_max_nan(m1_blk, fa_max_nan(s_acc[jt][2], s_acc[jt][3]));
            }
        }

        m0_blk = fa_sub4_reduce_max(m0_blk);
        m1_blk = fa_sub4_reduce_max(m1_blk);

        const float m0_new = fa_max_nan(m0, m0_blk);
        const float m1_new = fa_max_nan(m1, m1_blk);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);

        if (kv_start > 0u) {
            #pragma unroll
            for (unsigned int nt = 0u; nt < N_O; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }

        float l0_blk = 0.0f;
        float l1_blk = 0.0f;
        if (full_causal_tile) {
            #pragma unroll
            for (unsigned int jt = 0u; jt < N_S; ++jt) {
                const float p0 = exp2f(s_acc[jt][0] - m0_new);
                const float p1 = exp2f(s_acc[jt][1] - m0_new);
                const float p2 = exp2f(s_acc[jt][2] - m1_new);
                const float p3 = exp2f(s_acc[jt][3] - m1_new);
                l0_blk += p0 + p1;
                l1_blk += p2 + p3;
                s_acc[jt][0] = p0;
                s_acc[jt][1] = p1;
                s_acc[jt][2] = p2;
                s_acc[jt][3] = p3;
            }
        } else {
            #pragma unroll
            for (unsigned int jt = 0u; jt < N_S; ++jt) {
                const float p0 = (m0_new == -INFINITY || s_acc[jt][0] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][0] - m0_new);
                const float p1 = (m0_new == -INFINITY || s_acc[jt][1] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][1] - m0_new);
                const float p2 = (m1_new == -INFINITY || s_acc[jt][2] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][2] - m1_new);
                const float p3 = (m1_new == -INFINITY || s_acc[jt][3] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][3] - m1_new);
                l0_blk += p0 + p1;
                l1_blk += p2 + p3;
                s_acc[jt][0] = p0;
                s_acc[jt][1] = p1;
                s_acc[jt][2] = p2;
                s_acc[jt][3] = p3;
            }
        }

        l0 = l0 * alpha0 + fa_sub4_reduce_sum(l0_blk);
        l1 = l1 * alpha1 + fa_sub4_reduce_sum(l1_blk);
        m0 = m0_new;
        m1 = m1_new;

        // 4. O_acc += P @ V directly from registers (pack P into bf16x2 A-operands).
        #pragma unroll
        for (unsigned int jp = 0u; jp < (N_S >> 1); ++jp) {
            const unsigned int jt0 = jp * 2u;
            const unsigned int jt1 = jt0 + 1u;
            const uint32_t p0 = fa_pack_bf16x2(s_acc[jt0][0], s_acc[jt0][1]);
            const uint32_t p1 = fa_pack_bf16x2(s_acc[jt0][2], s_acc[jt0][3]);
            const uint32_t p2 = fa_pack_bf16x2(s_acc[jt1][0], s_acc[jt1][1]);
            const uint32_t p3 = fa_pack_bf16x2(s_acc[jt1][2], s_acc[jt1][3]);
            const unsigned int v_r = jp * 16u + v_ldm_r_off;
            #pragma unroll
            for (unsigned int dt = 0u; dt < D_TILES; ++dt) {
                uint32_t v0_0, v1_0, v0_1, v1_1;
                const uint32_t addr = fa_cvta_shared(&sV[v_r * LD + dt * 16u + v_ldm_c_off]);
                fa_ldmatrix_x4_trans(v0_0, v1_0, v0_1, v1_1, addr);
                fa_mma_m16n8k16_bf16(
                    o_acc[dt * 2u][0], o_acc[dt * 2u][1], o_acc[dt * 2u][2], o_acc[dt * 2u][3],
                    p0, p1, p2, p3,
                    v0_0, v1_0
                );
                fa_mma_m16n8k16_bf16(
                    o_acc[dt * 2u + 1u][0], o_acc[dt * 2u + 1u][1], o_acc[dt * 2u + 1u][2], o_acc[dt * 2u + 1u][3],
                    p0, p1, p2, p3,
                    v0_1, v1_1
                );
            }
        }

        if ((step + 1u) < num_kv_tiles) {
            if (kv_aligned16) {
                fa_cp_async_wait_group<0>();
                __syncthreads();
            } else {
                __syncthreads();
                const unsigned int next_kv = kv_start + BC;
                fa_load_tile_bf16_vec<BC, DH, LD>(nxt_stage, K_head, next_kv, T, tid, row_stride_qkv);
                fa_load_tile_bf16_vec<BC, DH, LD>(nxt_stage + BC * LD, V_head, next_kv, T, tid, row_stride_qkv);
                __syncthreads();
            }
        }
    }

    // Normalize in registers and write O and natural-log L.
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const bool o_aligned4 = ((((uintptr_t)O_head) & 3u) == 0u) && ((row_stride_o & 1u) == 0u);

    if (o_aligned4) {
        #pragma unroll
        for (unsigned int nt = 0u; nt < N_O; ++nt) {
            const unsigned int col = nt * 8u + tid4 * 2u;
            if (row0_g < T) {
                *reinterpret_cast<__nv_bfloat162*>(&O_head[(unsigned long long)row0_g * row_stride_o + col]) =
                    __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            }
            if (row1_g < T) {
                *reinterpret_cast<__nv_bfloat162*>(&O_head[(unsigned long long)row1_g * row_stride_o + col]) =
                    __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
            }
        }
    } else {
        #pragma unroll
        for (unsigned int nt = 0u; nt < N_O; ++nt) {
            const unsigned int col = nt * 8u + tid4 * 2u;
            if (row0_g < T) {
                O_head[(unsigned long long)row0_g * row_stride_o + col] = __float2bfloat16(o_acc[nt][0] * inv_l0);
                O_head[(unsigned long long)row0_g * row_stride_o + col + 1u] = __float2bfloat16(o_acc[nt][1] * inv_l0);
            }
            if (row1_g < T) {
                O_head[(unsigned long long)row1_g * row_stride_o + col] = __float2bfloat16(o_acc[nt][2] * inv_l1);
                O_head[(unsigned long long)row1_g * row_stride_o + col + 1u] = __float2bfloat16(o_acc[nt][3] * inv_l1);
            }
        }
    }

    if (tid4 == 0u) {
        if (row0_g < T) {
            L_head[row0_g] = m0 * LN2 + logf(l0);
        }
        if (row1_g < T) {
            L_head[row1_g] = m1 * LN2 + logf(l1);
        }
    }
}

// Generic PTX m16n8k16 path for remaining Dh multiples of 16 (16, 32, 48, 80, 96, 112).
__device__ __forceinline__ void fa_fwd_bf16_ptx_generic(
    __nv_bfloat16* __restrict__ smem_bf16,
    const __nv_bfloat16* __restrict__ Q_head,
    const __nv_bfloat16* __restrict__ K_head,
    const __nv_bfloat16* __restrict__ V_head,
    __nv_bfloat16* __restrict__ O_head,
    float* __restrict__ L_head,
    unsigned int q_start,
    unsigned int T,
    unsigned int Dh,
    float scale,
    unsigned int tid,
    unsigned long long row_stride_qkv = 0ull,
    unsigned long long row_stride_o = 0ull
) {
    constexpr unsigned int BR = FA_WMMA_FWD_BR; // 64
    constexpr unsigned int BC = FA_WMMA_FWD_BC; // 32
    constexpr unsigned int LD = FA_WMMA_LD_D;   // 136
    constexpr float LOG2E = 1.44269504088896340736f;
    constexpr float LN2 = 0.69314718055994530942f;

    const unsigned long long r_qkv = (row_stride_qkv != 0ull) ? row_stride_qkv : (unsigned long long)Dh;
    const unsigned long long r_o = (row_stride_o != 0ull) ? row_stride_o : (unsigned long long)Dh;

    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int group = lane >> 2;
    const unsigned int tid4 = lane & 3u;
    const unsigned int row0_g = q_start + warp * 16u + group;
    const unsigned int row1_g = row0_g + 8u;
    const unsigned int num_d_tiles = Dh >> 4;
    const unsigned int num_o_tiles = Dh >> 3;
    const float scale_log2 = scale * LOG2E;

    constexpr unsigned int STAGE_ELEMS = 9216u; // 18,432 bytes per stage
    __nv_bfloat16* stage0 = smem_bf16;
    __nv_bfloat16* stage1 = smem_bf16 + STAGE_ELEMS;

    fa_load_tile_bf16_strided(stage0, Q_head, q_start, BR, T, Dh, r_qkv, tid);
    __syncthreads();

    uint32_t q_reg[8][4];
    const unsigned int q_ldm_r = warp * 16u + (lane & 15u);
    const unsigned int q_ldm_c = (lane >> 4) * 8u;
    #pragma unroll
    for (unsigned int dt = 0u; dt < 8u; ++dt) {
        if (dt < num_d_tiles) {
            const uint32_t addr = fa_cvta_shared(&stage0[q_ldm_r * LD + dt * 16u + q_ldm_c]);
            fa_ldmatrix_x4(q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3], addr);
        }
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (unsigned int nt = 0u; nt < 16u; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const unsigned int q_end_excl = (q_start + BR < T) ? (q_start + BR) : T;
    const unsigned int num_kv_tiles = (q_end_excl + BC - 1u) / BC;
    const bool kv_aligned16 =
        ((((uintptr_t)K_head | (uintptr_t)V_head) & 15u) == 0u) && ((r_qkv & 7u) == 0u) && ((Dh & 7u) == 0u);
    const unsigned int k_ldm_r_off = (lane & 7u) + ((lane >> 4) * 8u);
    const unsigned int k_ldm_c_off = ((lane >> 3) & 1u) * 8u;
    const unsigned int v_ldm_r_off = lane & 15u;
    const unsigned int v_ldm_c_off = (lane >> 4) * 8u;

    if (kv_aligned16) {
        fa_load_tile_bf16_async_generic(stage0, K_head, 0u, BC, T, Dh, r_qkv, tid);
        fa_load_tile_bf16_async_generic(stage0 + BC * LD, V_head, 0u, BC, T, Dh, r_qkv, tid);
        fa_cp_async_commit();
        fa_cp_async_wait_group<0>();
    } else {
        fa_load_tile_bf16_strided(stage0, K_head, 0u, BC, T, Dh, r_qkv, tid);
        fa_load_tile_bf16_strided(stage0 + BC * LD, V_head, 0u, BC, T, Dh, r_qkv, tid);
    }
    __syncthreads();

    for (unsigned int step = 0u; step < num_kv_tiles; ++step) {
        const unsigned int kv_start = step * BC;
        __nv_bfloat16* cur_stage = ((step & 1u) == 0u) ? stage0 : stage1;
        __nv_bfloat16* nxt_stage = ((step & 1u) == 0u) ? stage1 : stage0;
        __nv_bfloat16* sK = cur_stage;
        __nv_bfloat16* sV = cur_stage + BC * LD;

        if (kv_aligned16 && (step + 1u) < num_kv_tiles) {
            const unsigned int next_kv = kv_start + BC;
            fa_load_tile_bf16_async_generic(nxt_stage, K_head, next_kv, BC, T, Dh, r_qkv, tid);
            fa_load_tile_bf16_async_generic(nxt_stage + BC * LD, V_head, next_kv, BC, T, Dh, r_qkv, tid);
            fa_cp_async_commit();
        }

        float s_acc[4][4];
        #pragma unroll
        for (unsigned int jt = 0u; jt < 4u; ++jt) {
            s_acc[jt][0] = 0.0f;
            s_acc[jt][1] = 0.0f;
            s_acc[jt][2] = 0.0f;
            s_acc[jt][3] = 0.0f;
        }

        #pragma unroll
        for (unsigned int jp = 0u; jp < 2u; ++jp) {
            const unsigned int jt0 = jp * 2u;
            const unsigned int jt1 = jt0 + 1u;
            const unsigned int k_r = jp * 16u + k_ldm_r_off;
            #pragma unroll
            for (unsigned int dt = 0u; dt < 8u; ++dt) {
                if (dt < num_d_tiles) {
                    uint32_t k0_0, k1_0, k0_1, k1_1;
                    const uint32_t addr = fa_cvta_shared(&sK[k_r * LD + dt * 16u + k_ldm_c_off]);
                    fa_ldmatrix_x4(k0_0, k1_0, k0_1, k1_1, addr);
                    fa_mma_m16n8k16_bf16(
                        s_acc[jt0][0], s_acc[jt0][1], s_acc[jt0][2], s_acc[jt0][3],
                        q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3],
                        k0_0, k1_0
                    );
                    fa_mma_m16n8k16_bf16(
                        s_acc[jt1][0], s_acc[jt1][1], s_acc[jt1][2], s_acc[jt1][3],
                        q_reg[dt][0], q_reg[dt][1], q_reg[dt][2], q_reg[dt][3],
                        k0_1, k1_1
                    );
                }
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
        #pragma unroll
        for (unsigned int jt = 0u; jt < 4u; ++jt) {
            const unsigned int col_e = kv_start + jt * 8u + tid4 * 2u;
            const unsigned int col_o = col_e + 1u;
            s_acc[jt][0] = (row0_g < T && col_e < T && col_e <= row0_g) ? (s_acc[jt][0] * scale_log2) : -INFINITY;
            s_acc[jt][1] = (row0_g < T && col_o < T && col_o <= row0_g) ? (s_acc[jt][1] * scale_log2) : -INFINITY;
            s_acc[jt][2] = (row1_g < T && col_e < T && col_e <= row1_g) ? (s_acc[jt][2] * scale_log2) : -INFINITY;
            s_acc[jt][3] = (row1_g < T && col_o < T && col_o <= row1_g) ? (s_acc[jt][3] * scale_log2) : -INFINITY;
            m0_blk = fa_max_nan(m0_blk, fa_max_nan(s_acc[jt][0], s_acc[jt][1]));
            m1_blk = fa_max_nan(m1_blk, fa_max_nan(s_acc[jt][2], s_acc[jt][3]));
        }

        m0_blk = fa_sub4_reduce_max(m0_blk);
        m1_blk = fa_sub4_reduce_max(m1_blk);

        const float m0_new = fa_max_nan(m0, m0_blk);
        const float m1_new = fa_max_nan(m1, m1_blk);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);

        if (kv_start > 0u) {
            #pragma unroll
            for (unsigned int nt = 0u; nt < 16u; ++nt) {
                if (nt < num_o_tiles) {
                    o_acc[nt][0] *= alpha0;
                    o_acc[nt][1] *= alpha0;
                    o_acc[nt][2] *= alpha1;
                    o_acc[nt][3] *= alpha1;
                }
            }
        }

        float l0_blk = 0.0f;
        float l1_blk = 0.0f;
        #pragma unroll
        for (unsigned int jt = 0u; jt < 4u; ++jt) {
            const float p0 = (m0_new == -INFINITY || s_acc[jt][0] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][0] - m0_new);
            const float p1 = (m0_new == -INFINITY || s_acc[jt][1] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][1] - m0_new);
            const float p2 = (m1_new == -INFINITY || s_acc[jt][2] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][2] - m1_new);
            const float p3 = (m1_new == -INFINITY || s_acc[jt][3] == -INFINITY) ? 0.0f : exp2f(s_acc[jt][3] - m1_new);
            l0_blk += p0 + p1;
            l1_blk += p2 + p3;
            s_acc[jt][0] = p0;
            s_acc[jt][1] = p1;
            s_acc[jt][2] = p2;
            s_acc[jt][3] = p3;
        }

        l0 = l0 * alpha0 + fa_sub4_reduce_sum(l0_blk);
        l1 = l1 * alpha1 + fa_sub4_reduce_sum(l1_blk);
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (unsigned int jp = 0u; jp < 2u; ++jp) {
            const unsigned int jt0 = jp * 2u;
            const unsigned int jt1 = jt0 + 1u;
            const uint32_t p0 = fa_pack_bf16x2(s_acc[jt0][0], s_acc[jt0][1]);
            const uint32_t p1 = fa_pack_bf16x2(s_acc[jt0][2], s_acc[jt0][3]);
            const uint32_t p2 = fa_pack_bf16x2(s_acc[jt1][0], s_acc[jt1][1]);
            const uint32_t p3 = fa_pack_bf16x2(s_acc[jt1][2], s_acc[jt1][3]);
            const unsigned int v_r = jp * 16u + v_ldm_r_off;
            #pragma unroll
            for (unsigned int dt = 0u; dt < 8u; ++dt) {
                if (dt < num_d_tiles) {
                    uint32_t v0_0, v1_0, v0_1, v1_1;
                    const uint32_t addr = fa_cvta_shared(&sV[v_r * LD + dt * 16u + v_ldm_c_off]);
                    fa_ldmatrix_x4_trans(v0_0, v1_0, v0_1, v1_1, addr);
                    fa_mma_m16n8k16_bf16(
                        o_acc[dt * 2u][0], o_acc[dt * 2u][1], o_acc[dt * 2u][2], o_acc[dt * 2u][3],
                        p0, p1, p2, p3,
                        v0_0, v1_0
                    );
                    fa_mma_m16n8k16_bf16(
                        o_acc[dt * 2u + 1u][0], o_acc[dt * 2u + 1u][1], o_acc[dt * 2u + 1u][2], o_acc[dt * 2u + 1u][3],
                        p0, p1, p2, p3,
                        v0_1, v1_1
                    );
                }
            }
        }

        if ((step + 1u) < num_kv_tiles) {
            if (kv_aligned16) {
                fa_cp_async_wait_group<0>();
                __syncthreads();
            } else {
                __syncthreads();
                const unsigned int next_kv = kv_start + BC;
                fa_load_tile_bf16_strided(nxt_stage, K_head, next_kv, BC, T, Dh, r_qkv, tid);
                fa_load_tile_bf16_strided(nxt_stage + BC * LD, V_head, next_kv, BC, T, Dh, r_qkv, tid);
                __syncthreads();
            }
        }
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 16u; ++nt) {
        if (nt < num_o_tiles) {
            const unsigned int col = nt * 8u + tid4 * 2u;
            if (row0_g < T) {
                O_head[(unsigned long long)row0_g * r_o + col] = __float2bfloat16(o_acc[nt][0] * inv_l0);
                O_head[(unsigned long long)row0_g * r_o + col + 1u] = __float2bfloat16(o_acc[nt][1] * inv_l0);
            }
            if (row1_g < T) {
                O_head[(unsigned long long)row1_g * r_o + col] = __float2bfloat16(o_acc[nt][2] * inv_l1);
                O_head[(unsigned long long)row1_g * r_o + col + 1u] = __float2bfloat16(o_acc[nt][3] * inv_l1);
            }
        }
    }

    if (tid4 == 0u) {
        if (row0_g < T) {
            L_head[row0_g] = m0 * LN2 + logf(l0);
        }
        if (row1_g < T) {
            L_head[row1_g] = m1 * LN2 + logf(l1);
        }
    }
}

// Grid: ((T + 63) / 64, BH, 1), Block: (128, 1, 1)
// Static smem: 36,864 bytes (36.0 KB <= 49,152; 2-stage cp.async double buffer)
extern "C" __global__ void flash_attn_fwd_bf16_wmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ L,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int q_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (BH == 0u || T == 0u || Dh == 0u || Dh > FA_WMMA_MAX_D || (Dh & 15u) != 0u) {
        return;
    }
    const unsigned int q_start = q_block * FA_WMMA_FWD_BR;
    if (bh >= BH || q_start >= T) {
        return;
    }

    const unsigned long long head_stride = (unsigned long long)T * Dh;
    const __nv_bfloat16* Q_head = Q + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* K_head = K + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* V_head = V + (unsigned long long)bh * head_stride;
    __nv_bfloat16* O_head = O + (unsigned long long)bh * head_stride;
    float* L_head = L + (unsigned long long)bh * T;

    // 36,864 bytes static smem: 2 stages x 18,432 B for cp.async double-buffering.
    // Stage holds sK[64*72]+sV[64*72] (18,432 B) for Dh=64, or sK[32*136]+sV[32*136] (17,408 B) for Dh=128/generic.
    alignas(16) __shared__ uint16_t smem_raw[18432];
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    if (Dh == 64u) {
        fa_fwd_bf16_ptx_fixed<64u, 64u, 72u>(
            smem_bf16, Q_head, K_head, V_head, O_head, L_head, q_start, T, scale, threadIdx.x
        );
    } else if (Dh == 128u) {
        fa_fwd_bf16_ptx_fixed<128u, 32u, 136u>(
            smem_bf16, Q_head, K_head, V_head, O_head, L_head, q_start, T, scale, threadIdx.x
        );
    } else {
        fa_fwd_bf16_ptx_generic(
            smem_bf16, Q_head, K_head, V_head, O_head, L_head, q_start, T, Dh, scale, threadIdx.x
        );
    }
}

// Grid: ((T + 7) / 8, BH, 1), Block: (256, 1, 1)
// Static smem: 0 bytes
extern "C" __global__ void flash_attn_bwd_prep_bf16(
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ dO,
    float* __restrict__ D_out,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * 8u + warp;
    const unsigned int bh = blockIdx.y;
    if (bh >= BH || row >= T) {
        return;
    }

    const unsigned long long offset = ((unsigned long long)bh * T + row) * Dh;
    const __nv_bfloat16* O_row = O + offset;
    const __nv_bfloat16* dO_row = dO + offset;

    float acc = 0.0f;
    for (unsigned int d = lane; d < Dh; d += 32u) {
        acc += __bfloat162float(dO_row[d]) * __bfloat162float(O_row[d]);
    }
    acc = fa_warp_reduce_sum(acc);
    if (lane == 0u) {
        D_out[(unsigned long long)bh * T + row] = acc;
    }
}

// Grid: ((T + 31) / 32, BH, 1), Block: (128, 1, 1)
// Static smem: 44,288 bytes (<= 49,152)
extern "C" __global__ void flash_attn_bwd_dkv_bf16_wmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int kv_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (BH == 0u || T == 0u || Dh == 0u || Dh > FA_WMMA_MAX_D || (Dh & 15u) != 0u) {
        return;
    }
    const unsigned int kv_start = kv_block * FA_WMMA_BWD_BC;
    if (bh >= BH || kv_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_d_tiles = Dh >> 4;
    const unsigned int j_tile = warp & 1u;
    const unsigned int d_half = warp >> 1;

    const unsigned long long head_stride = (unsigned long long)T * Dh;
    const __nv_bfloat16* Q_head = Q + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* K_head = K + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* V_head = V + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* dO_head = dO + (unsigned long long)bh * head_stride;
    const float* L_head = L + (unsigned long long)bh * T;
    const float* D_head = D_buf + (unsigned long long)bh * T;
    __nv_bfloat16* dK_head = dK + (unsigned long long)bh * head_stride;
    __nv_bfloat16* dV_head = dV + (unsigned long long)bh * head_stride;

    alignas(16) __shared__ __nv_bfloat16 sK[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sV[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sQ[FA_WMMA_BWD_BR * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sdO[FA_WMMA_BWD_BR * FA_WMMA_LD_D];      // 8,704 B
    union alignas(16) SMatDkv {
        struct {
            float sS[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                         // 4,608 B
            float sdP[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                        // 4,608 B
        } f32_buf;
        struct {
            uint16_t sP_raw[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_BF16];                 // 2,560 B
            uint16_t sdS_raw[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_BF16];                // 2,560 B
        } bf16_buf;
        float sOut[4u * 16u * FA_WMMA_LD_OUT];                                    // 5,120 B
    };
    __shared__ SMatDkv sMat;                                                      // 9,216 B
    __nv_bfloat16* sP_ptr = reinterpret_cast<__nv_bfloat16*>(sMat.bf16_buf.sP_raw);
    __nv_bfloat16* sdS_ptr = reinterpret_cast<__nv_bfloat16*>(sMat.bf16_buf.sdS_raw);
    __shared__ float sL[FA_WMMA_BWD_BR];                                          //   128 B
    __shared__ float sD[FA_WMMA_BWD_BR];                                          //   128 B

    fa_load_tile_bf16(sK, K_head, kv_start, FA_WMMA_BWD_BC, T, Dh, tid);
    fa_load_tile_bf16(sV, V_head, kv_start, FA_WMMA_BWD_BC, T, Dh, tid);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dv_acc[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dk_acc[4];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        if (d_half + 2u * k < num_d_tiles) {
            wmma::fill_fragment(dv_acc[k], 0.0f);
            wmma::fill_fragment(dk_acc[k], 0.0f);
        }
    }
    __syncthreads();

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    const unsigned int si = warp >> 1;
    const unsigned int sj = warp & 1u;

    for (unsigned int q_start = kv_start; q_start < T; q_start += FA_WMMA_BWD_BR) {
        fa_load_tile_bf16(sQ, Q_head, q_start, FA_WMMA_BWD_BR, T, Dh, tid);
        fa_load_tile_bf16(sdO, dO_head, q_start, FA_WMMA_BWD_BR, T, Dh, tid);
        if (tid < FA_WMMA_BWD_BR) {
            const unsigned int row_g = q_start + tid;
            sL[tid] = (row_g < T) ? L_head[row_g] : 0.0f;
            sD[tid] = (row_g < T) ? D_head[row_g] : 0.0f;
        }
        __syncthreads();

        // 1. Recompute S = Q @ K^T and dP = dO @ V^T (each warp owns one 16x16 tile).
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        wmma::fill_fragment(dp_acc, 0.0f);
        for (unsigned int dt = 0u; dt < num_d_tiles; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag, do_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag, v_frag;

            wmma::load_matrix_sync(q_frag, &sQ[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(k_frag, &sK[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(s_acc, q_frag, k_frag, s_acc);

            wmma::load_matrix_sync(do_frag, &sdO[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(v_frag, &sV[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(dp_acc, do_frag, v_frag, dp_acc);
        }
        wmma::store_matrix_sync(
            &sMat.f32_buf.sS[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            s_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        wmma::store_matrix_sync(
            &sMat.f32_buf.sdP[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            dp_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        __syncthreads();

        // 2. Compute P and unscaled dS = P * (dP - D) in registers, then stage into sMat.bf16_buf.
        __nv_bfloat16 p_reg[8];
        __nv_bfloat16 ds_reg[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            const unsigned int i_g = q_start + r;
            const unsigned int j_g = kv_start + c;
            if (i_g < T && j_g < T && j_g <= i_g) {
                const float s_val = sMat.f32_buf.sS[r * FA_WMMA_LD_BC_F32 + c] * scale;
                const float dp_val = sMat.f32_buf.sdP[r * FA_WMMA_LD_BC_F32 + c];
                const float p = exp2f((s_val - sL[r]) * 1.44269504088896340736f);
                const float ds = p * (dp_val - sD[r]);
                p_reg[k] = __float2bfloat16(p);
                ds_reg[k] = __float2bfloat16(ds);
            } else {
                p_reg[k] = zero_bf16;
                ds_reg[k] = zero_bf16;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            sP_ptr[r * FA_WMMA_LD_BC_BF16 + c] = p_reg[k];
            sdS_ptr[r * FA_WMMA_LD_BC_BF16 + c] = ds_reg[k];
        }
        __syncthreads();

        // 3. Accumulate dV += P^T @ dO and dK += dS^T @ Q.
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> pt_frag, dst_frag;
            wmma::load_matrix_sync(
                pt_frag,
                &sP_ptr[(it * 16u) * FA_WMMA_LD_BC_BF16 + j_tile * 16u],
                FA_WMMA_LD_BC_BF16
            );
            wmma::load_matrix_sync(
                dst_frag,
                &sdS_ptr[(it * 16u) * FA_WMMA_LD_BC_BF16 + j_tile * 16u],
                FA_WMMA_LD_BC_BF16
            );
            #pragma unroll
            for (unsigned int k = 0u; k < 4u; ++k) {
                const unsigned int dt = d_half + 2u * k;
                if (dt < num_d_tiles) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> do_frag, q_frag;
                    wmma::load_matrix_sync(do_frag, &sdO[(it * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
                    wmma::mma_sync(dv_acc[k], pt_frag, do_frag, dv_acc[k]);

                    wmma::load_matrix_sync(q_frag, &sQ[(it * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
                    wmma::mma_sync(dk_acc[k], dst_frag, q_frag, dk_acc[k]);
                }
            }
        }
        __syncthreads();
    }

    // Write dV and scaled dK once with zero atomics.
    float* s_out = &sMat.sOut[warp * 16u * FA_WMMA_LD_OUT];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        const unsigned int dt = d_half + 2u * k;
        if (dt < num_d_tiles) {
            wmma::store_matrix_sync(s_out, dv_acc[k], FA_WMMA_LD_OUT, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (unsigned int idx = lane; idx < 256u; idx += 32u) {
                const unsigned int r = idx >> 4;
                const unsigned int c = idx & 15u;
                const unsigned int row_g = kv_start + j_tile * 16u + r;
                const unsigned int col_g = dt * 16u + c;
                if (row_g < T && col_g < Dh) {
                    dV_head[(unsigned long long)row_g * Dh + col_g] =
                        __float2bfloat16(s_out[r * FA_WMMA_LD_OUT + c]);
                }
            }
            __syncwarp();

            wmma::store_matrix_sync(s_out, dk_acc[k], FA_WMMA_LD_OUT, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (unsigned int idx = lane; idx < 256u; idx += 32u) {
                const unsigned int r = idx >> 4;
                const unsigned int c = idx & 15u;
                const unsigned int row_g = kv_start + j_tile * 16u + r;
                const unsigned int col_g = dt * 16u + c;
                if (row_g < T && col_g < Dh) {
                    dK_head[(unsigned long long)row_g * Dh + col_g] =
                        __float2bfloat16(s_out[r * FA_WMMA_LD_OUT + c] * scale);
                }
            }
            __syncwarp();
        }
    }
}

// Grid: ((T + 31) / 32, BH, 1), Block: (128, 1, 1)
// Static smem: 44,288 bytes (<= 49,152)
extern "C" __global__ void flash_attn_bwd_dq_bf16_wmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    __nv_bfloat16* __restrict__ dQ,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int q_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (BH == 0u || T == 0u || Dh == 0u || Dh > FA_WMMA_MAX_D || (Dh & 15u) != 0u) {
        return;
    }
    const unsigned int q_start = q_block * FA_WMMA_BWD_BR;
    if (bh >= BH || q_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_d_tiles = Dh >> 4;
    const unsigned int i_tile = warp & 1u;
    const unsigned int d_half = warp >> 1;

    const unsigned long long head_stride = (unsigned long long)T * Dh;
    const __nv_bfloat16* Q_head = Q + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* K_head = K + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* V_head = V + (unsigned long long)bh * head_stride;
    const __nv_bfloat16* dO_head = dO + (unsigned long long)bh * head_stride;
    const float* L_head = L + (unsigned long long)bh * T;
    const float* D_head = D_buf + (unsigned long long)bh * T;
    __nv_bfloat16* dQ_head = dQ + (unsigned long long)bh * head_stride;

    alignas(16) __shared__ __nv_bfloat16 sQ[FA_WMMA_BWD_BR * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sdO[FA_WMMA_BWD_BR * FA_WMMA_LD_D];      // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sK[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sV[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    union alignas(16) SMatDq {
        struct {
            float sS[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                         // 4,608 B
            float sdP[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                        // 4,608 B
        } f32_buf;
        uint16_t sdS_raw[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_BF16];                    // 2,560 B
        float sOut[4u * 16u * FA_WMMA_LD_OUT];                                    // 5,120 B
    };
    __shared__ SMatDq sMat;                                                       // 9,216 B
    __nv_bfloat16* sdS_ptr = reinterpret_cast<__nv_bfloat16*>(sMat.sdS_raw);
    __shared__ float sL[FA_WMMA_BWD_BR];                                          //   128 B
    __shared__ float sD[FA_WMMA_BWD_BR];                                          //   128 B

    fa_load_tile_bf16(sQ, Q_head, q_start, FA_WMMA_BWD_BR, T, Dh, tid);
    fa_load_tile_bf16(sdO, dO_head, q_start, FA_WMMA_BWD_BR, T, Dh, tid);
    if (tid < FA_WMMA_BWD_BR) {
        const unsigned int row_g = q_start + tid;
        sL[tid] = (row_g < T) ? L_head[row_g] : 0.0f;
        sD[tid] = (row_g < T) ? D_head[row_g] : 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dq_acc[4];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        if (d_half + 2u * k < num_d_tiles) {
            wmma::fill_fragment(dq_acc[k], 0.0f);
        }
    }
    __syncthreads();

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    const unsigned int si = warp >> 1;
    const unsigned int sj = warp & 1u;
    const unsigned int q_end_excl = (q_start + FA_WMMA_BWD_BR < T) ? (q_start + FA_WMMA_BWD_BR) : T;

    for (unsigned int kv_start = 0u; kv_start < q_end_excl; kv_start += FA_WMMA_BWD_BC) {
        fa_load_tile_bf16(sK, K_head, kv_start, FA_WMMA_BWD_BC, T, Dh, tid);
        fa_load_tile_bf16(sV, V_head, kv_start, FA_WMMA_BWD_BC, T, Dh, tid);
        __syncthreads();

        // 1. Recompute S = Q @ K^T and dP = dO @ V^T.
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        wmma::fill_fragment(dp_acc, 0.0f);
        for (unsigned int dt = 0u; dt < num_d_tiles; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag, do_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag, v_frag;

            wmma::load_matrix_sync(q_frag, &sQ[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(k_frag, &sK[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(s_acc, q_frag, k_frag, s_acc);

            wmma::load_matrix_sync(do_frag, &sdO[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(v_frag, &sV[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(dp_acc, do_frag, v_frag, dp_acc);
        }
        wmma::store_matrix_sync(
            &sMat.f32_buf.sS[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            s_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        wmma::store_matrix_sync(
            &sMat.f32_buf.sdP[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            dp_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        __syncthreads();

        // 2. Compute unscaled dS = P * (dP - D) in registers, then stage into sMat.sdS.
        __nv_bfloat16 ds_reg[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            const unsigned int i_g = q_start + r;
            const unsigned int j_g = kv_start + c;
            if (i_g < T && j_g < T && j_g <= i_g) {
                const float s_val = sMat.f32_buf.sS[r * FA_WMMA_LD_BC_F32 + c] * scale;
                const float dp_val = sMat.f32_buf.sdP[r * FA_WMMA_LD_BC_F32 + c];
                const float p = exp2f((s_val - sL[r]) * 1.44269504088896340736f);
                const float ds = p * (dp_val - sD[r]);
                ds_reg[k] = __float2bfloat16(ds);
            } else {
                ds_reg[k] = zero_bf16;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            sdS_ptr[r * FA_WMMA_LD_BC_BF16 + c] = ds_reg[k];
        }
        __syncthreads();

        // 3. Accumulate dQ += dS @ K.
        #pragma unroll
        for (unsigned int jt = 0u; jt < 2u; ++jt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> ds_frag;
            wmma::load_matrix_sync(
                ds_frag,
                &sdS_ptr[(i_tile * 16u) * FA_WMMA_LD_BC_BF16 + jt * 16u],
                FA_WMMA_LD_BC_BF16
            );
            #pragma unroll
            for (unsigned int k = 0u; k < 4u; ++k) {
                const unsigned int dt = d_half + 2u * k;
                if (dt < num_d_tiles) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> k_frag;
                    wmma::load_matrix_sync(k_frag, &sK[(jt * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
                    wmma::mma_sync(dq_acc[k], ds_frag, k_frag, dq_acc[k]);
                }
            }
        }
        __syncthreads();
    }

    // Write scaled dQ once with zero atomics.
    float* s_out = &sMat.sOut[warp * 16u * FA_WMMA_LD_OUT];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        const unsigned int dt = d_half + 2u * k;
        if (dt < num_d_tiles) {
            wmma::store_matrix_sync(s_out, dq_acc[k], FA_WMMA_LD_OUT, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (unsigned int idx = lane; idx < 256u; idx += 32u) {
                const unsigned int r = idx >> 4;
                const unsigned int c = idx & 15u;
                const unsigned int row_g = q_start + i_tile * 16u + r;
                const unsigned int col_g = dt * 16u + c;
                if (row_g < T && col_g < Dh) {
                    dQ_head[(unsigned long long)row_g * Dh + col_g] =
                        __float2bfloat16(s_out[r * FA_WMMA_LD_OUT + c] * scale);
                }
            }
            __syncwarp();
        }
    }
}

// ============================================================================
// 2. F32 Reference Causal FlashAttention (any Dh <= 128, any T)
// ============================================================================

// Grid: ((T + 31) / 32, BH, 1), Block: (128, 1, 1)
// Static smem: 33,792 bytes (<= 49,152)
extern "C" __global__ void flash_attn_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int q_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (BH == 0u || T == 0u || Dh == 0u || Dh > FA_F32_MAX_D) {
        return;
    }
    const unsigned int q_start = q_block * FA_F32_BR;
    if (bh >= BH || q_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int r = tid >> 2;      // 0..31 (query row in block)
    const unsigned int sub = tid & 3u;    // 0..3  (4 threads per query row)
    const unsigned int i_g = q_start + r;
    const unsigned int d_iters = (Dh + 3u) >> 2;

    const unsigned long long head_stride = (unsigned long long)T * Dh;
    const float* Q_head = Q + (unsigned long long)bh * head_stride;
    const float* K_head = K + (unsigned long long)bh * head_stride;
    const float* V_head = V + (unsigned long long)bh * head_stride;
    float* O_head = O + (unsigned long long)bh * head_stride;
    float* L_head = L + (unsigned long long)bh * T;

    float q_reg[32];
    float o_reg[32];
    for (unsigned int k = 0u; k < d_iters; ++k) {
        const unsigned int d = sub + k * 4u;
        q_reg[k] = (i_g < T && d < Dh) ? Q_head[(unsigned long long)i_g * Dh + d] : 0.0f;
        o_reg[k] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    __shared__ float sK[FA_F32_BC * FA_F32_LD_D]; // 16,896 B
    __shared__ float sV[FA_F32_BC * FA_F32_LD_D]; // 16,896 B

    const unsigned int q_end_excl = (q_start + FA_F32_BR < T) ? (q_start + FA_F32_BR) : T;

    for (unsigned int kv_start = 0u; kv_start < q_end_excl; kv_start += FA_F32_BC) {
        fa_load_tile_f32(sK, K_head, kv_start, FA_F32_BC, T, Dh, tid);
        fa_load_tile_f32(sV, V_head, kv_start, FA_F32_BC, T, Dh, tid);
        __syncthreads();

        float scores[FA_F32_BC];
        float m_block = -INFINITY;

        #pragma unroll
        for (unsigned int j = 0u; j < FA_F32_BC; ++j) {
            float dot = 0.0f;
            for (unsigned int k = 0u; k < d_iters; ++k) {
                const unsigned int d = sub + k * 4u;
                if (d < Dh) {
                    dot += q_reg[k] * sK[j * FA_F32_LD_D + d];
                }
            }
            dot = fa_sub4_reduce_sum(dot);
            const unsigned int j_g = kv_start + j;
            const float s_val = (i_g < T && j_g < T && j_g <= i_g) ? (dot * scale) : -INFINITY;
            scores[j] = s_val;
            m_block = fa_max_nan(m_block, s_val);
        }

        const float m_new = fa_max_nan(m_i, m_block);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        for (unsigned int k = 0u; k < d_iters; ++k) {
            o_reg[k] *= alpha;
        }

        float l_block = 0.0f;
        #pragma unroll
        for (unsigned int j = 0u; j < FA_F32_BC; ++j) {
            const float s_val = scores[j];
            const float p = (m_new == -INFINITY || s_val == -INFINITY) ? 0.0f : expf(s_val - m_new);
            l_block += p;
            if (p != 0.0f) {
                for (unsigned int k = 0u; k < d_iters; ++k) {
                    const unsigned int d = sub + k * 4u;
                    if (d < Dh) {
                        o_reg[k] += p * sV[j * FA_F32_LD_D + d];
                    }
                }
            }
        }

        l_i = l_i * alpha + l_block;
        m_i = m_new;
        __syncthreads();
    }

    if (i_g < T) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (unsigned int k = 0u; k < d_iters; ++k) {
            const unsigned int d = sub + k * 4u;
            if (d < Dh) {
                O_head[(unsigned long long)i_g * Dh + d] = o_reg[k] * inv_l;
            }
        }
        if (sub == 0u) {
            L_head[i_g] = m_i + logf(l_i);
        }
    }
}

// Grid: ((T + 7) / 8, BH, 1), Block: (256, 1, 1)
// Static smem: 0 bytes
extern "C" __global__ void flash_attn_bwd_prep_f32(
    const float* __restrict__ O,
    const float* __restrict__ dO,
    float* __restrict__ D_out,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * 8u + warp;
    const unsigned int bh = blockIdx.y;
    if (bh >= BH || row >= T) {
        return;
    }

    const unsigned long long offset = ((unsigned long long)bh * T + row) * Dh;
    const float* O_row = O + offset;
    const float* dO_row = dO + offset;

    float acc = 0.0f;
    for (unsigned int d = lane; d < Dh; d += 32u) {
        acc += dO_row[d] * O_row[d];
    }
    acc = fa_warp_reduce_sum(acc);
    if (lane == 0u) {
        D_out[(unsigned long long)bh * T + row] = acc;
    }
}

// Grid: ((T + 31) / 32, BH, 1), Block: (128, 1, 1)
// Static smem: 34,048 bytes (<= 49,152)
extern "C" __global__ void flash_attn_bwd_dkv_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    float* __restrict__ dK,
    float* __restrict__ dV,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int kv_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (BH == 0u || T == 0u || Dh == 0u || Dh > FA_F32_MAX_D) {
        return;
    }
    const unsigned int kv_start = kv_block * FA_F32_BC;
    if (bh >= BH || kv_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int j_local = tid >> 2; // 0..31 (K/V row in block)
    const unsigned int sub = tid & 3u;     // 0..3  (4 threads per K/V row)
    const unsigned int j_g = kv_start + j_local;
    const unsigned int d_iters = (Dh + 3u) >> 2;

    const unsigned long long head_stride = (unsigned long long)T * Dh;
    const float* Q_head = Q + (unsigned long long)bh * head_stride;
    const float* K_head = K + (unsigned long long)bh * head_stride;
    const float* V_head = V + (unsigned long long)bh * head_stride;
    const float* dO_head = dO + (unsigned long long)bh * head_stride;
    const float* L_head = L + (unsigned long long)bh * T;
    const float* D_head = D_buf + (unsigned long long)bh * T;
    float* dK_head = dK + (unsigned long long)bh * head_stride;
    float* dV_head = dV + (unsigned long long)bh * head_stride;

    float k_reg[32];
    float v_reg[32];
    float dk_reg[32];
    float dv_reg[32];
    for (unsigned int k = 0u; k < d_iters; ++k) {
        const unsigned int d = sub + k * 4u;
        k_reg[k] = (j_g < T && d < Dh) ? K_head[(unsigned long long)j_g * Dh + d] : 0.0f;
        v_reg[k] = (j_g < T && d < Dh) ? V_head[(unsigned long long)j_g * Dh + d] : 0.0f;
        dk_reg[k] = 0.0f;
        dv_reg[k] = 0.0f;
    }

    __shared__ float sQ[FA_F32_BR * FA_F32_LD_D];  // 16,896 B
    __shared__ float sdO[FA_F32_BR * FA_F32_LD_D]; // 16,896 B
    __shared__ float sL[FA_F32_BR];                //    128 B
    __shared__ float sD[FA_F32_BR];                //    128 B

    for (unsigned int q_start = kv_start; q_start < T; q_start += FA_F32_BR) {
        fa_load_tile_f32(sQ, Q_head, q_start, FA_F32_BR, T, Dh, tid);
        fa_load_tile_f32(sdO, dO_head, q_start, FA_F32_BR, T, Dh, tid);
        if (tid < FA_F32_BR) {
            const unsigned int row_g = q_start + tid;
            sL[tid] = (row_g < T) ? L_head[row_g] : 0.0f;
            sD[tid] = (row_g < T) ? D_head[row_g] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int i = 0u; i < FA_F32_BR; ++i) {
            float s_dot = 0.0f;
            float dp_dot = 0.0f;
            for (unsigned int k = 0u; k < d_iters; ++k) {
                const unsigned int d = sub + k * 4u;
                if (d < Dh) {
                    s_dot += sQ[i * FA_F32_LD_D + d] * k_reg[k];
                    dp_dot += sdO[i * FA_F32_LD_D + d] * v_reg[k];
                }
            }
            s_dot = fa_sub4_reduce_sum(s_dot);
            dp_dot = fa_sub4_reduce_sum(dp_dot);

            const unsigned int i_g = q_start + i;
            if (i_g < T && j_g < T && j_g <= i_g) {
                const float p = expf(s_dot * scale - sL[i]);
                const float ds = p * (dp_dot - sD[i]) * scale;
                for (unsigned int k = 0u; k < d_iters; ++k) {
                    const unsigned int d = sub + k * 4u;
                    if (d < Dh) {
                        dv_reg[k] += p * sdO[i * FA_F32_LD_D + d];
                        dk_reg[k] += ds * sQ[i * FA_F32_LD_D + d];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j_g < T) {
        for (unsigned int k = 0u; k < d_iters; ++k) {
            const unsigned int d = sub + k * 4u;
            if (d < Dh) {
                dK_head[(unsigned long long)j_g * Dh + d] = dk_reg[k];
                dV_head[(unsigned long long)j_g * Dh + d] = dv_reg[k];
            }
        }
    }
}

// Grid: ((T + 31) / 32, BH, 1), Block: (128, 1, 1)
// Static smem: 33,792 bytes (<= 49,152)
extern "C" __global__ void flash_attn_bwd_dq_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    float* __restrict__ dQ,
    unsigned int BH,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int q_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (BH == 0u || T == 0u || Dh == 0u || Dh > FA_F32_MAX_D) {
        return;
    }
    const unsigned int q_start = q_block * FA_F32_BR;
    if (bh >= BH || q_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int i_local = tid >> 2; // 0..31 (query row in block)
    const unsigned int sub = tid & 3u;     // 0..3  (4 threads per query row)
    const unsigned int i_g = q_start + i_local;
    const unsigned int d_iters = (Dh + 3u) >> 2;

    const unsigned long long head_stride = (unsigned long long)T * Dh;
    const float* Q_head = Q + (unsigned long long)bh * head_stride;
    const float* K_head = K + (unsigned long long)bh * head_stride;
    const float* V_head = V + (unsigned long long)bh * head_stride;
    const float* dO_head = dO + (unsigned long long)bh * head_stride;
    const float* L_head = L + (unsigned long long)bh * T;
    const float* D_head = D_buf + (unsigned long long)bh * T;
    float* dQ_head = dQ + (unsigned long long)bh * head_stride;

    float q_reg[32];
    float do_reg[32];
    float dq_reg[32];
    for (unsigned int k = 0u; k < d_iters; ++k) {
        const unsigned int d = sub + k * 4u;
        q_reg[k] = (i_g < T && d < Dh) ? Q_head[(unsigned long long)i_g * Dh + d] : 0.0f;
        do_reg[k] = (i_g < T && d < Dh) ? dO_head[(unsigned long long)i_g * Dh + d] : 0.0f;
        dq_reg[k] = 0.0f;
    }
    const float l_i = (i_g < T) ? L_head[i_g] : 0.0f;
    const float d_i = (i_g < T) ? D_head[i_g] : 0.0f;

    __shared__ float sK[FA_F32_BC * FA_F32_LD_D]; // 16,896 B
    __shared__ float sV[FA_F32_BC * FA_F32_LD_D]; // 16,896 B

    const unsigned int q_end_excl = (q_start + FA_F32_BR < T) ? (q_start + FA_F32_BR) : T;

    for (unsigned int kv_start = 0u; kv_start < q_end_excl; kv_start += FA_F32_BC) {
        fa_load_tile_f32(sK, K_head, kv_start, FA_F32_BC, T, Dh, tid);
        fa_load_tile_f32(sV, V_head, kv_start, FA_F32_BC, T, Dh, tid);
        __syncthreads();

        #pragma unroll
        for (unsigned int j = 0u; j < FA_F32_BC; ++j) {
            float s_dot = 0.0f;
            float dp_dot = 0.0f;
            for (unsigned int k = 0u; k < d_iters; ++k) {
                const unsigned int d = sub + k * 4u;
                if (d < Dh) {
                    s_dot += q_reg[k] * sK[j * FA_F32_LD_D + d];
                    dp_dot += do_reg[k] * sV[j * FA_F32_LD_D + d];
                }
            }
            s_dot = fa_sub4_reduce_sum(s_dot);
            dp_dot = fa_sub4_reduce_sum(dp_dot);

            const unsigned int j_g = kv_start + j;
            if (i_g < T && j_g < T && j_g <= i_g) {
                const float p = expf(s_dot * scale - l_i);
                const float ds = p * (dp_dot - d_i) * scale;
                for (unsigned int k = 0u; k < d_iters; ++k) {
                    const unsigned int d = sub + k * 4u;
                    if (d < Dh) {
                        dq_reg[k] += ds * sK[j * FA_F32_LD_D + d];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (i_g < T) {
        for (unsigned int k = 0u; k < d_iters; ++k) {
            const unsigned int d = sub + k * 4u;
            if (d < Dh) {
                dQ_head[(unsigned long long)i_g * Dh + d] = dq_reg[k];
            }
        }
    }
}

// ============================================================================
// 3. Fused Strided-Layout BF16 Causal FlashAttention (QKV=[B,T,3,H,Dh], O=[B,T,H,Dh])
// ============================================================================

// Grid: ((T + 63) / 64, B * H, 1), Block: (128, 1, 1)
// Static smem: 36,864 bytes (36.0 KB <= 49,152; 2-stage cp.async double buffer)
extern "C" __global__ void flash_attn_fwd_bf16_wmma_qkv(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ o_pack,
    float* __restrict__ l_out,
    unsigned int B,
    unsigned int H,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int q_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (B == 0u || H == 0u || T == 0u || Dh == 0u || Dh > FA_WMMA_MAX_D || (Dh & 15u) != 0u) {
        return;
    }
    const unsigned int q_start = q_block * FA_WMMA_FWD_BR;
    if ((unsigned long long)bh >= (unsigned long long)B * H || q_start >= T) {
        return;
    }

    const unsigned int b = bh / H;
    const unsigned int h = bh % H;
    const unsigned long long D = (unsigned long long)H * Dh;
    const unsigned long long stride_qkv = 3ull * D;
    const unsigned long long stride_o = D;

    const __nv_bfloat16* qkv_base =
        qkv + (unsigned long long)b * T * stride_qkv + (unsigned long long)h * Dh;
    const __nv_bfloat16* Q_head = qkv_base;
    const __nv_bfloat16* K_head = qkv_base + D;
    const __nv_bfloat16* V_head = qkv_base + 2ull * D;
    __nv_bfloat16* O_head =
        o_pack + (unsigned long long)b * T * stride_o + (unsigned long long)h * Dh;
    float* L_head = l_out + (unsigned long long)bh * T;

    // 36,864 bytes static smem: 2 stages x 18,432 B for cp.async double-buffering.
    alignas(16) __shared__ uint16_t smem_raw[18432];
    __nv_bfloat16* smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    if (Dh == 64u) {
        fa_fwd_bf16_ptx_fixed<64u, 64u, 72u>(
            smem_bf16, Q_head, K_head, V_head, O_head, L_head,
            q_start, T, scale, threadIdx.x, stride_qkv, stride_o
        );
    } else if (Dh == 128u) {
        fa_fwd_bf16_ptx_fixed<128u, 32u, 136u>(
            smem_bf16, Q_head, K_head, V_head, O_head, L_head,
            q_start, T, scale, threadIdx.x, stride_qkv, stride_o
        );
    } else {
        fa_fwd_bf16_ptx_generic(
            smem_bf16, Q_head, K_head, V_head, O_head, L_head,
            q_start, T, Dh, scale, threadIdx.x, stride_qkv, stride_o
        );
    }
}

// Grid: ((T + 7) / 8, B * H, 1), Block: (256, 1, 1)  [also supports Grid: (T, B * H, 1), Block: (32, 1, 1)]
// Static smem: 0 bytes
extern "C" __global__ void flash_attn_bwd_prep_bf16_packed(
    const __nv_bfloat16* __restrict__ o_pack,
    const __nv_bfloat16* __restrict__ do_pack,
    float* __restrict__ d_out,
    unsigned int B,
    unsigned int H,
    unsigned int T,
    unsigned int Dh
) {
    if (B == 0u || H == 0u || T == 0u || Dh == 0u) {
        return;
    }
    const unsigned int warps_per_block = blockDim.x >> 5;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int row = blockIdx.x * warps_per_block + warp;
    const unsigned int bh = blockIdx.y;
    if ((unsigned long long)bh >= (unsigned long long)B * H || row >= T) {
        return;
    }

    const unsigned int b = bh / H;
    const unsigned int h = bh % H;
    const unsigned long long D = (unsigned long long)H * Dh;
    const unsigned long long offset =
        ((unsigned long long)b * T + row) * D + (unsigned long long)h * Dh;
    const __nv_bfloat16* O_row = o_pack + offset;
    const __nv_bfloat16* dO_row = do_pack + offset;

    float acc = 0.0f;
    for (unsigned int d = lane; d < Dh; d += 32u) {
        acc += __bfloat162float(dO_row[d]) * __bfloat162float(O_row[d]);
    }
    acc = fa_warp_reduce_sum(acc);
    if (lane == 0u) {
        d_out[(unsigned long long)bh * T + row] = acc;
    }
}

// Grid: ((T + 31) / 32, B * H, 1), Block: (128, 1, 1)
// Static smem: 44,288 bytes (<= 49,152)
extern "C" __global__ void flash_attn_bwd_dkv_bf16_wmma_qkv(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ do_pack,
    const float* __restrict__ l_in,
    const float* __restrict__ d_in,
    __nv_bfloat16* __restrict__ dqkv,
    unsigned int B,
    unsigned int H,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int kv_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (B == 0u || H == 0u || T == 0u || Dh == 0u || Dh > FA_WMMA_MAX_D || (Dh & 15u) != 0u) {
        return;
    }
    const unsigned int kv_start = kv_block * FA_WMMA_BWD_BC;
    if ((unsigned long long)bh >= (unsigned long long)B * H || kv_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_d_tiles = Dh >> 4;
    const unsigned int j_tile = warp & 1u;
    const unsigned int d_half = warp >> 1;

    const unsigned int b = bh / H;
    const unsigned int h = bh % H;
    const unsigned long long D = (unsigned long long)H * Dh;
    const unsigned long long stride_qkv = 3ull * D;
    const unsigned long long stride_o = D;

    const __nv_bfloat16* qkv_base =
        qkv + (unsigned long long)b * T * stride_qkv + (unsigned long long)h * Dh;
    const __nv_bfloat16* Q_head = qkv_base;
    const __nv_bfloat16* K_head = qkv_base + D;
    const __nv_bfloat16* V_head = qkv_base + 2ull * D;
    const __nv_bfloat16* dO_head =
        do_pack + (unsigned long long)b * T * stride_o + (unsigned long long)h * Dh;
    const float* L_head = l_in + (unsigned long long)bh * T;
    const float* D_head = d_in + (unsigned long long)bh * T;
    __nv_bfloat16* dqkv_base =
        dqkv + (unsigned long long)b * T * stride_qkv + (unsigned long long)h * Dh;
    __nv_bfloat16* dK_head = dqkv_base + D;
    __nv_bfloat16* dV_head = dqkv_base + 2ull * D;

    alignas(16) __shared__ __nv_bfloat16 sK[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sV[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sQ[FA_WMMA_BWD_BR * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sdO[FA_WMMA_BWD_BR * FA_WMMA_LD_D];      // 8,704 B
    union alignas(16) SMatDkvQkv {
        struct {
            float sS[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                         // 4,608 B
            float sdP[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                        // 4,608 B
        } f32_buf;
        struct {
            uint16_t sP_raw[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_BF16];                 // 2,560 B
            uint16_t sdS_raw[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_BF16];                // 2,560 B
        } bf16_buf;
        float sOut[4u * 16u * FA_WMMA_LD_OUT];                                    // 5,120 B
    };
    __shared__ SMatDkvQkv sMat;                                                   // 9,216 B
    __nv_bfloat16* sP_ptr = reinterpret_cast<__nv_bfloat16*>(sMat.bf16_buf.sP_raw);
    __nv_bfloat16* sdS_ptr = reinterpret_cast<__nv_bfloat16*>(sMat.bf16_buf.sdS_raw);
    __shared__ float sL[FA_WMMA_BWD_BR];                                          //   128 B
    __shared__ float sD[FA_WMMA_BWD_BR];                                          //   128 B

    fa_load_tile_bf16_strided(sK, K_head, kv_start, FA_WMMA_BWD_BC, T, Dh, stride_qkv, tid);
    fa_load_tile_bf16_strided(sV, V_head, kv_start, FA_WMMA_BWD_BC, T, Dh, stride_qkv, tid);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dv_acc[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dk_acc[4];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        if (d_half + 2u * k < num_d_tiles) {
            wmma::fill_fragment(dv_acc[k], 0.0f);
            wmma::fill_fragment(dk_acc[k], 0.0f);
        }
    }
    __syncthreads();

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    const unsigned int si = warp >> 1;
    const unsigned int sj = warp & 1u;

    for (unsigned int q_start = kv_start; q_start < T; q_start += FA_WMMA_BWD_BR) {
        fa_load_tile_bf16_strided(sQ, Q_head, q_start, FA_WMMA_BWD_BR, T, Dh, stride_qkv, tid);
        fa_load_tile_bf16_strided(sdO, dO_head, q_start, FA_WMMA_BWD_BR, T, Dh, stride_o, tid);
        if (tid < FA_WMMA_BWD_BR) {
            const unsigned int row_g = q_start + tid;
            sL[tid] = (row_g < T) ? L_head[row_g] : 0.0f;
            sD[tid] = (row_g < T) ? D_head[row_g] : 0.0f;
        }
        __syncthreads();

        // 1. Recompute S = Q @ K^T and dP = dO @ V^T (each warp owns one 16x16 tile).
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        wmma::fill_fragment(dp_acc, 0.0f);
        for (unsigned int dt = 0u; dt < num_d_tiles; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag, do_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag, v_frag;

            wmma::load_matrix_sync(q_frag, &sQ[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(k_frag, &sK[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(s_acc, q_frag, k_frag, s_acc);

            wmma::load_matrix_sync(do_frag, &sdO[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(v_frag, &sV[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(dp_acc, do_frag, v_frag, dp_acc);
        }
        wmma::store_matrix_sync(
            &sMat.f32_buf.sS[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            s_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        wmma::store_matrix_sync(
            &sMat.f32_buf.sdP[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            dp_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        __syncthreads();

        // 2. Compute P and unscaled dS = P * (dP - D) in registers, then stage into sMat.bf16_buf.
        __nv_bfloat16 p_reg[8];
        __nv_bfloat16 ds_reg[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            const unsigned int i_g = q_start + r;
            const unsigned int j_g = kv_start + c;
            if (i_g < T && j_g < T && j_g <= i_g) {
                const float s_val = sMat.f32_buf.sS[r * FA_WMMA_LD_BC_F32 + c] * scale;
                const float dp_val = sMat.f32_buf.sdP[r * FA_WMMA_LD_BC_F32 + c];
                const float p = exp2f((s_val - sL[r]) * 1.44269504088896340736f);
                const float ds = p * (dp_val - sD[r]);
                p_reg[k] = __float2bfloat16(p);
                ds_reg[k] = __float2bfloat16(ds);
            } else {
                p_reg[k] = zero_bf16;
                ds_reg[k] = zero_bf16;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            sP_ptr[r * FA_WMMA_LD_BC_BF16 + c] = p_reg[k];
            sdS_ptr[r * FA_WMMA_LD_BC_BF16 + c] = ds_reg[k];
        }
        __syncthreads();

        // 3. Accumulate dV += P^T @ dO and dK += dS^T @ Q.
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> pt_frag, dst_frag;
            wmma::load_matrix_sync(
                pt_frag,
                &sP_ptr[(it * 16u) * FA_WMMA_LD_BC_BF16 + j_tile * 16u],
                FA_WMMA_LD_BC_BF16
            );
            wmma::load_matrix_sync(
                dst_frag,
                &sdS_ptr[(it * 16u) * FA_WMMA_LD_BC_BF16 + j_tile * 16u],
                FA_WMMA_LD_BC_BF16
            );
            #pragma unroll
            for (unsigned int k = 0u; k < 4u; ++k) {
                const unsigned int dt = d_half + 2u * k;
                if (dt < num_d_tiles) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> do_frag, q_frag;
                    wmma::load_matrix_sync(do_frag, &sdO[(it * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
                    wmma::mma_sync(dv_acc[k], pt_frag, do_frag, dv_acc[k]);

                    wmma::load_matrix_sync(q_frag, &sQ[(it * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
                    wmma::mma_sync(dk_acc[k], dst_frag, q_frag, dk_acc[k]);
                }
            }
        }
        __syncthreads();
    }

    // Write dV and scaled dK once with zero atomics.
    float* s_out = &sMat.sOut[warp * 16u * FA_WMMA_LD_OUT];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        const unsigned int dt = d_half + 2u * k;
        if (dt < num_d_tiles) {
            wmma::store_matrix_sync(s_out, dv_acc[k], FA_WMMA_LD_OUT, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (unsigned int idx = lane; idx < 256u; idx += 32u) {
                const unsigned int r = idx >> 4;
                const unsigned int c = idx & 15u;
                const unsigned int row_g = kv_start + j_tile * 16u + r;
                const unsigned int col_g = dt * 16u + c;
                if (row_g < T && col_g < Dh) {
                    dV_head[(unsigned long long)row_g * stride_qkv + col_g] =
                        __float2bfloat16(s_out[r * FA_WMMA_LD_OUT + c]);
                }
            }
            __syncwarp();

            wmma::store_matrix_sync(s_out, dk_acc[k], FA_WMMA_LD_OUT, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (unsigned int idx = lane; idx < 256u; idx += 32u) {
                const unsigned int r = idx >> 4;
                const unsigned int c = idx & 15u;
                const unsigned int row_g = kv_start + j_tile * 16u + r;
                const unsigned int col_g = dt * 16u + c;
                if (row_g < T && col_g < Dh) {
                    dK_head[(unsigned long long)row_g * stride_qkv + col_g] =
                        __float2bfloat16(s_out[r * FA_WMMA_LD_OUT + c] * scale);
                }
            }
            __syncwarp();
        }
    }
}

// Grid: ((T + 31) / 32, B * H, 1), Block: (128, 1, 1)
// Static smem: 44,288 bytes (<= 49,152)
extern "C" __global__ void flash_attn_bwd_dq_bf16_wmma_qkv(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ do_pack,
    const float* __restrict__ l_in,
    const float* __restrict__ d_in,
    __nv_bfloat16* __restrict__ dqkv,
    unsigned int B,
    unsigned int H,
    unsigned int T,
    unsigned int Dh,
    float scale
) {
    const unsigned int q_block = blockIdx.x;
    const unsigned int bh = blockIdx.y;
    if (B == 0u || H == 0u || T == 0u || Dh == 0u || Dh > FA_WMMA_MAX_D || (Dh & 15u) != 0u) {
        return;
    }
    const unsigned int q_start = q_block * FA_WMMA_BWD_BR;
    if ((unsigned long long)bh >= (unsigned long long)B * H || q_start >= T) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int num_d_tiles = Dh >> 4;
    const unsigned int i_tile = warp & 1u;
    const unsigned int d_half = warp >> 1;

    const unsigned int b = bh / H;
    const unsigned int h = bh % H;
    const unsigned long long D = (unsigned long long)H * Dh;
    const unsigned long long stride_qkv = 3ull * D;
    const unsigned long long stride_o = D;

    const __nv_bfloat16* qkv_base =
        qkv + (unsigned long long)b * T * stride_qkv + (unsigned long long)h * Dh;
    const __nv_bfloat16* Q_head = qkv_base;
    const __nv_bfloat16* K_head = qkv_base + D;
    const __nv_bfloat16* V_head = qkv_base + 2ull * D;
    const __nv_bfloat16* dO_head =
        do_pack + (unsigned long long)b * T * stride_o + (unsigned long long)h * Dh;
    const float* L_head = l_in + (unsigned long long)bh * T;
    const float* D_head = d_in + (unsigned long long)bh * T;
    __nv_bfloat16* dQ_head =
        dqkv + (unsigned long long)b * T * stride_qkv + (unsigned long long)h * Dh;

    alignas(16) __shared__ __nv_bfloat16 sQ[FA_WMMA_BWD_BR * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sdO[FA_WMMA_BWD_BR * FA_WMMA_LD_D];      // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sK[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    alignas(16) __shared__ __nv_bfloat16 sV[FA_WMMA_BWD_BC * FA_WMMA_LD_D];       // 8,704 B
    union alignas(16) SMatDqQkv {
        struct {
            float sS[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                         // 4,608 B
            float sdP[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_F32];                        // 4,608 B
        } f32_buf;
        uint16_t sdS_raw[FA_WMMA_BWD_BR * FA_WMMA_LD_BC_BF16];                    // 2,560 B
        float sOut[4u * 16u * FA_WMMA_LD_OUT];                                    // 5,120 B
    };
    __shared__ SMatDqQkv sMat;                                                    // 9,216 B
    __nv_bfloat16* sdS_ptr = reinterpret_cast<__nv_bfloat16*>(sMat.sdS_raw);
    __shared__ float sL[FA_WMMA_BWD_BR];                                          //   128 B
    __shared__ float sD[FA_WMMA_BWD_BR];                                          //   128 B

    fa_load_tile_bf16_strided(sQ, Q_head, q_start, FA_WMMA_BWD_BR, T, Dh, stride_qkv, tid);
    fa_load_tile_bf16_strided(sdO, dO_head, q_start, FA_WMMA_BWD_BR, T, Dh, stride_o, tid);
    if (tid < FA_WMMA_BWD_BR) {
        const unsigned int row_g = q_start + tid;
        sL[tid] = (row_g < T) ? L_head[row_g] : 0.0f;
        sD[tid] = (row_g < T) ? D_head[row_g] : 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dq_acc[4];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        if (d_half + 2u * k < num_d_tiles) {
            wmma::fill_fragment(dq_acc[k], 0.0f);
        }
    }
    __syncthreads();

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    const unsigned int si = warp >> 1;
    const unsigned int sj = warp & 1u;
    const unsigned int q_end_excl = (q_start + FA_WMMA_BWD_BR < T) ? (q_start + FA_WMMA_BWD_BR) : T;

    for (unsigned int kv_start = 0u; kv_start < q_end_excl; kv_start += FA_WMMA_BWD_BC) {
        fa_load_tile_bf16_strided(sK, K_head, kv_start, FA_WMMA_BWD_BC, T, Dh, stride_qkv, tid);
        fa_load_tile_bf16_strided(sV, V_head, kv_start, FA_WMMA_BWD_BC, T, Dh, stride_qkv, tid);
        __syncthreads();

        // 1. Recompute S = Q @ K^T and dP = dO @ V^T.
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        wmma::fill_fragment(dp_acc, 0.0f);
        for (unsigned int dt = 0u; dt < num_d_tiles; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag, do_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag, v_frag;

            wmma::load_matrix_sync(q_frag, &sQ[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(k_frag, &sK[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(s_acc, q_frag, k_frag, s_acc);

            wmma::load_matrix_sync(do_frag, &sdO[(si * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::load_matrix_sync(v_frag, &sV[(sj * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
            wmma::mma_sync(dp_acc, do_frag, v_frag, dp_acc);
        }
        wmma::store_matrix_sync(
            &sMat.f32_buf.sS[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            s_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        wmma::store_matrix_sync(
            &sMat.f32_buf.sdP[(si * 16u) * FA_WMMA_LD_BC_F32 + sj * 16u],
            dp_acc,
            FA_WMMA_LD_BC_F32,
            wmma::mem_row_major
        );
        __syncthreads();

        // 2. Compute unscaled dS = P * (dP - D) in registers, then stage into sMat.sdS.
        __nv_bfloat16 ds_reg[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            const unsigned int i_g = q_start + r;
            const unsigned int j_g = kv_start + c;
            if (i_g < T && j_g < T && j_g <= i_g) {
                const float s_val = sMat.f32_buf.sS[r * FA_WMMA_LD_BC_F32 + c] * scale;
                const float dp_val = sMat.f32_buf.sdP[r * FA_WMMA_LD_BC_F32 + c];
                const float p = exp2f((s_val - sL[r]) * 1.44269504088896340736f);
                const float ds = p * (dp_val - sD[r]);
                ds_reg[k] = __float2bfloat16(ds);
            } else {
                ds_reg[k] = zero_bf16;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const unsigned int idx = tid + k * 128u;
            const unsigned int r = idx >> 5;
            const unsigned int c = idx & 31u;
            sdS_ptr[r * FA_WMMA_LD_BC_BF16 + c] = ds_reg[k];
        }
        __syncthreads();

        // 3. Accumulate dQ += dS @ K.
        #pragma unroll
        for (unsigned int jt = 0u; jt < 2u; ++jt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> ds_frag;
            wmma::load_matrix_sync(
                ds_frag,
                &sdS_ptr[(i_tile * 16u) * FA_WMMA_LD_BC_BF16 + jt * 16u],
                FA_WMMA_LD_BC_BF16
            );
            #pragma unroll
            for (unsigned int k = 0u; k < 4u; ++k) {
                const unsigned int dt = d_half + 2u * k;
                if (dt < num_d_tiles) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> k_frag;
                    wmma::load_matrix_sync(k_frag, &sK[(jt * 16u) * FA_WMMA_LD_D + dt * 16u], FA_WMMA_LD_D);
                    wmma::mma_sync(dq_acc[k], ds_frag, k_frag, dq_acc[k]);
                }
            }
        }
        __syncthreads();
    }

    // Write scaled dQ once with zero atomics.
    float* s_out = &sMat.sOut[warp * 16u * FA_WMMA_LD_OUT];
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        const unsigned int dt = d_half + 2u * k;
        if (dt < num_d_tiles) {
            wmma::store_matrix_sync(s_out, dq_acc[k], FA_WMMA_LD_OUT, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (unsigned int idx = lane; idx < 256u; idx += 32u) {
                const unsigned int r = idx >> 4;
                const unsigned int c = idx & 15u;
                const unsigned int row_g = q_start + i_tile * 16u + r;
                const unsigned int col_g = dt * 16u + c;
                if (row_g < T && col_g < Dh) {
                    dQ_head[(unsigned long long)row_g * stride_qkv + col_g] =
                        __float2bfloat16(s_out[r * FA_WMMA_LD_OUT + c] * scale);
                }
            }
            __syncwarp();
        }
    }
}
