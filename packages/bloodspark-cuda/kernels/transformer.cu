#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_exact_scalar(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
}

__device__ __forceinline__ float gelu_exact_bwd_scalar(float dy, float x) {
    const float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865475244f));
    const float pdf = 0.3989422804014327f * expf(-0.5f * x * x);
    return dy * (cdf + x * pdf);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float max_nan(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : (a > b ? a : b));
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = max_nan(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ void online_softmax_update(float& m, float& l, float v) {
    if (isnan(v) || isnan(m)) {
        m = NAN;
        l = NAN;
        return;
    }
    if (v == -INFINITY) {
        return;
    }
    if (v > m) {
        l = (m == -INFINITY) ? 1.0f : (l * expf(m - v) + 1.0f);
        m = v;
    } else {
        l += expf(v - m);
    }
}

__device__ __forceinline__ void online_softmax_merge(
    float& m_a,
    float& l_a,
    float m_b,
    float l_b
) {
    if (isnan(m_a) || isnan(m_b)) {
        m_a = NAN;
        l_a = NAN;
        return;
    }
    if (l_b == 0.0f && m_b == -INFINITY) {
        return;
    }
    if (l_a == 0.0f && m_a == -INFINITY) {
        m_a = m_b;
        l_a = l_b;
        return;
    }
    if (m_b > m_a) {
        l_a = l_a * expf(m_a - m_b) + l_b;
        m_a = m_b;
    } else {
        l_a = l_a + l_b * expf(m_b - m_a);
    }
}

__device__ __forceinline__ void warp_reduce_online_softmax(float& m, float& l) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_m = __shfl_xor_sync(0xffffffffu, m, offset);
        float other_l = __shfl_xor_sync(0xffffffffu, l, offset);
        online_softmax_merge(m, l, other_m, other_l);
    }
}

// ============================================================================
// 1. Token + Optional Position Embedding
// ============================================================================

extern "C" __global__ void embedding_fwd_f32(
    const unsigned int* __restrict__ tokens,
    const float* __restrict__ wte,
    const float* __restrict__ wpe,
    float* __restrict__ out,
    unsigned int B,
    unsigned int T,
    unsigned int D,
    unsigned int V
) {
    const unsigned long long bt = (unsigned long long)blockIdx.x;
    const unsigned long long total_bt = (unsigned long long)B * (unsigned long long)T;
    if (bt >= total_bt || D == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;
    const unsigned int tok = tokens[bt];
    float* out_row = out + bt * (unsigned long long)D;

    if (tok >= V) {
        const bool aligned16 = (((uintptr_t)out_row & 15u) == 0u);
        if ((D & 3u) == 0u && aligned16) {
            const unsigned int d4 = D >> 2;
            float4* o4 = reinterpret_cast<float4*>(out_row);
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (unsigned int i = tid; i < d4; i += stride) {
                o4[i] = zero4;
            }
        } else {
            for (unsigned int d = tid; d < D; d += stride) {
                out_row[d] = 0.0f;
            }
        }
        return;
    }

    const float* wte_row = wte + (unsigned long long)tok * (unsigned long long)D;
    if (wpe != nullptr) {
        const unsigned int t = (unsigned int)(bt % (unsigned long long)T);
        const float* wpe_row = wpe + (unsigned long long)t * (unsigned long long)D;
        const bool aligned16 =
            ((((uintptr_t)wte_row | (uintptr_t)wpe_row | (uintptr_t)out_row) & 15u) == 0u);
        if ((D & 3u) == 0u && aligned16) {
            const unsigned int d4 = D >> 2;
            const float4* e4 = reinterpret_cast<const float4*>(wte_row);
            const float4* p4 = reinterpret_cast<const float4*>(wpe_row);
            float4* o4 = reinterpret_cast<float4*>(out_row);
            for (unsigned int i = tid; i < d4; i += stride) {
                float4 a = e4[i];
                float4 b = p4[i];
                o4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            }
        } else {
            for (unsigned int d = tid; d < D; d += stride) {
                out_row[d] = wte_row[d] + wpe_row[d];
            }
        }
    } else {
        const bool aligned16 = ((((uintptr_t)wte_row | (uintptr_t)out_row) & 15u) == 0u);
        if ((D & 3u) == 0u && aligned16) {
            const unsigned int d4 = D >> 2;
            const float4* e4 = reinterpret_cast<const float4*>(wte_row);
            float4* o4 = reinterpret_cast<float4*>(out_row);
            for (unsigned int i = tid; i < d4; i += stride) {
                o4[i] = e4[i];
            }
        } else {
            for (unsigned int d = tid; d < D; d += stride) {
                out_row[d] = wte_row[d];
            }
        }
    }
}

extern "C" __global__ void embedding_fwd_bf16(
    const unsigned int* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ wte,
    const __nv_bfloat16* __restrict__ wpe,
    __nv_bfloat16* __restrict__ out,
    unsigned int B,
    unsigned int T,
    unsigned int D,
    unsigned int V
) {
    const unsigned long long bt = (unsigned long long)blockIdx.x;
    const unsigned long long total_bt = (unsigned long long)B * (unsigned long long)T;
    if (bt >= total_bt || D == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;
    const unsigned int tok = tokens[bt];
    __nv_bfloat16* out_row = out + bt * (unsigned long long)D;

    if (tok >= V) {
        const bool aligned4 = (((uintptr_t)out_row & 3u) == 0u);
        if ((D & 1u) == 0u && aligned4) {
            const unsigned int d2 = D >> 1;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out_row);
            const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
            for (unsigned int i = tid; i < d2; i += stride) {
                o2[i] = zero2;
            }
        } else {
            const __nv_bfloat16 zero = __float2bfloat16(0.0f);
            for (unsigned int d = tid; d < D; d += stride) {
                out_row[d] = zero;
            }
        }
        return;
    }

    const __nv_bfloat16* wte_row = wte + (unsigned long long)tok * (unsigned long long)D;
    if (wpe != nullptr) {
        const unsigned int t = (unsigned int)(bt % (unsigned long long)T);
        const __nv_bfloat16* wpe_row = wpe + (unsigned long long)t * (unsigned long long)D;
        const bool aligned4 =
            ((((uintptr_t)wte_row | (uintptr_t)wpe_row | (uintptr_t)out_row) & 3u) == 0u);
        if ((D & 1u) == 0u && aligned4) {
            const unsigned int d2 = D >> 1;
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(wte_row);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(wpe_row);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out_row);
            for (unsigned int i = tid; i < d2; i += stride) {
                float2 a = __bfloat1622float2(e2[i]);
                float2 b = __bfloat1622float2(p2[i]);
                o2[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
            }
        } else {
            for (unsigned int d = tid; d < D; d += stride) {
                float sum = __bfloat162float(wte_row[d]) + __bfloat162float(wpe_row[d]);
                out_row[d] = __float2bfloat16(sum);
            }
        }
    } else {
        const bool aligned4 = ((((uintptr_t)wte_row | (uintptr_t)out_row) & 3u) == 0u);
        if ((D & 1u) == 0u && aligned4) {
            const unsigned int d2 = D >> 1;
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(wte_row);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out_row);
            for (unsigned int i = tid; i < d2; i += stride) {
                o2[i] = e2[i];
            }
        } else {
            for (unsigned int d = tid; d < D; d += stride) {
                out_row[d] = wte_row[d];
            }
        }
    }
}

extern "C" __global__ void embedding_bwd_f32(
    const unsigned int* __restrict__ tokens,
    const float* __restrict__ dout,
    float* __restrict__ dwte,
    float* __restrict__ dwpe,
    unsigned int B,
    unsigned int T,
    unsigned int D,
    unsigned int V
) {
    const unsigned long long bt = (unsigned long long)blockIdx.x;
    const unsigned long long total_bt = (unsigned long long)B * (unsigned long long)T;
    if (bt >= total_bt || D == 0u) {
        return;
    }

    const unsigned int tok = tokens[bt];
    if (tok >= V) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;
    const float* dout_row = dout + bt * (unsigned long long)D;
    float* dwte_row = dwte + (unsigned long long)tok * (unsigned long long)D;

    if (dwpe != nullptr) {
        const unsigned int t = (unsigned int)(bt % (unsigned long long)T);
        float* dwpe_row = dwpe + (unsigned long long)t * (unsigned long long)D;
        for (unsigned int d = tid; d < D; d += stride) {
            float g = dout_row[d];
            atomicAdd(&dwte_row[d], g);
            atomicAdd(&dwpe_row[d], g);
        }
    } else {
        for (unsigned int d = tid; d < D; d += stride) {
            atomicAdd(&dwte_row[d], dout_row[d]);
        }
    }
}

extern "C" __global__ void embedding_bwd_bf16(
    const unsigned int* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ dout,
    float* __restrict__ dwte,
    float* __restrict__ dwpe,
    unsigned int B,
    unsigned int T,
    unsigned int D,
    unsigned int V
) {
    const unsigned long long bt = (unsigned long long)blockIdx.x;
    const unsigned long long total_bt = (unsigned long long)B * (unsigned long long)T;
    if (bt >= total_bt || D == 0u) {
        return;
    }

    const unsigned int tok = tokens[bt];
    if (tok >= V) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int stride = blockDim.x;
    const __nv_bfloat16* dout_row = dout + bt * (unsigned long long)D;
    float* dwte_row = dwte + (unsigned long long)tok * (unsigned long long)D;

    if (dwpe != nullptr) {
        const unsigned int t = (unsigned int)(bt % (unsigned long long)T);
        float* dwpe_row = dwpe + (unsigned long long)t * (unsigned long long)D;
        for (unsigned int d = tid; d < D; d += stride) {
            float g = __bfloat162float(dout_row[d]);
            atomicAdd(&dwte_row[d], g);
            atomicAdd(&dwpe_row[d], g);
        }
    } else {
        for (unsigned int d = tid; d < D; d += stride) {
            atomicAdd(&dwte_row[d], __bfloat162float(dout_row[d]));
        }
    }
}

// ============================================================================
// 2. Fused Cross-Entropy Forward + Backward (zero probs buffer, in-place safe)
// ============================================================================

extern "C" __global__ void cross_entropy_fwd_bwd_f32(
    const float* logits,
    const unsigned int* __restrict__ targets,
    float* __restrict__ losses,
    float* dlogits,
    unsigned int N,
    unsigned int V,
    float inv_n
) {
    const unsigned int n = blockIdx.x;
    if (n >= N || V == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];

    const unsigned long long row_offset = (unsigned long long)n * (unsigned long long)V;
    const float* logits_row = logits + row_offset;
    float* dlogits_row = dlogits + row_offset;
    const unsigned int tgt = targets[n];

    const bool aligned16 =
        ((((uintptr_t)logits_row | (uintptr_t)dlogits_row) & 15u) == 0u);
    const bool use_vec4 = ((V & 3u) == 0u) && aligned16;

    if (tgt >= V) {
        if (tid == 0u) {
            losses[n] = 0.0f;
        }
        if (((V & 3u) == 0u) && (((uintptr_t)dlogits_row & 15u) == 0u)) {
            const unsigned int v4 = V >> 2;
            float4* d4 = reinterpret_cast<float4*>(dlogits_row);
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (unsigned int c4 = tid; c4 < v4; c4 += 256u) {
                d4[c4] = zero4;
            }
        } else {
            for (unsigned int c = tid; c < V; c += 256u) {
                dlogits_row[c] = 0.0f;
            }
        }
        return;
    }

    // Pass 1: online max + exp-sum in f32
    float m = -INFINITY;
    float l = 0.0f;
    if (use_vec4) {
        const unsigned int v4 = V >> 2;
        const float4* l4 = reinterpret_cast<const float4*>(logits_row);
        for (unsigned int c4 = tid; c4 < v4; c4 += 256u) {
            float4 v = l4[c4];
            online_softmax_update(m, l, v.x);
            online_softmax_update(m, l, v.y);
            online_softmax_update(m, l, v.z);
            online_softmax_update(m, l, v.w);
        }
    } else {
        for (unsigned int c = tid; c < V; c += 256u) {
            online_softmax_update(m, l, logits_row[c]);
        }
    }

    warp_reduce_online_softmax(m, l);
    if (lane == 0u) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    __syncthreads();

    if (warp == 0u) {
        float wm = (lane < 8u) ? smem_m[lane] : -INFINITY;
        float wl = (lane < 8u) ? smem_l[lane] : 0.0f;
        warp_reduce_online_softmax(wm, wl);
        if (lane == 0u) {
            // Read logits_row[tgt] before Pass 2 writes to dlogits_row (in-place safe).
            const float x_tgt = logits_row[tgt];
            losses[n] = (wm - x_tgt) + logf(wl);
            smem_m[0] = wm;
            smem_l[0] = 1.0f / wl;
        }
    }
    __syncthreads();

    // Pass 2: write dlogits[n, c] = (softmax(x) - one_hot(tgt)) * inv_n
    const float row_max = smem_m[0];
    const float inv_sum = smem_l[0];
    if (use_vec4) {
        const unsigned int v4 = V >> 2;
        const float4* l4 = reinterpret_cast<const float4*>(logits_row);
        float4* d4 = reinterpret_cast<float4*>(dlogits_row);
        for (unsigned int c4 = tid; c4 < v4; c4 += 256u) {
            const unsigned int base_c = c4 << 2;
            float4 v = l4[c4];
            float4 o;
            o.x = (expf(v.x - row_max) * inv_sum - (base_c == tgt ? 1.0f : 0.0f)) * inv_n;
            o.y = (expf(v.y - row_max) * inv_sum - ((base_c + 1u) == tgt ? 1.0f : 0.0f)) * inv_n;
            o.z = (expf(v.z - row_max) * inv_sum - ((base_c + 2u) == tgt ? 1.0f : 0.0f)) * inv_n;
            o.w = (expf(v.w - row_max) * inv_sum - ((base_c + 3u) == tgt ? 1.0f : 0.0f)) * inv_n;
            d4[c4] = o;
        }
    } else {
        for (unsigned int c = tid; c < V; c += 256u) {
            float p = expf(logits_row[c] - row_max) * inv_sum;
            dlogits_row[c] = (p - (c == tgt ? 1.0f : 0.0f)) * inv_n;
        }
    }
}

extern "C" __global__ void cross_entropy_fwd_bwd_bf16(
    const __nv_bfloat16* logits,
    const unsigned int* __restrict__ targets,
    float* __restrict__ losses,
    __nv_bfloat16* dlogits,
    unsigned int N,
    unsigned int V,
    float inv_n
) {
    const unsigned int n = blockIdx.x;
    if (n >= N || V == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];

    const unsigned long long row_offset = (unsigned long long)n * (unsigned long long)V;
    const __nv_bfloat16* logits_row = logits + row_offset;
    __nv_bfloat16* dlogits_row = dlogits + row_offset;
    const unsigned int tgt = targets[n];

    const bool aligned4 =
        ((((uintptr_t)logits_row | (uintptr_t)dlogits_row) & 3u) == 0u);
    const bool use_vec2 = ((V & 1u) == 0u) && aligned4;

    if (tgt >= V) {
        if (tid == 0u) {
            losses[n] = 0.0f;
        }
        if (((V & 1u) == 0u) && (((uintptr_t)dlogits_row & 3u) == 0u)) {
            const unsigned int v2 = V >> 1;
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dlogits_row);
            const __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
            for (unsigned int c2 = tid; c2 < v2; c2 += 256u) {
                d2[c2] = zero2;
            }
        } else {
            const __nv_bfloat16 zero = __float2bfloat16(0.0f);
            for (unsigned int c = tid; c < V; c += 256u) {
                dlogits_row[c] = zero;
            }
        }
        return;
    }

    // Pass 1: online max + exp-sum in f32
    float m = -INFINITY;
    float l = 0.0f;
    if (use_vec2) {
        const unsigned int v2 = V >> 1;
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(logits_row);
        for (unsigned int c2 = tid; c2 < v2; c2 += 256u) {
            float2 v = __bfloat1622float2(l2[c2]);
            online_softmax_update(m, l, v.x);
            online_softmax_update(m, l, v.y);
        }
    } else {
        for (unsigned int c = tid; c < V; c += 256u) {
            online_softmax_update(m, l, __bfloat162float(logits_row[c]));
        }
    }

    warp_reduce_online_softmax(m, l);
    if (lane == 0u) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    __syncthreads();

    if (warp == 0u) {
        float wm = (lane < 8u) ? smem_m[lane] : -INFINITY;
        float wl = (lane < 8u) ? smem_l[lane] : 0.0f;
        warp_reduce_online_softmax(wm, wl);
        if (lane == 0u) {
            // Read logits_row[tgt] before Pass 2 writes to dlogits_row (in-place safe).
            const float x_tgt = __bfloat162float(logits_row[tgt]);
            losses[n] = (wm - x_tgt) + logf(wl);
            smem_m[0] = wm;
            smem_l[0] = 1.0f / wl;
        }
    }
    __syncthreads();

    // Pass 2: write bf16 dlogits
    const float row_max = smem_m[0];
    const float inv_sum = smem_l[0];
    if (use_vec2) {
        const unsigned int v2 = V >> 1;
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(logits_row);
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dlogits_row);
        for (unsigned int c2 = tid; c2 < v2; c2 += 256u) {
            const unsigned int base_c = c2 << 1;
            float2 v = __bfloat1622float2(l2[c2]);
            float g0 = (expf(v.x - row_max) * inv_sum - (base_c == tgt ? 1.0f : 0.0f)) * inv_n;
            float g1 = (expf(v.y - row_max) * inv_sum - ((base_c + 1u) == tgt ? 1.0f : 0.0f)) * inv_n;
            d2[c2] = __floats2bfloat162_rn(g0, g1);
        }
    } else {
        for (unsigned int c = tid; c < V; c += 256u) {
            float x = __bfloat162float(logits_row[c]);
            float g = (expf(x - row_max) * inv_sum - (c == tgt ? 1.0f : 0.0f)) * inv_n;
            dlogits_row[c] = __float2bfloat16(g);
        }
    }
}

// ============================================================================
// 3. RMSNorm BF16 Forward + F32/BF16 Backward
// ============================================================================

extern "C" __global__ void rmsnorm_fwd_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    unsigned int rows,
    unsigned int cols,
    float eps
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || cols == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    __shared__ float smem[32];

    const unsigned long long row_offset = (unsigned long long)row * (unsigned long long)cols;
    const __nv_bfloat16* x_row = x + row_offset;
    __nv_bfloat16* out_row = out + row_offset;

    const bool aligned4 =
        ((((uintptr_t)x_row | (uintptr_t)w | (uintptr_t)out_row) & 3u) == 0u);
    if ((cols & 1u) == 0u && cols <= 4096u && aligned4) {
        const unsigned int cols2 = cols >> 1;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_row);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w);
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out_row);

        float2 cache[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int c2 = tid + (unsigned int)k * 256u;
            if (c2 < cols2) {
                float2 v = __bfloat1622float2(x2[c2]);
                cache[k] = v;
                sq += v.x * v.x + v.y * v.y;
            }
        }

        sq = warp_reduce_sum(sq);
        if (lane == 0u) {
            smem[warp] = sq;
        }
        __syncthreads();

        if (warp == 0u) {
            float total = (lane < 8u) ? smem[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) {
                float inv_rms = rsqrtf(total / (float)cols + eps);
                smem[0] = inv_rms;
                if (inv_rms_out != nullptr) {
                    inv_rms_out[row] = inv_rms;
                }
            }
        }
        __syncthreads();

        const float inv_rms = smem[0];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int c2 = tid + (unsigned int)k * 256u;
            if (c2 < cols2) {
                float2 v = cache[k];
                float2 ww = __bfloat1622float2(w2[c2]);
                out2[c2] = __floats2bfloat162_rn(
                    v.x * inv_rms * ww.x,
                    v.y * inv_rms * ww.y
                );
            }
        }
        return;
    }

    float sq = 0.0f;
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0u) {
        smem[warp] = sq;
    }
    __syncthreads();

    if (warp == 0u) {
        float total = (lane < 8u) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0u) {
            float inv_rms = rsqrtf(total / (float)cols + eps);
            smem[0] = inv_rms;
            if (inv_rms_out != nullptr) {
                inv_rms_out[row] = inv_rms;
            }
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        float v = __bfloat162float(x_row[c]);
        float ww = __bfloat162float(w[c]);
        out_row[c] = __float2bfloat16(v * inv_rms * ww);
    }
}

extern "C" __global__ void rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    unsigned int rows,
    unsigned int cols
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || cols == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    __shared__ float smem[32];

    const unsigned long long row_offset = (unsigned long long)row * (unsigned long long)cols;
    const float* dy_row = dy + row_offset;
    const float* x_row = x + row_offset;
    float* dx_row = dx + row_offset;
    const float r = inv_rms[row];

    const bool aligned16 =
        ((((uintptr_t)dy_row | (uintptr_t)x_row | (uintptr_t)w | (uintptr_t)dx_row) & 15u) == 0u);
    if ((cols & 3u) == 0u && cols <= 4096u && aligned16) {
        const unsigned int cols4 = cols >> 2;
        const float4* dy4 = reinterpret_cast<const float4*>(dy_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* dx4 = reinterpret_cast<float4*>(dx_row);

        float4 x_cache[4];
        float4 dyw_cache[4];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c4 = tid + (unsigned int)k * 256u;
            if (c4 < cols4) {
                float4 xv = x4[c4];
                float4 dyv = dy4[c4];
                float4 wv = w4[c4];
                float4 dyw = make_float4(
                    dyv.x * wv.x,
                    dyv.y * wv.y,
                    dyv.z * wv.z,
                    dyv.w * wv.w
                );
                x_cache[k] = xv;
                dyw_cache[k] = dyw;
                dot += dyw.x * xv.x + dyw.y * xv.y + dyw.z * xv.z + dyw.w * xv.w;
            }
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0u) {
            smem[warp] = dot;
        }
        __syncthreads();

        if (warp == 0u) {
            float total = (lane < 8u) ? smem[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) {
                smem[0] = total * (r * r) / (float)cols;
            }
        }
        __syncthreads();

        const float coeff = smem[0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c4 = tid + (unsigned int)k * 256u;
            if (c4 < cols4) {
                float4 xv = x_cache[k];
                float4 dyw = dyw_cache[k];
                float4 o;
                o.x = r * (dyw.x - xv.x * coeff);
                o.y = r * (dyw.y - xv.y * coeff);
                o.z = r * (dyw.z - xv.z * coeff);
                o.w = r * (dyw.w - xv.w * coeff);
                dx4[c4] = o;
            }
        }
        return;
    }

    float dot = 0.0f;
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        dot += dy_row[c] * w[c] * x_row[c];
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0u) {
        smem[warp] = dot;
    }
    __syncthreads();

    if (warp == 0u) {
        float total = (lane < 8u) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0u) {
            smem[0] = total * (r * r) / (float)cols;
        }
    }
    __syncthreads();

    const float coeff = smem[0];
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        dx_row[c] = r * (dy_row[c] * w[c] - x_row[c] * coeff);
    }
}

extern "C" __global__ void rmsnorm_bwd_dw_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    const unsigned int tx = threadIdx.x & 31u;
    const unsigned int ty = threadIdx.x >> 5;
    const unsigned int col = blockIdx.x * 32u + tx;
    __shared__ float smem[8][33];

    float acc = 0.0f;
    if (col < cols) {
        const unsigned long long cols_ull = (unsigned long long)cols;
        for (unsigned int r = ty; r < rows; r += 8u) {
            const unsigned long long idx = (unsigned long long)r * cols_ull + (unsigned long long)col;
            acc += dy[idx] * x[idx] * inv_rms[r];
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();

    if (ty == 0u && col < cols) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total += smem[i][tx];
        }
        if (accumulate != 0u) {
            dw[col] += total;
        } else {
            dw[col] = total;
        }
    }
}

extern "C" __global__ void rmsnorm_bwd_dx_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms,
    __nv_bfloat16* __restrict__ dx,
    unsigned int rows,
    unsigned int cols
) {
    const unsigned int row = blockIdx.x;
    if (row >= rows || cols == 0u) {
        return;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    __shared__ float smem[32];

    const unsigned long long row_offset = (unsigned long long)row * (unsigned long long)cols;
    const __nv_bfloat16* dy_row = dy + row_offset;
    const __nv_bfloat16* x_row = x + row_offset;
    __nv_bfloat16* dx_row = dx + row_offset;
    const float r = inv_rms[row];

    const bool aligned4 =
        ((((uintptr_t)dy_row | (uintptr_t)x_row | (uintptr_t)w | (uintptr_t)dx_row) & 3u) == 0u);
    if ((cols & 1u) == 0u && cols <= 4096u && aligned4) {
        const unsigned int cols2 = cols >> 1;
        const __nv_bfloat162* dy2 = reinterpret_cast<const __nv_bfloat162*>(dy_row);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_row);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w);
        __nv_bfloat162* dx2 = reinterpret_cast<__nv_bfloat162*>(dx_row);

        float2 x_cache[8];
        float2 dyw_cache[8];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int c2 = tid + (unsigned int)k * 256u;
            if (c2 < cols2) {
                float2 xv = __bfloat1622float2(x2[c2]);
                float2 dyv = __bfloat1622float2(dy2[c2]);
                float2 wv = __bfloat1622float2(w2[c2]);
                float2 dyw = make_float2(dyv.x * wv.x, dyv.y * wv.y);
                x_cache[k] = xv;
                dyw_cache[k] = dyw;
                dot += dyw.x * xv.x + dyw.y * xv.y;
            }
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0u) {
            smem[warp] = dot;
        }
        __syncthreads();

        if (warp == 0u) {
            float total = (lane < 8u) ? smem[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) {
                smem[0] = total * (r * r) / (float)cols;
            }
        }
        __syncthreads();

        const float coeff = smem[0];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned int c2 = tid + (unsigned int)k * 256u;
            if (c2 < cols2) {
                float2 xv = x_cache[k];
                float2 dyw = dyw_cache[k];
                dx2[c2] = __floats2bfloat162_rn(
                    r * (dyw.x - xv.x * coeff),
                    r * (dyw.y - xv.y * coeff)
                );
            }
        }
        return;
    }

    float dot = 0.0f;
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        float dyv = __bfloat162float(dy_row[c]);
        float wv = __bfloat162float(w[c]);
        float xv = __bfloat162float(x_row[c]);
        dot += dyv * wv * xv;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0u) {
        smem[warp] = dot;
    }
    __syncthreads();

    if (warp == 0u) {
        float total = (lane < 8u) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0u) {
            smem[0] = total * (r * r) / (float)cols;
        }
    }
    __syncthreads();

    const float coeff = smem[0];
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        float dyv = __bfloat162float(dy_row[c]);
        float wv = __bfloat162float(w[c]);
        float xv = __bfloat162float(x_row[c]);
        dx_row[c] = __float2bfloat16(r * (dyv * wv - xv * coeff));
    }
}

extern "C" __global__ void rmsnorm_bwd_dw_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    const unsigned int tx = threadIdx.x & 31u;
    const unsigned int ty = threadIdx.x >> 5;
    const unsigned int col = blockIdx.x * 32u + tx;
    __shared__ float smem[8][33];

    float acc = 0.0f;
    if (col < cols) {
        const unsigned long long cols_ull = (unsigned long long)cols;
        for (unsigned int r = ty; r < rows; r += 8u) {
            const unsigned long long idx = (unsigned long long)r * cols_ull + (unsigned long long)col;
            acc += __bfloat162float(dy[idx]) * __bfloat162float(x[idx]) * inv_rms[r];
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();

    if (ty == 0u && col < cols) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total += smem[i][tx];
        }
        if (accumulate != 0u) {
            dw[col] += total;
        } else {
            dw[col] = total;
        }
    }
}

// ============================================================================
// 4. GELU BF16 Forward + F32/BF16 Exact Backward
// ============================================================================

extern "C" __global__ void gelu_fwd_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    unsigned long long n
) {
    const unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         idx < n;
         idx += stride) {
        out[idx] = __float2bfloat16(gelu_exact_scalar(__bfloat162float(x[idx])));
    }
}

extern "C" __global__ void gelu_bwd_f32(
    const float* dy,
    const float* x,
    float* dx,
    unsigned long long n
) {
    const unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         idx < n;
         idx += stride) {
        dx[idx] = gelu_exact_bwd_scalar(dy[idx], x[idx]);
    }
}

extern "C" __global__ void gelu_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    __nv_bfloat16* dx,
    unsigned long long n
) {
    const unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         idx < n;
         idx += stride) {
        float g = gelu_exact_bwd_scalar(__bfloat162float(dy[idx]), __bfloat162float(x[idx]));
        dx[idx] = __float2bfloat16(g);
    }
}
