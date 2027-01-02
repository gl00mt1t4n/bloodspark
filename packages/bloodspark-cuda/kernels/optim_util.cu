#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename VecT>
__device__ __forceinline__ void qkv_unpack_vec(
    const VecT* __restrict__ qkv,
    VecT* __restrict__ q,
    VecT* __restrict__ k,
    VecT* __restrict__ v,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh_vec
) {
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    const unsigned long long hd_vec = (unsigned long long)H * (unsigned long long)Dh_vec;
    const unsigned long long total = (unsigned long long)B * (unsigned long long)T * hd_vec;

    for (unsigned long long idx = tid; idx < total; idx += stride) {
        const unsigned long long dv = idx % (unsigned long long)Dh_vec;
        unsigned long long rem = idx / (unsigned long long)Dh_vec;
        const unsigned long long t = rem % (unsigned long long)T;
        rem /= (unsigned long long)T;
        const unsigned long long h = rem % (unsigned long long)H;
        const unsigned long long b = rem / (unsigned long long)H;

        const unsigned long long qkv_base =
            (b * (unsigned long long)T + t) * (3ull * hd_vec) +
            h * (unsigned long long)Dh_vec + dv;

        q[idx] = qkv[qkv_base];
        k[idx] = qkv[qkv_base + hd_vec];
        v[idx] = qkv[qkv_base + 2ull * hd_vec];
    }
}

template <typename VecT>
__device__ __forceinline__ void qkv_pack_vec(
    const VecT* __restrict__ dq,
    const VecT* __restrict__ dk,
    const VecT* __restrict__ dv,
    VecT* __restrict__ dqkv,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh_vec
) {
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    const unsigned long long hd_vec = (unsigned long long)H * (unsigned long long)Dh_vec;
    const unsigned long long total = (unsigned long long)B * (unsigned long long)T * hd_vec;

    for (unsigned long long idx = tid; idx < total; idx += stride) {
        const unsigned long long d = idx % (unsigned long long)Dh_vec;
        unsigned long long rem = idx / (unsigned long long)Dh_vec;
        const unsigned long long t = rem % (unsigned long long)T;
        rem /= (unsigned long long)T;
        const unsigned long long h = rem % (unsigned long long)H;
        const unsigned long long b = rem / (unsigned long long)H;

        const unsigned long long qkv_base =
            (b * (unsigned long long)T + t) * (3ull * hd_vec) +
            h * (unsigned long long)Dh_vec + d;

        dqkv[qkv_base] = dq[idx];
        dqkv[qkv_base + hd_vec] = dk[idx];
        dqkv[qkv_base + 2ull * hd_vec] = dv[idx];
    }
}

template <typename VecT>
__device__ __forceinline__ void attn_pack_vec(
    const VecT* __restrict__ attn_out,
    VecT* __restrict__ out,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh_vec
) {
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    const unsigned long long hd_vec = (unsigned long long)H * (unsigned long long)Dh_vec;
    const unsigned long long total = (unsigned long long)B * (unsigned long long)T * hd_vec;

    for (unsigned long long idx = tid; idx < total; idx += stride) {
        const unsigned long long dv = idx % (unsigned long long)Dh_vec;
        unsigned long long rem = idx / (unsigned long long)Dh_vec;
        const unsigned long long t = rem % (unsigned long long)T;
        rem /= (unsigned long long)T;
        const unsigned long long h = rem % (unsigned long long)H;
        const unsigned long long b = rem / (unsigned long long)H;

        const unsigned long long out_idx =
            (b * (unsigned long long)T + t) * hd_vec +
            h * (unsigned long long)Dh_vec + dv;

        out[out_idx] = attn_out[idx];
    }
}

template <typename VecT>
__device__ __forceinline__ void attn_unpack_vec(
    const VecT* __restrict__ dout,
    VecT* __restrict__ d_attn,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh_vec
) {
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    const unsigned long long hd_vec = (unsigned long long)H * (unsigned long long)Dh_vec;
    const unsigned long long total = (unsigned long long)B * (unsigned long long)T * hd_vec;

    for (unsigned long long idx = tid; idx < total; idx += stride) {
        const unsigned long long dv = idx % (unsigned long long)Dh_vec;
        unsigned long long rem = idx / (unsigned long long)Dh_vec;
        const unsigned long long t = rem % (unsigned long long)T;
        rem /= (unsigned long long)T;
        const unsigned long long h = rem % (unsigned long long)H;
        const unsigned long long b = rem / (unsigned long long)H;

        const unsigned long long dout_idx =
            (b * (unsigned long long)T + t) * hd_vec +
            h * (unsigned long long)Dh_vec + dv;

        d_attn[idx] = dout[dout_idx];
    }
}

// ============================================================================
// 1. QKV Unpack & Pack ([B, T, 3*H*Dh] <-> 3 x [B, H, T, Dh])
// ============================================================================

extern "C" __global__ void qkv_unpack_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)qkv | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v;
    if ((Dh & 3u) == 0u && (ptr_bits & 15u) == 0u) {
        qkv_unpack_vec<float4>(
            reinterpret_cast<const float4*>(qkv),
            reinterpret_cast<float4*>(q),
            reinterpret_cast<float4*>(k),
            reinterpret_cast<float4*>(v),
            B, T, H, Dh >> 2
        );
    } else {
        qkv_unpack_vec<float>(qkv, q, k, v, B, T, H, Dh);
    }
}

extern "C" __global__ void qkv_unpack_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)qkv | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v;
    if ((Dh & 7u) == 0u && (ptr_bits & 15u) == 0u) {
        qkv_unpack_vec<uint4>(
            reinterpret_cast<const uint4*>(qkv),
            reinterpret_cast<uint4*>(q),
            reinterpret_cast<uint4*>(k),
            reinterpret_cast<uint4*>(v),
            B, T, H, Dh >> 3
        );
    } else if ((Dh & 3u) == 0u && (ptr_bits & 7u) == 0u) {
        qkv_unpack_vec<uint2>(
            reinterpret_cast<const uint2*>(qkv),
            reinterpret_cast<uint2*>(q),
            reinterpret_cast<uint2*>(k),
            reinterpret_cast<uint2*>(v),
            B, T, H, Dh >> 2
        );
    } else if ((Dh & 1u) == 0u && (ptr_bits & 3u) == 0u) {
        qkv_unpack_vec<__nv_bfloat162>(
            reinterpret_cast<const __nv_bfloat162*>(qkv),
            reinterpret_cast<__nv_bfloat162*>(q),
            reinterpret_cast<__nv_bfloat162*>(k),
            reinterpret_cast<__nv_bfloat162*>(v),
            B, T, H, Dh >> 1
        );
    } else {
        qkv_unpack_vec<__nv_bfloat16>(qkv, q, k, v, B, T, H, Dh);
    }
}

extern "C" __global__ void qkv_pack_f32(
    const float* __restrict__ dq,
    const float* __restrict__ dk,
    const float* __restrict__ dv,
    float* __restrict__ dqkv,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)dq | (uintptr_t)dk | (uintptr_t)dv | (uintptr_t)dqkv;
    if ((Dh & 3u) == 0u && (ptr_bits & 15u) == 0u) {
        qkv_pack_vec<float4>(
            reinterpret_cast<const float4*>(dq),
            reinterpret_cast<const float4*>(dk),
            reinterpret_cast<const float4*>(dv),
            reinterpret_cast<float4*>(dqkv),
            B, T, H, Dh >> 2
        );
    } else {
        qkv_pack_vec<float>(dq, dk, dv, dqkv, B, T, H, Dh);
    }
}

extern "C" __global__ void qkv_pack_bf16(
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ dk,
    const __nv_bfloat16* __restrict__ dv,
    __nv_bfloat16* __restrict__ dqkv,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)dq | (uintptr_t)dk | (uintptr_t)dv | (uintptr_t)dqkv;
    if ((Dh & 7u) == 0u && (ptr_bits & 15u) == 0u) {
        qkv_pack_vec<uint4>(
            reinterpret_cast<const uint4*>(dq),
            reinterpret_cast<const uint4*>(dk),
            reinterpret_cast<const uint4*>(dv),
            reinterpret_cast<uint4*>(dqkv),
            B, T, H, Dh >> 3
        );
    } else if ((Dh & 3u) == 0u && (ptr_bits & 7u) == 0u) {
        qkv_pack_vec<uint2>(
            reinterpret_cast<const uint2*>(dq),
            reinterpret_cast<const uint2*>(dk),
            reinterpret_cast<const uint2*>(dv),
            reinterpret_cast<uint2*>(dqkv),
            B, T, H, Dh >> 2
        );
    } else if ((Dh & 1u) == 0u && (ptr_bits & 3u) == 0u) {
        qkv_pack_vec<__nv_bfloat162>(
            reinterpret_cast<const __nv_bfloat162*>(dq),
            reinterpret_cast<const __nv_bfloat162*>(dk),
            reinterpret_cast<const __nv_bfloat162*>(dv),
            reinterpret_cast<__nv_bfloat162*>(dqkv),
            B, T, H, Dh >> 1
        );
    } else {
        qkv_pack_vec<__nv_bfloat16>(dq, dk, dv, dqkv, B, T, H, Dh);
    }
}

// ============================================================================
// 2. Attention Pack & Unpack ([B, H, T, Dh] <-> [B, T, H*Dh])
// ============================================================================

extern "C" __global__ void attn_pack_f32(
    const float* __restrict__ attn_out,
    float* __restrict__ out,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)attn_out | (uintptr_t)out;
    if ((Dh & 3u) == 0u && (ptr_bits & 15u) == 0u) {
        attn_pack_vec<float4>(
            reinterpret_cast<const float4*>(attn_out),
            reinterpret_cast<float4*>(out),
            B, T, H, Dh >> 2
        );
    } else {
        attn_pack_vec<float>(attn_out, out, B, T, H, Dh);
    }
}

extern "C" __global__ void attn_pack_bf16(
    const __nv_bfloat16* __restrict__ attn_out,
    __nv_bfloat16* __restrict__ out,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)attn_out | (uintptr_t)out;
    if ((Dh & 7u) == 0u && (ptr_bits & 15u) == 0u) {
        attn_pack_vec<uint4>(
            reinterpret_cast<const uint4*>(attn_out),
            reinterpret_cast<uint4*>(out),
            B, T, H, Dh >> 3
        );
    } else if ((Dh & 3u) == 0u && (ptr_bits & 7u) == 0u) {
        attn_pack_vec<uint2>(
            reinterpret_cast<const uint2*>(attn_out),
            reinterpret_cast<uint2*>(out),
            B, T, H, Dh >> 2
        );
    } else if ((Dh & 1u) == 0u && (ptr_bits & 3u) == 0u) {
        attn_pack_vec<__nv_bfloat162>(
            reinterpret_cast<const __nv_bfloat162*>(attn_out),
            reinterpret_cast<__nv_bfloat162*>(out),
            B, T, H, Dh >> 1
        );
    } else {
        attn_pack_vec<__nv_bfloat16>(attn_out, out, B, T, H, Dh);
    }
}

extern "C" __global__ void attn_unpack_f32(
    const float* __restrict__ dout,
    float* __restrict__ d_attn,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)dout | (uintptr_t)d_attn;
    if ((Dh & 3u) == 0u && (ptr_bits & 15u) == 0u) {
        attn_unpack_vec<float4>(
            reinterpret_cast<const float4*>(dout),
            reinterpret_cast<float4*>(d_attn),
            B, T, H, Dh >> 2
        );
    } else {
        attn_unpack_vec<float>(dout, d_attn, B, T, H, Dh);
    }
}

extern "C" __global__ void attn_unpack_bf16(
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ d_attn,
    unsigned int B,
    unsigned int T,
    unsigned int H,
    unsigned int Dh
) {
    if (B == 0u || T == 0u || H == 0u || Dh == 0u) {
        return;
    }
    const uintptr_t ptr_bits = (uintptr_t)dout | (uintptr_t)d_attn;
    if ((Dh & 7u) == 0u && (ptr_bits & 15u) == 0u) {
        attn_unpack_vec<uint4>(
            reinterpret_cast<const uint4*>(dout),
            reinterpret_cast<uint4*>(d_attn),
            B, T, H, Dh >> 3
        );
    } else if ((Dh & 3u) == 0u && (ptr_bits & 7u) == 0u) {
        attn_unpack_vec<uint2>(
            reinterpret_cast<const uint2*>(dout),
            reinterpret_cast<uint2*>(d_attn),
            B, T, H, Dh >> 2
        );
    } else if ((Dh & 1u) == 0u && (ptr_bits & 3u) == 0u) {
        attn_unpack_vec<__nv_bfloat162>(
            reinterpret_cast<const __nv_bfloat162*>(dout),
            reinterpret_cast<__nv_bfloat162*>(d_attn),
            B, T, H, Dh >> 1
        );
    } else {
        attn_unpack_vec<__nv_bfloat16>(dout, d_attn, B, T, H, Dh);
    }
}

// ============================================================================
// 3. Residual Add (in-place safe: out == a or out == b)
// ============================================================================

extern "C" __global__ void add_f32(
    const float* a,
    const float* b,
    float* out,
    unsigned long long n
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const bool aligned16 = ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15u) == 0u);
    if (aligned16 && n >= 4ull) {
        const unsigned long long n4 = n >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (unsigned long long i = tid; i < n4; i += stride) {
            const float4 va = a4[i];
            const float4 vb = b4[i];
            o4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        }
        for (unsigned long long i = (n4 << 2) + tid; i < n; i += stride) {
            out[i] = a[i] + b[i];
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            out[i] = a[i] + b[i];
        }
    }
}

extern "C" __global__ void add_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    unsigned long long n
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const bool aligned4 = ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 3u) == 0u);
    if (aligned4 && n >= 2ull) {
        const unsigned long long n2 = n >> 1;
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(b);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out);
        for (unsigned long long i = tid; i < n2; i += stride) {
            const float2 va = __bfloat1622float2(a2[i]);
            const float2 vb = __bfloat1622float2(b2[i]);
            o2[i] = __floats2bfloat162_rn(va.x + vb.x, va.y + vb.y);
        }
        if ((n & 1ull) != 0ull && tid == 0ull) {
            const unsigned long long last = n - 1ull;
            out[last] = __float2bfloat16_rn(__bfloat162float(a[last]) + __bfloat162float(b[last]));
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
        }
    }
}

// ============================================================================
// 4. BF16 <-> F32 Cast
// ============================================================================

extern "C" __global__ void cast_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned long long n
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const bool aligned = ((((uintptr_t)src & 7u) == 0u) && (((uintptr_t)dst & 3u) == 0u));
    if (aligned && n >= 2ull) {
        const unsigned long long n2 = n >> 1;
        const float2* s2 = reinterpret_cast<const float2*>(src);
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
        for (unsigned long long i = tid; i < n2; i += stride) {
            const float2 v = s2[i];
            d2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
        if ((n & 1ull) != 0ull && tid == 0ull) {
            dst[n - 1ull] = __float2bfloat16_rn(src[n - 1ull]);
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

extern "C" __global__ void cast_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long n
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const bool aligned = ((((uintptr_t)src & 3u) == 0u) && (((uintptr_t)dst & 7u) == 0u));
    if (aligned && n >= 2ull) {
        const unsigned long long n2 = n >> 1;
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(src);
        float2* d2 = reinterpret_cast<float2*>(dst);
        for (unsigned long long i = tid; i < n2; i += stride) {
            d2[i] = __bfloat1622float2(s2[i]);
        }
        if ((n & 1ull) != 0ull && tid == 0ull) {
            dst[n - 1ull] = __bfloat162float(src[n - 1ull]);
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            dst[i] = __bfloat162float(src[i]);
        }
    }
}

// ============================================================================
// 5. Zero-Sync Device-Side Global Grad-Norm Squared
// ============================================================================

extern "C" __global__ void grad_norm_sq_f32(
    const float* __restrict__ g,
    float* __restrict__ norm_sq_out,
    unsigned long long n
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    float sum = 0.0f;
    if ((((uintptr_t)g & 15u) == 0u) && n >= 4ull) {
        const unsigned long long n4 = n >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(g);
        for (unsigned long long i = tid; i < n4; i += stride) {
            const float4 v = g4[i];
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
        for (unsigned long long i = (n4 << 2) + tid; i < n; i += stride) {
            const float v = g[i];
            sum = fmaf(v, v, sum);
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            const float v = g[i];
            sum = fmaf(v, v, sum);
        }
    }

    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5;

    sum = warp_reduce_sum(sum);
    __shared__ float warp_sums[32];
    if (lane == 0u) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0u) {
            atomicAdd(norm_sq_out, block_sum);
        }
    }
}

extern "C" __global__ void grad_norm_sq_bf16(
    const __nv_bfloat16* __restrict__ g,
    float* __restrict__ norm_sq_out,
    unsigned long long n
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    float sum = 0.0f;
    if ((((uintptr_t)g & 3u) == 0u) && n >= 2ull) {
        const unsigned long long n2 = n >> 1;
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(g);
        for (unsigned long long i = tid; i < n2; i += stride) {
            const float2 v = __bfloat1622float2(g2[i]);
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
        }
        if ((n & 1ull) != 0ull && tid == 0ull) {
            const float v = __bfloat162float(g[n - 1ull]);
            sum = fmaf(v, v, sum);
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            const float v = __bfloat162float(g[i]);
            sum = fmaf(v, v, sum);
        }
    }

    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int num_warps = (blockDim.x + 31u) >> 5;

    sum = warp_reduce_sum(sum);
    __shared__ float warp_sums[32];
    if (lane == 0u) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0u) {
            atomicAdd(norm_sq_out, block_sum);
        }
    }
}

// ============================================================================
// 6. Fused Single-Pass AdamW (Device-Side Grad Clip + Optional BF16 Shadow)
// ============================================================================

__device__ __forceinline__ float adamw_compute_clip(
    const float* __restrict__ norm_sq_ptr,
    float max_norm
) {
    if (norm_sq_ptr != nullptr && max_norm > 0.0f) {
        const float g_norm = sqrtf(*norm_sq_ptr);
        if (g_norm > max_norm) {
            return max_norm / (g_norm + 1e-6f);
        }
    }
    return 1.0f;
}

extern "C" __global__ void adamw_step_f32(
    float* __restrict__ param,
    __nv_bfloat16* __restrict__ param_bf16,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ norm_sq_ptr,
    unsigned long long n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float max_norm
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const float clip = adamw_compute_clip(norm_sq_ptr, max_norm);
    const float decay_factor = 1.0f - lr * weight_decay;
    const float one_minus_beta1 = 1.0f - beta1;
    const float one_minus_beta2 = 1.0f - beta2;

    if (param_bf16 != nullptr) {
        for (unsigned long long i = tid; i < n; i += stride) {
            const float g = grad[i] * clip;
            float p = param[i] * decay_factor;
            const float mi = beta1 * m[i] + one_minus_beta1 * g;
            const float vi = beta2 * v[i] + one_minus_beta2 * g * g;
            const float m_hat = mi * inv_bc1;
            const float v_hat = vi * inv_bc2;
            p = p - lr * m_hat / (sqrtf(v_hat) + eps);
            param[i] = p;
            m[i] = mi;
            v[i] = vi;
            param_bf16[i] = __float2bfloat16_rn(p);
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            const float g = grad[i] * clip;
            float p = param[i] * decay_factor;
            const float mi = beta1 * m[i] + one_minus_beta1 * g;
            const float vi = beta2 * v[i] + one_minus_beta2 * g * g;
            const float m_hat = mi * inv_bc1;
            const float v_hat = vi * inv_bc2;
            p = p - lr * m_hat / (sqrtf(v_hat) + eps);
            param[i] = p;
            m[i] = mi;
            v[i] = vi;
        }
    }
}

extern "C" __global__ void adamw_step_bf16_grad(
    float* __restrict__ param,
    __nv_bfloat16* __restrict__ param_bf16,
    const __nv_bfloat16* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ norm_sq_ptr,
    unsigned long long n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float max_norm
) {
    if (n == 0ull) {
        return;
    }
    const unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const float clip = adamw_compute_clip(norm_sq_ptr, max_norm);
    const float decay_factor = 1.0f - lr * weight_decay;
    const float one_minus_beta1 = 1.0f - beta1;
    const float one_minus_beta2 = 1.0f - beta2;

    if (param_bf16 != nullptr) {
        for (unsigned long long i = tid; i < n; i += stride) {
            const float g = __bfloat162float(grad[i]) * clip;
            float p = param[i] * decay_factor;
            const float mi = beta1 * m[i] + one_minus_beta1 * g;
            const float vi = beta2 * v[i] + one_minus_beta2 * g * g;
            const float m_hat = mi * inv_bc1;
            const float v_hat = vi * inv_bc2;
            p = p - lr * m_hat / (sqrtf(v_hat) + eps);
            param[i] = p;
            m[i] = mi;
            v[i] = vi;
            param_bf16[i] = __float2bfloat16_rn(p);
        }
    } else {
        for (unsigned long long i = tid; i < n; i += stride) {
            const float g = __bfloat162float(grad[i]) * clip;
            float p = param[i] * decay_factor;
            const float mi = beta1 * m[i] + one_minus_beta1 * g;
            const float vi = beta2 * v[i] + one_minus_beta2 * g * g;
            const float m_hat = mi * inv_bc1;
            const float v_hat = vi * inv_bc2;
            p = p - lr * m_hat / (sqrtf(v_hat) + eps);
            param[i] = p;
            m[i] = mi;
            v[i] = vi;
        }
    }
}
