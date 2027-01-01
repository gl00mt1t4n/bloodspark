#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_exact_scalar(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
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

extern "C" __global__ void gelu_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = gelu_exact_scalar(x[idx]);
    }
}

extern "C" __global__ void gelu_f32_vec4(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n4
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* out4 = reinterpret_cast<float4*>(out);
        float4 v = x4[idx];
        float4 o;
        o.x = gelu_exact_scalar(v.x);
        o.y = gelu_exact_scalar(v.y);
        o.z = gelu_exact_scalar(v.z);
        o.w = gelu_exact_scalar(v.w);
        out4[idx] = o;
    }
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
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

    const unsigned long long row_offset = (unsigned long long)row * cols;
    const float* x_row = x + row_offset;
    float* out_row = out + row_offset;

    const bool aligned16 = ((((uintptr_t)x_row | (uintptr_t)w | (uintptr_t)out_row) & 15u) == 0u);
    if ((cols & 3u) == 0u && cols <= 4096u && aligned16) {
        const unsigned int cols4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* out4 = reinterpret_cast<float4*>(out_row);

        float4 cache[4];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c4 = tid + (unsigned int)k * 256u;
            if (c4 < cols4) {
                float4 v = x4[c4];
                cache[k] = v;
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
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
                if (inv_rms_out != 0) {
                    inv_rms_out[row] = inv_rms;
                }
            }
        }
        __syncthreads();

        const float inv_rms = smem[0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c4 = tid + (unsigned int)k * 256u;
            if (c4 < cols4) {
                float4 v = cache[k];
                float4 ww = w4[c4];
                float4 o;
                o.x = v.x * inv_rms * ww.x;
                o.y = v.y * inv_rms * ww.y;
                o.z = v.z * inv_rms * ww.z;
                o.w = v.w * inv_rms * ww.w;
                out4[c4] = o;
            }
        }
        return;
    }

    float sq = 0.0f;
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        float v = x_row[c];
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
            if (inv_rms_out != 0) {
                inv_rms_out[row] = inv_rms;
            }
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        out_row[c] = x_row[c] * inv_rms * w[c];
    }
}

extern "C" __global__ void softmax_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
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

    const unsigned long long row_offset = (unsigned long long)row * cols;
    const float* x_row = x + row_offset;
    float* out_row = out + row_offset;

    if (cols <= 1024u) {
        float reg[4];
        float tmax = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c = tid + (unsigned int)k * 256u;
            if (c < cols) {
                float v = x_row[c];
                reg[k] = v;
                tmax = max_nan(tmax, v);
            }
        }

        tmax = warp_reduce_max(tmax);
        if (lane == 0u) {
            smem[warp] = tmax;
        }
        __syncthreads();

        if (warp == 0u) {
            float m = (lane < 8u) ? smem[lane] : -INFINITY;
            m = warp_reduce_max(m);
            if (lane == 0u) {
                smem[0] = m;
            }
        }
        __syncthreads();

        const float row_max = smem[0];
        float tsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c = tid + (unsigned int)k * 256u;
            if (c < cols) {
                float e = expf(reg[k] - row_max);
                reg[k] = e;
                tsum += e;
            }
        }

        tsum = warp_reduce_sum(tsum);
        if (lane == 0u) {
            smem[warp] = tsum;
        }
        __syncthreads();

        if (warp == 0u) {
            float s = (lane < 8u) ? smem[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0u) {
                smem[0] = 1.0f / s;
            }
        }
        __syncthreads();

        const float inv_sum = smem[0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int c = tid + (unsigned int)k * 256u;
            if (c < cols) {
                out_row[c] = reg[k] * inv_sum;
            }
        }
        return;
    }

    float tmax = -INFINITY;
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        tmax = max_nan(tmax, x_row[c]);
    }
    tmax = warp_reduce_max(tmax);
    if (lane == 0u) {
        smem[warp] = tmax;
    }
    __syncthreads();

    if (warp == 0u) {
        float m = (lane < 8u) ? smem[lane] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane == 0u) {
            smem[0] = m;
        }
    }
    __syncthreads();

    const float row_max = smem[0];
    float tsum = 0.0f;
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        tsum += expf(x_row[c] - row_max);
    }
    tsum = warp_reduce_sum(tsum);
    if (lane == 0u) {
        smem[warp] = tsum;
    }
    __syncthreads();

    if (warp == 0u) {
        float s = (lane < 8u) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0u) {
            smem[0] = 1.0f / s;
        }
    }
    __syncthreads();

    const float inv_sum = smem[0];
    for (unsigned long long c = tid; c < (unsigned long long)cols; c += 256ull) {
        out_row[c] = expf(x_row[c] - row_max) * inv_sum;
    }
}
