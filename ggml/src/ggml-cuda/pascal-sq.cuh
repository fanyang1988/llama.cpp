#pragma once

// Dedicated single-worker sm_61 H2O build. Capture once on the fixed warmup block.
#include "convert.cuh"
#include "fusion.cuh"
#include "unary.cuh"

#include <cstdio>
#include <map>
#include <mutex>

struct nvl_w8_entry {
    ggml_backend_buffer_t owner   = nullptr;
    int8_t *              q       = nullptr;
    float *               d       = nullptr;
    float *               amax    = nullptr;
    float *               inv_s   = nullptr;
    int                   samples = 0;
    int                   K = 0, M = 0;
};

static std::map<const void *, nvl_w8_entry> nvl_w8_weights;
static std::mutex                           nvl_w8_lock;
static unsigned long long nvl_swiglu_calls = 0;
static unsigned long long nvl_w8_calls = 0, nvl_w8_hits = 0, nvl_w8_bytes = 0, nvl_w8_fallback = 0, nvl_sq_captures = 0;

static __device__ __forceinline__ float nvl_row_inverse(float a, float * warp_max, float * scales, int row) {
    int t = threadIdx.x;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, s));
    }
    if ((t & 31) == 0) {
        warp_max[t / 32] = a;
    }
    __syncthreads();
    if (t < 32) {
        a = t < 8 ? warp_max[t] : 0;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, s));
        }
        if (t == 0) {
            warp_max[0] = a;
        }
    }
    __syncthreads();
    float d = warp_max[0] / 127.0f, inv = d > 0 ? 1.0f / d : 0.0f;
    if (t == 0) {
        scales[row] = d;
    }
    return inv;
}

// 一行对应一个线程块，保留原有 SwiGLU、平滑、最大值和取整顺序。
// 中间值仅在寄存器中复用，不写出 9216 列的浮点激活。
static __global__ void nvl_swiglu_quant(const float * gate, const float * up, const float * smooth,
                                      int8_t * out, float * scales) {
    constexpr int K = 9216;
    constexpr int count = K / 256;
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float warp_max[8];
    float values[count];
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < count; ++j) {
        const int k = j * 256 + t;
        const int pos = row * K + k;
        const float value = (ggml_cuda_op_silu_single(gate[pos]) * up[pos]) * smooth[k];
        values[j] = value;
        a = fmaxf(a, fabsf(value));
    }
    const float inv = nvl_row_inverse(a, warp_max, scales, row);
#pragma unroll
    for (int j = 0; j < count; ++j) {
        out[row * K + j * 256 + t] = (int8_t) max(-127, min(127, __float2int_rn(values[j] * inv)));
    }
}

// 推理激活按固定行宽暂存在寄存器，避免求最大值后重读输入。
template<int K>
static __global__ void nvl_reg_quant(const float * input, int8_t * out, float * scales, int stride,
                                     const float * smooth) {
    const int row = blockIdx.x, t = threadIdx.x;
    __shared__ float warp_max[8];
    static_assert(K % 256 == 0);
    float values[K/256];
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < K/256; ++j) {
        const int k = t + 256*j;
        const float v = input[row*stride + k] * smooth[k];
        values[j] = v;
        a = fmaxf(a, fabsf(v));
    }
    const float inv = nvl_row_inverse(a, warp_max, scales, row);
#pragma unroll
    for (int j = 0; j < K/256; ++j) {
        out[row*K + t + 256*j] = (int8_t) max(-127, min(127, __float2int_rn(values[j]*inv)));
    }
}

static __global__ void nvl_w8_quant_rows(const float * input,
                                         int8_t *      out,
                                         float *       scales,
                                         int           K,
                                         int           R,
                                         int           stride,
                                         const float * smooth_inv) {
    int              row = blockIdx.x, t = threadIdx.x;
    __shared__ float warp_max[8];
    float            a = 0.0f;
    for (int k = t; k < K; k += 256) {
        a = fmaxf(a, fabsf(input[row * stride + k] * (smooth_inv ? smooth_inv[k] : 1.0f)));
    }
    float inv = nvl_row_inverse(a, warp_max, scales, row);
    for (int k = t; k < K; k += 256) {
        out[row * K + k] = (int8_t) max(
            -127, min(127, __float2int_rn(input[row * stride + k] * (smooth_inv ? smooth_inv[k] : 1.0f) * inv)));
    }
}

static __global__ void
nvl_w8_rescale_transpose(const int32_t * input, float * out, const float * wd, const float * xd, int M, int N, int Np) {
    __shared__ float tile[32][33];
    int              tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int row = blockIdx.y * 32 + ty + j, col = blockIdx.x * 32 + tx;
        tile[ty + j][tx] = (row < M && col < N) ? float(input[row * Np + col]) * wd[row] * xd[col] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int row = blockIdx.y * 32 + tx, col = blockIdx.x * 32 + ty + j;
        if (row < M && col < N) {
            out[col * M + row] = tile[tx][ty + j];
        }
    }
}

// Freeze the per-channel range after the first native 512-token calibration block.
static __global__ void nvl_sq_columns(const float * x, float * mx, int K, int R, int stride) {
    int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= K) {
        return;
    }
    float a   = 0.0f;
    int   end = min(R, int(blockIdx.y + 1) * 128);
    for (int row = blockIdx.y * 128; row < end; ++row) {
        a = fmaxf(a, fabsf(x[row * stride + k]));
    }
    atomicMax((unsigned int *) (mx + k), __float_as_uint(a));
}

static __global__ void nvl_sq_inverse(const float * a, const float * w, float * is, int K) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < K) {
        float scale = sqrtf(fmaxf(a[k], 1e-5f) / fmaxf(w[k], 1e-5f));
        is[k]       = 1.0f / fmaxf(scale, 1e-5f);
    }
}

static __global__ void nvl_sq_weight(float * w, const float * is, int K, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K * M) {
        w[i] /= is[i % K];
    }
}

static bool nvl_try_w8a8(ggml_backend_cuda_context &           ctx,
                         const ggml_tensor *                   w,
                         const ggml_tensor *                   x,
                         const ggml_tensor *                   ids,
                         ggml_tensor *                         out,
                         const ggml_cuda_mm_fusion_args_host * fusion, bool swiglu = false) {
    if (ctx.device != 0 || ggml_cuda_info().devices[ctx.device].cc != 610 || out->type != GGML_TYPE_F32 || !w->buffer ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || ids || fusion ||
        (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || x->type != GGML_TYPE_F32 || w->ne[1] < 1024 ||
        x->ne[1] < 128 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(out) || x->nb[0] != 4) {
        ++nvl_w8_fallback;
        return false;
    }
    int K = w->ne[0], M = w->ne[1], N = x->ne[1];
    GGML_ASSERT(K % 4 == 0 && M % 4 == 0 && int64_t(K) * 127 * 127 < INT32_MAX);
    auto                    stream = ctx.stream();
    cudaStreamCaptureStatus cap;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        ++nvl_w8_fallback;
        return false;
    }
    std::lock_guard<std::mutex> guard(nvl_w8_lock);
    auto                        it = nvl_w8_weights.find(w->data);
    if (it == nvl_w8_weights.end()) {
        if (swiglu || N != 512) {
            return false;
        }
        nvl_w8_entry e;
        e.owner   = w->buffer;
        e.K       = K;
        e.M       = M;
        e.samples = N;
        CUDA_CHECK(cudaMalloc(&e.amax, size_t(K) * 4));
        CUDA_CHECK(cudaMemsetAsync(e.amax, 0, size_t(K) * 4, stream));
        nvl_sq_columns<<<dim3((K + 255) / 256, (N + 127) / 128), 256, 0, stream>>>((const float *) x->data, e.amax, K,
                                                                                   N, x->nb[1] / 4);
        CUDA_CHECK(cudaGetLastError());
        nvl_w8_weights.emplace(w->data, e);
        ++nvl_sq_captures;
        ++nvl_w8_fallback;
        return false;
    }
    auto & e0 = it->second;
    GGML_ASSERT(e0.K == K && e0.M == M);
    if (!e0.q) {
        CUDA_CHECK(cudaMalloc(&e0.q, size_t(K) * M));
        CUDA_CHECK(cudaMalloc(&e0.d, size_t(M) * 4));
        CUDA_CHECK(cudaMalloc(&e0.inv_s, size_t(K) * 4));
        ggml_cuda_pool_alloc<float> fw(ctx.pool(), size_t(K) * M), wm(ctx.pool(), K);
        CUDA_CHECK(cudaMemsetAsync(wm.get(), 0, size_t(K) * 4, stream));
        auto convert = ggml_get_to_fp32_cuda(w->type);
        GGML_ASSERT(convert);
        convert(w->data, fw.get(), int64_t(K) * M, stream);
        nvl_sq_columns<<<dim3((K + 255) / 256, (M + 127) / 128), 256, 0, stream>>>(fw.get(), wm.get(), K, M, K);
        nvl_sq_inverse<<<(K + 255) / 256, 256, 0, stream>>>(e0.amax, wm.get(), e0.inv_s, K);
        nvl_sq_weight<<<(K * M + 255) / 256, 256, 0, stream>>>(fw.get(), e0.inv_s, K, M);
        nvl_w8_quant_rows<<<M, 256, 0, stream>>>(fw.get(), e0.q, e0.d, K, M, K, nullptr);
        CUDA_CHECK(cudaGetLastError());
        nvl_w8_bytes += size_t(K) * M + size_t(M) * 4 + size_t(K) * 8;
        fprintf(stderr, "NVL_SQ_PACK {\"name\":\"%s\",\"K\":%d,\"M\":%d,\"calibration_tokens\":%d,\"alpha\":0.5}\n",
                w->name, K, M, e0.samples);
    } else {
        ++nvl_w8_hits;
    }

    ++nvl_w8_calls;
    auto &                        e  = it->second;
    int                           Np = (N + 3) / 4 * 4;
    ggml_cuda_pool_alloc<int8_t>  xq(ctx.pool(), size_t(K) * Np);
    ggml_cuda_pool_alloc<float>   xd(ctx.pool(), N);
    ggml_cuda_pool_alloc<int32_t> tmp(ctx.pool(), size_t(M) * Np);
    if (swiglu) {
        ++nvl_swiglu_calls;
        nvl_swiglu_quant<<<N, 256, 0, stream>>>((const float *) x->src[0]->data, (const float *) x->src[1]->data,
                                                e.inv_s, xq.get(), xd.get());
    } else if (K == 2560) {
        nvl_reg_quant<2560><<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), x->nb[1]/4, e.inv_s);
    } else if (K == 4096) {
        nvl_reg_quant<4096><<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), x->nb[1]/4, e.inv_s);
    } else {
        nvl_w8_quant_rows<<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), K, N, x->nb[1] / 4, e.inv_s);
    }
    CUDA_CHECK(cudaGetLastError());
    auto handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    const int alpha = 1, beta = 0;
    if (Np > N) {
        CUDA_CHECK(cudaMemsetAsync(xq.get() + size_t(K) * N, 0, size_t(K) * (Np - N), stream));
    }
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, Np, M, K, &alpha, xq.get(), CUDA_R_8I, K, e.q,
                              CUDA_R_8I, K, &beta, tmp.get(), CUDA_R_32I, Np, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    nvl_w8_rescale_transpose<<<dim3((N + 31) / 32, (M + 31) / 32), dim3(32, 8), 0, stream>>>(
        tmp.get(), (float *) out->data, e.d, xd.get(), M, N, Np);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool nvl_pascal_swiglu_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * x = dst->src[1];
    const auto * w = dst->src[0];
    if (x->ne[0] != 9216 || w->ne[0] != 9216 || w->ne[1] != 2560 || !ggml_is_contiguous(x) ||
        !x->src[1] || ggml_get_glu_op(x) != GGML_GLU_OP_SWIGLU || ggml_get_src_scale(dst, 0) ||
        ggml_get_src_scale(dst, 1)) {
        return false;
    }
    for (const auto * src : { x->src[0], x->src[1] }) {
        if (src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !ggml_are_same_shape(src, x)) {
            return false;
        }
    }
    return nvl_try_w8a8(ctx, w, x, nullptr, dst, nullptr, true);
}

void nvl_pascal_free_weights(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> guard(nvl_w8_lock);
    for (auto it = nvl_w8_weights.begin(); it != nvl_w8_weights.end();) {
        auto & e = it->second;
        if (e.owner != buffer) {
            ++it;
            continue;
        }
        cudaFree(e.q);
        cudaFree(e.d);
        cudaFree(e.amax);
        cudaFree(e.inv_s);
        it = nvl_w8_weights.erase(it);
    }
}

__attribute__((destructor)) static void nvl_w8_report() {
    fprintf(stderr, "NVL_SWIGLU_QUANT calls=%llu\n", nvl_swiglu_calls);
    fprintf(stderr, "NVL_W8A8_VIEW {\"calls\":%llu,\"hits\":%llu,\"weights\":%llu,\"bytes\":%llu,\"fallback\":%llu}\n",
            nvl_w8_calls, nvl_w8_hits, nvl_sq_captures, nvl_w8_bytes, nvl_w8_fallback);
}
