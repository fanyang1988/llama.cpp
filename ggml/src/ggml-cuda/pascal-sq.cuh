#pragma once

// Dedicated single-worker sm_61 H2O build. Capture once on the fixed warmup block.
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "unary.cuh"

#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>

// 单份 W8 直接写进最终布局。Q4/Q6 原始权重不变，校准后不再做布局转换。
enum class nvl_w8_layout { linear, blocked, transposed };

static __host__ __device__ constexpr nvl_w8_layout nvl_weight_layout(int K, int M) {
    if ((K == 2560 && (M == 8192 || M == 4096)) || (M == 2560 && (K == 4096 || K == 9216))) {
        return nvl_w8_layout::blocked;
    }
    if (K == 2560 && M == 9216) {
        return nvl_w8_layout::transposed;
    }
    return nvl_w8_layout::linear;
}

static unsigned long long nvl_layout_weights[3] = {}, nvl_blocked_calls = 0, nvl_transposed_calls = 0, nvl_tt_calls = 0;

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
static unsigned long long nvl_swiglu_calls = 0, nvl_pair_calls = 0;
static unsigned long long nvl_w8_calls = 0, nvl_w8_hits = 0, nvl_w8_bytes = 0, nvl_sq_captures = 0;
// 部分回退发生在获取权重锁之前。
static std::atomic<unsigned long long> nvl_w8_fallback{0};

template<int NW>
static __device__ __forceinline__ float nvl_row_inverse(float a, float (&warp_max)[NW], float * scales, int row) {
    static_assert(NW > 0 && NW <= 32);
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
        a = t < NW ? warp_max[t] : 0;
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
                                         const float * smooth_inv,
                                         nvl_w8_layout layout = nvl_w8_layout::linear) {
    int              row = blockIdx.x, t = threadIdx.x;
    __shared__ float warp_max[8];
    float            a = 0.0f;
    for (int k = t; k < K; k += 256) {
        a = fmaxf(a, fabsf(input[row * stride + k] * (smooth_inv ? smooth_inv[k] : 1.0f)));
    }
    float inv = nvl_row_inverse(a, warp_max, scales, row);
    for (int k = t; k < K; k += 256) {
        int index = row * K + k;
        if (layout == nvl_w8_layout::blocked) {
            // [M/128][K/4][128][4]，每组四个有符号字节用于一次 DP4A。
            index = ((row / 128) * (K / 4) + k / 4) * 512 + (row % 128) * 4 + k % 4;
        } else if (layout == nvl_w8_layout::transposed) {
            index = k * R + row;
        }
        out[index] = (int8_t) max(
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

// 将四个相邻 K 位置的四个通道重排为每个通道一个 DP4A 操作数。
static __device__ __forceinline__ int4 nvl_dp4a_interleave(const int4 a) {
    const int lo0 = __byte_perm(a.x, a.y, 0x5140), hi0 = __byte_perm(a.x, a.y, 0x7362);
    const int lo1 = __byte_perm(a.z, a.w, 0x5140), hi1 = __byte_perm(a.z, a.w, 0x7362);
    return make_int4(__byte_perm(lo0, lo1, 0x5410), __byte_perm(lo0, lo1, 0x7632),
                     __byte_perm(hi0, hi1, 0x5410), __byte_perm(hi0, hi1, 0x7632));
}

// sm_61：每个线程块处理 128 个通道以及 T 个 token，K 方向每次预取 16 或 32 字节。
// 线性权重在共享内存中转置，分块权重直接向量读取，转置权重在寄存器中重组。
// 线程块的两个缓冲区交替使用，同一个屏障同时保护上一块的读和下一块的写。
template<int T, nvl_w8_layout Layout, bool Raw = false, bool Compact = Raw, int Unroll = 2>
static __device__ __forceinline__ void nvl_dp4a_tile(
        const int8_t * __restrict__ w, const int8_t * __restrict__ x, std::conditional_t<Raw, int32_t, float> * __restrict__ out,
        const float * __restrict__ wd, const float * __restrict__ xd, int M, int N, int K) {
    // FFN 窄尾块用 128 线程，双投影 80/96/112 列用 256 线程，各自保持 int4 读取。
    static_assert(Raw ? (Layout == nvl_w8_layout::transposed && (Compact ? (T == 32 || T == 48 || T == 64) : (T == 80 || T == 96 || T == 112)))
                      : Compact ? (Layout == nvl_w8_layout::blocked && (T == 48 || T == 56 || T == 64))
                                : (T == 64 || T == 80 || T == 96 || T == 112 || T == 128));
    constexpr int rows = Compact ? 8 : 16;
    constexpr int step = Compact ? 16 : 32;
    constexpr int J = T / rows;
    __shared__ __align__(16) int sw[2][step / 4][132], sx[2][step / 4][T + 4];
    const int t = threadIdx.x, row = Compact ? t : t / 2, q = Compact ? 0 : (t % 2) * 4;
    const int m0 = blockIdx.y * 128, n0 = blockIdx.x * T;
    const int u = (t % 2) + (t / (2*rows)) * 2, v = (t / 2) % rows;
    const bool valid = row < T && n0 + row < N;
    int acc[8][J] = {};
    int4 a, b;
    auto load = [&](int k) {
        if constexpr (Layout == nvl_w8_layout::blocked) {
            a = ((const int4 *) w)[(m0 * K + k * 128) / 16 + t];
        } else if constexpr (Layout == nvl_w8_layout::transposed) {
            // 同一个 [K][M] 缓冲区可以原样作为 cuBLAS 的转置 B。
            const int * src = (const int *) (w + (k + (t / 32) * 4) * M + m0 + 4 * (t % 32));
            const int a0 = src[0], a1 = src[M / 4], a2 = src[2 * M / 4], a3 = src[3 * M / 4];
            const int lo0 = __byte_perm(a0, a1, 0x5140), hi0 = __byte_perm(a0, a1, 0x7362);
            const int lo1 = __byte_perm(a2, a3, 0x5140), hi1 = __byte_perm(a2, a3, 0x7362);
            a = make_int4(__byte_perm(lo0, lo1, 0x5410), __byte_perm(lo0, lo1, 0x7632),
                          __byte_perm(hi0, hi1, 0x5410), __byte_perm(hi0, hi1, 0x7632));
        } else {
            a = *(const int4 *) (w + (m0 + row) * K + k + q * 4);
        }
        b = valid ? *(const int4 *) (x + (n0 + row) * K + k + q * 4) : make_int4(0, 0, 0, 0);
    };
    auto stage = [&](int p) {
        if constexpr (Layout == nvl_w8_layout::linear) {
            sw[p][q + 0][row] = a.x;
            sw[p][q + 1][row] = a.y;
            sw[p][q + 2][row] = a.z;
            sw[p][q + 3][row] = a.w;
        } else {
            *(int4 *) &sw[p][t / 32][4 * (t % 32)] = a;
        }
        if (row < T) {
            sx[p][q + 0][row] = b.x;
            sx[p][q + 1][row] = b.y;
            sx[p][q + 2][row] = b.z;
            sx[p][q + 3][row] = b.w;
        }
    };
    load(0);
    stage(0);
    // 每两轮正好交换回原缓冲区，编译器可直接使用固定偏移。
#pragma unroll Unroll
    for (int kb = 0; kb < K; kb += step) {
        const int p = (kb / step) & 1;
        __syncthreads();
        if (kb + step < K) {
            load(kb + step);
        }
#pragma unroll
        for (int k = 0; k < step / 4; ++k) {
            const int4 wa = *(const int4 *) &sw[p][k][u * 4];
            const int4 wb = *(const int4 *) &sw[p][k][u * 4 + 64];
            const int4 xa = *(const int4 *) &sx[p][k][v * 4];
            const int wr[] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
            int xr[J] = { xa.x, xa.y, xa.z, xa.w };
            if constexpr (J == 8) {
                const int4 xb = *(const int4 *) &sx[p][k][v * 4 + 4*rows];
                xr[4] = xb.x;
                xr[5] = xb.y;
                xr[6] = xb.z;
                xr[7] = xb.w;
            } else if constexpr (J > 4) {
                if constexpr (J == 5) {
                    xr[4] = sx[p][k][4*rows + v];
                } else {
                    const int2 xb = *(const int2 *) &sx[p][k][v * 2 + 4*rows];
                    xr[4] = xb.x;
                    xr[5] = xb.y;
                    if constexpr (J == 7) {
                        xr[6] = sx[p][k][v + 6*rows];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < J; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i][j] = __dp4a(wr[i], xr[j], acc[i][j]);
                }
            }
        }
        if (kb + step < K) {
            stage(p ^ 1);
        }
    }
    // token 内通道连续，保持原有的 INT32 转浮点、权重缩放、激活缩放顺序。
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int n = n0 + (j < 4 || J == 8 ? v * 4 + j % 4 + 4*rows*(j / 4) :
                            J == 5 ? 4*rows + v : j < 6 ? 4*rows + v * 2 + j - 4 : 6*rows + v);
        if (n < N) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int m = m0 + u * 4 + i * 64;
                if constexpr (Raw) {
                    *(int4 *) (out + n * M + m) = make_int4(acc[4*i][j], acc[4*i + 1][j],
                                                            acc[4*i + 2][j], acc[4*i + 3][j]);
                } else {
                    const float4 d = *(const float4 *) (wd + m);
                    const float scale = xd[n];
                    *(float4 *) (out + n * M + m) = make_float4(
                        float(acc[4*i + 0][j]) * d.x * scale, float(acc[4*i + 1][j]) * d.y * scale,
                        float(acc[4*i + 2][j]) * d.z * scale, float(acc[4*i + 3][j]) * d.w * scale);
                }
            }
        }
    }
}

template<int T, nvl_w8_layout Layout, bool Raw = false, bool Compact = Raw>
static __global__ __launch_bounds__(Compact ? 128 : 256, Compact ? 3 : 2) void nvl_dp4a_rescale(
        const int8_t * __restrict__ w, const int8_t * __restrict__ x, std::conditional_t<Raw, int32_t, float> * __restrict__ out,
        const float * __restrict__ wd, const float * __restrict__ xd, int M, int N, int K) {
    nvl_dp4a_tile<T, Layout, Raw, Compact>(w, x, out, wd, xd, M, N, K);
}

// 同一网格覆盖两份独立的 W8 和 A8。每个线程块只处理一组投影。
template<int T>
static __global__ __launch_bounds__(256, 2) void nvl_dual_gate(
        const int8_t * gate, const int8_t * up, const int8_t * x, int32_t * acc, int n, int ld) {
    const int j = blockIdx.z;
    nvl_dp4a_tile<T, nvl_w8_layout::transposed, true, false, T == 112 ? 4 : 2>(
        j ? up : gate, x + j * ld * 2560, acc + j * ld * 9216, nullptr, nullptr, 9216, n, 2560);
}

// 129–176 列在一个线程块内覆盖全部 token，两路投影各读一次对应的权重。
// 144/160 列每个线程处理 4+2 个通道，176 列只处理 4 个，避免累加器溢出。
template<int T>
static __global__ __launch_bounds__(256, 2) void nvl_narrow_gate(
        const int8_t * __restrict__ gate, const int8_t * __restrict__ up,
        const int8_t * __restrict__ input, int32_t * __restrict__ acc, int n, int ld) {
    static_assert(T == 144 || T == 160 || T == 176);
    constexpr int M = 9216, K = 2560;
    constexpr int channels = T == 176 ? 64 : 96;
    constexpr int H = channels / 16, J = T / 16;
    const int b = blockIdx.z, m0 = blockIdx.y * channels;
    // 337–352 列按两个 176 列块计算，第二块仍有至少 161 个有效 token。
    // 两路投影之间的跨度始终取完整的 ld，块内只需保护第 128 列之后的尾部。
    const int first = T == 176 ? blockIdx.x * T : 0;
    n -= first;
    const int8_t * w = b ? up : gate;
    const int8_t * x = input + (b*ld + first)*K;
    int32_t * out = acc + (b*ld + first)*M;
    const int t = threadIdx.x, row = t/2, q = (t%2)*4;
    const int u = t%2 + 2*(t/32), v = (t/2)%16;
    __shared__ __align__(16) int sw[2][8][channels + 4], sx[2][8][T + 4];
    // 前四个 warp 读取 64 通道，另两个 warp 读取相邻的 32 通道。
    const int wi = t < 128 ? t/16 : (t-128)/8;
    const int wj = t < 128 ? t%16 : 16 + t%8;
    int sums[J][H] = {};
    int4 wa, xa, xb;
    auto load = [&](int k) {
        if (t < channels*2) {
            const int * src = (const int *) (w + (k + wi*4)*M + m0 + 4*wj);
            wa = make_int4(src[0], src[M/4], src[M/2], src[3*M/4]);
        }
        xa = *(const int4 *) (x + row*K + k + q*4);
        xb = row+128 < n ? *(const int4 *) (x + (row+128)*K + k + q*4) : make_int4(0, 0, 0, 0);
    };
    auto stage = [&](int p) {
        if (t < channels*2) {
            *(int4 *) &sw[p][wi][4*wj] = nvl_dp4a_interleave(wa);
        }
        sx[p][q+0][row] = xa.x;
        sx[p][q+1][row] = xa.y;
        sx[p][q+2][row] = xa.z;
        sx[p][q+3][row] = xa.w;
        if (row < T-128) {
            sx[p][q+0][128+row] = xb.x;
            sx[p][q+1][128+row] = xb.y;
            sx[p][q+2][128+row] = xb.z;
            sx[p][q+3][128+row] = xb.w;
        }
    };
    load(0);
    stage(0);
#pragma unroll 4
    for (int kb = 0; kb < K; kb += 32) {
        const int p = (kb/32)&1;
        __syncthreads();
        if (kb+32 < K) {
            load(kb+32);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k == 4 && kb + 32 < K) {
                stage(p ^ 1);
            }
            const int4 g = *(const int4 *) &sw[p][k][u*4];
            int2 h = {};
            if constexpr (H == 6) {
                h = *(const int2 *) &sw[p][k][64 + u*2];
            }
            const int4 a = *(const int4 *) &sx[p][k][v*4];
            const int4 z = *(const int4 *) &sx[p][k][v*4+64];
            const int ww[] = {g.x, g.y, g.z, g.w, h.x, h.y};
            int xx[J] = {a.x, a.y, a.z, a.w, z.x, z.y, z.z, z.w};
#pragma unroll
            for (int j = 8; j < J; ++j) {
                xx[j] = sx[p][k][128 + 16*(j-8) + v];
            }
#pragma unroll
            for (int j = 0; j < J; ++j) {
#pragma unroll
                for (int i = 0; i < H; ++i) {
                    sums[j][i] = __dp4a(ww[i], xx[j], sums[j][i]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int r = j < 8 ? v*4 + j%4 + (j/4)*64 : 128 + 16*(j-8) + v;
        if (j < 8 || r < n) {
            *(int4 *) (out + r*M + m0 + u*4) = make_int4(sums[j][0], sums[j][1], sums[j][2], sums[j][3]);
            if constexpr (H == 6) {
                *(int2 *) (out + r*M + m0 + 64 + u*2) = make_int2(sums[j][4], sums[j][5]);
            }
        }
    }
}

// 固定投影形状，使 K 循环和加载地址在编译期确定。保留原布局、缩放顺序和越界保护。
template<int M, int K, int T, bool Compact>
static __global__ __launch_bounds__(Compact ? 128 : 256, Compact ? 3 : 2) void nvl_dp4a_fixed(
        const int8_t * w, const int8_t * x, float * out, const float * wd, const float * xd, int n) {
    static_assert(M == 1024 || M == 2560 || M == 4096 || M == 8192);
    static_assert(M == 2560 ? (K == 4096 || K == 9216) : K == 2560);
    constexpr auto layout = nvl_weight_layout(K, M);
    nvl_dp4a_tile<T, layout, false, Compact, K == 9216 ? 4 : 2>(w, x, out, wd, xd, M, n, K);
}

static unsigned long long nvl_dp96_calls = 0, nvl_dp112_calls = 0;
static unsigned long long nvl_dp64_calls = 0, nvl_dp80_calls = 0, nvl_ffn_tail_calls = 0;

static unsigned long long nvl_compact_calls = 0;
template<int T, nvl_w8_layout L, bool Compact = false, int FixedM = 0, int FixedK = 2560>
static void nvl_launch_dp4a(cudaStream_t stream, const nvl_w8_entry & e, const int8_t * x, float * out,
                            const float * xd, int N) {
    nvl_compact_calls += Compact;
    const dim3 grid((N + T - 1) / T, e.M / 128);
    constexpr int threads = Compact ? 128 : 256;
    if constexpr (FixedM) {
        static_assert(L == nvl_weight_layout(FixedK, FixedM));
        GGML_ASSERT(e.M == FixedM && e.K == FixedK);
        nvl_dp4a_fixed<FixedM, FixedK, T, Compact><<<grid, threads, 0, stream>>>(e.q, x, out, e.d, xd, N);
    } else {
        nvl_dp4a_rescale<T, L, false, Compact><<<grid, threads, 0, stream>>>(e.q, x, out, e.d, xd, e.M, N, e.K);
    }
    nvl_dp64_calls += T == 64;
    nvl_dp80_calls += T == 80;
    nvl_dp96_calls += T == 96;
    nvl_dp112_calls += T == 112;
}

// 中等长度后缀的输入投影。
template<int M>
static void nvl_launch_mid(cudaStream_t stream, const nvl_w8_entry & e, const int8_t * x, float * out,
                           const float * xd, int N) {
    static_assert(M == 1024 || M == 4096 || M == 8192);
    constexpr int K = 2560;
    constexpr auto layout = nvl_weight_layout(K, M);
    if (N <= 160) {
        nvl_launch_dp4a<80, layout, false, M, K>(stream, e, x, out, xd, N);
    } else if constexpr (M == 1024) {
        nvl_launch_dp4a<64, layout, false, M, K>(stream, e, x, out, xd, N);
    } else if (N <= 192) {
        nvl_launch_dp4a<64, layout, false, M, K>(stream, e, x, out, xd, N);
    } else if constexpr (M == 4096) {
        nvl_launch_dp4a<56, layout, true, M, K>(stream, e, x, out, xd, N);
    } else {
        nvl_launch_dp4a<112, layout, false, M, K>(stream, e, x, out, xd, N);
    }
}

// 满块无需尾列判断，注意力输出投影也直接写回缩放后的 FP32，省去 INT32 暂存和转置。
template<int M, int K, int T, int Unroll>
static __global__ __launch_bounds__(256, 2) void nvl_full_dp4a(
        const int8_t * w, const int8_t * x, float * out, const float * wd, const float * xd) {
    static_assert(512 % T == 0 && M % 128 == 0);
    nvl_dp4a_tile<T, nvl_weight_layout(K, M), false, false, Unroll>(w, x, out, wd, xd, M, 512, K);
}

// 注意力输出和 FFN 下投影按 128 个输出通道打包。两者共用一套列分块，
// 不保留第二份线性权重，非整块也必须走分块内核。
template<int K>
static void nvl_launch_output(cudaStream_t stream, const nvl_w8_entry & e, const int8_t * x, float * out,
                              const float * xd, int N) {
    constexpr auto layout = nvl_weight_layout(K, 2560);
    static_assert(layout == nvl_w8_layout::blocked);
    if (N == 512) {
        nvl_full_dp4a<2560, K, 128, 4><<<dim3(4, 20), 256, 0, stream>>>(e.q, x, out, e.d, xd);
    } else if (N == 64) {
        nvl_launch_dp4a<64, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else if (N < 97) {
        nvl_launch_dp4a<48, layout, true, 2560, K>(stream, e, x, out, xd, N);
    } else if (N <= 112) {
        nvl_launch_dp4a<56, layout, true, 2560, K>(stream, e, x, out, xd, N);
    } else if (N < 128) {
        nvl_launch_dp4a<64, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else if (N == 128) {
        // 两个 64 列块让 2560 通道投影从 20 个线程块增加到 40 个。
        nvl_launch_dp4a<64, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else if ((N > 128 && N <= 160) || (N > (K == 9216 ? 256 : 288) && N <= 320)) {
        // 257–288 列的下投影也用四块，使 20 个通道块各自多一个并行块。
        nvl_launch_dp4a<80, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else if (N > 160 && N <= 192) {
        nvl_launch_dp4a<K == 4096 ? 64 : 96, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else if ((N > 192 && N <= 224) || (N > 384 && N <= 448)) {
        nvl_launch_dp4a<112, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else if ((K == 4096 && N > 256 && N <= 288) || (N > 320 && N <= 384) || (N > 448 && N <= 480)) {
        nvl_launch_dp4a<96, layout, false, 2560, K>(stream, e, x, out, xd, N);
    } else {
        nvl_launch_dp4a<128, layout, false, 2560, K>(stream, e, x, out, xd, N);
    }
    ++nvl_blocked_calls;
}

// 只有 blocked 专用布局要求所有宽度走 DP4A。其余布局在非目标宽度继续使用 cuBLAS。
static bool nvl_try_dp4a(cudaStream_t stream, const nvl_w8_entry & e, const int8_t * x, float * out,
                        const float * xd, int N) {
    const int K = e.K, M = e.M;
    const auto layout = nvl_weight_layout(K, M);
    if (reinterpret_cast<uintptr_t>(out) % 16 != 0) {
        return false;
    }
    // 只对已验证的 K/M 组合换分块，其余布局仍交给 cuBLAS。
    if (M == 2560 && K == 4096) {
        nvl_launch_output<4096>(stream, e, x, out, xd, N);
    } else if (M == 2560 && K == 9216) {
        nvl_launch_output<9216>(stream, e, x, out, xd, N);
    } else if (layout == nvl_w8_layout::blocked) {
        if (N == 512 && M == 8192) {
            nvl_full_dp4a<8192, 2560, 128, 2><<<dim3(4, 64), 256, 0, stream>>>(e.q, x, out, e.d, xd);
        } else if (N == 512 && M == 4096) {
            nvl_full_dp4a<4096, 2560, 64, 2><<<dim3(8, 32), 256, 0, stream>>>(e.q, x, out, e.d, xd);
            ++nvl_dp64_calls;
        } else if (N <= 64) {
            nvl_launch_dp4a<64, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else if (N <= 80) {
            nvl_launch_dp4a<80, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else if (N <= 96) {
            nvl_launch_dp4a<96, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else if (N <= 112) {
            nvl_launch_dp4a<112, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else if (N == 128) {
            if (M == 8192) {
                nvl_launch_dp4a<64, nvl_w8_layout::blocked, false, 8192>(stream, e, x, out, xd, N);
            } else {
                nvl_launch_dp4a<64, nvl_w8_layout::blocked, false, 4096>(stream, e, x, out, xd, N);
            }
        } else if (M == 8192 && N > 160 && N <= 168) {
            // 3 × 56 覆盖短尾，避免 3 × 64 的无效点积。
            nvl_launch_dp4a<56, nvl_w8_layout::blocked, true, 8192>(stream, e, x, out, xd, N);
        } else if (N > 128 && N <= 224) {
            if (M == 8192) {
                nvl_launch_mid<8192>(stream, e, x, out, xd, N);
            } else {
                nvl_launch_mid<4096>(stream, e, x, out, xd, N);
            }
        } else if (M == 8192 && N > 224 && N <= 240) {
            nvl_launch_dp4a<80, nvl_w8_layout::blocked, false, 8192>(stream, e, x, out, xd, N);
        } else if (M == 4096 && N > 224 && N <= 240) {
            nvl_launch_dp4a<48, nvl_w8_layout::blocked, true>(stream, e, x, out, xd, N);
        } else if (N >= 256 && N <= 384) {
            // 同为 2560 输入，4096 行更适合紧凑块，8192 行优先整除或接近整除。
            constexpr auto blocked = nvl_w8_layout::blocked;
            if (M == 4096) {
                if (N > 256 && N <= 280) {
                    nvl_launch_dp4a<56, blocked, true, 4096>(stream, e, x, out, xd, N);
                } else if (N > 320 && N <= 336) {
                    nvl_launch_dp4a<112, blocked, false, 4096>(stream, e, x, out, xd, N);
                } else {
                    nvl_launch_dp4a<64, blocked, true, 4096>(stream, e, x, out, xd, N);
                }
            } else if (N == 256) {
                nvl_launch_dp4a<64, blocked, false, 8192>(stream, e, x, out, xd, N);
            } else if (N <= 288) {
                nvl_launch_dp4a<96, blocked, false, 8192>(stream, e, x, out, xd, N);
            } else if (N <= 320) {
                nvl_launch_dp4a<80, blocked, false, 8192>(stream, e, x, out, xd, N);
            } else if (N <= 336) {
                nvl_launch_dp4a<112, blocked, false, 8192>(stream, e, x, out, xd, N);
            } else {
                nvl_launch_dp4a<128, blocked, false, 8192>(stream, e, x, out, xd, N);
            }
        } else if (N > 400 && N <= 448) {
            if (M == 8192) {
                nvl_launch_dp4a<112, nvl_w8_layout::blocked, false, 8192>(stream, e, x, out, xd, N);
            } else {
                nvl_launch_dp4a<64, nvl_w8_layout::blocked, true>(stream, e, x, out, xd, N);
            }
        } else if (N > 384 && N <= 400) {
            nvl_launch_dp4a<80, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else if (N > 448 && N <= 480) {
            nvl_launch_dp4a<96, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else if (M == 4096 && N > 480 && N <= 512) {
            nvl_launch_dp4a<112, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        } else {
            nvl_launch_dp4a<128, nvl_w8_layout::blocked>(stream, e, x, out, xd, N);
        }
        ++nvl_blocked_calls;
    } else if (K == 2560 && M == 1024 && N >= 128 && N <= 512) {
        if (N > 128 && N <= 224) {
            nvl_launch_mid<1024>(stream, e, x, out, xd, N);
        } else if (N > 320 && N <= 400) {
            nvl_launch_dp4a<80, nvl_w8_layout::linear>(stream, e, x, out, xd, N);
        } else if (N <= 448) {
            nvl_launch_dp4a<64, nvl_w8_layout::linear>(stream, e, x, out, xd, N);
        } else if (N <= 480) {
            nvl_launch_dp4a<96, nvl_w8_layout::linear>(stream, e, x, out, xd, N);
        } else {
            nvl_launch_dp4a<112, nvl_w8_layout::linear>(stream, e, x, out, xd, N);
        }
    } else {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void nvl_w8_gemm(cublasHandle_t handle, cudaStream_t stream, const nvl_w8_entry & e,
                        int8_t * xq, int32_t * tmp, int N, int Np, bool dense = false) {
    const int M = e.M, K = e.K;
    const int alpha = 1, beta = 0;
    // gate/up 的整 128 列交给 cuBLAS。窄尾块直接接在同一 INT32 输出后，不读取补齐行。
    const int rem = N % 128;
    const int tail = dense && K == 2560 && M == 9216 && N > 128 && N <= 512 && rem <= 64 ? rem : 0;
    if (!tail && Np > N) {
        CUDA_CHECK(cudaMemsetAsync(xq + size_t(K) * N, 0, size_t(K) * (Np - N), stream));
    }
    const auto layout = nvl_weight_layout(K, M);
    GGML_ASSERT(layout != nvl_w8_layout::blocked);
    const bool tt = layout == nvl_w8_layout::transposed;
    if (dense) {
        // 权重按 [K][M] 存放，交换操作数后每个 token 的 M 个结果连续。
        GGML_ASSERT(tt);
        const int full = tail ? N - tail : Np;
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, full, K, &alpha,
                                  e.q, CUDA_R_8I, M, xq, CUDA_R_8I, K, &beta, tmp, CUDA_R_32I, M,
                                  CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        if (tail) {
            auto kernel = tail <= 32 ? nvl_dp4a_rescale<32, nvl_w8_layout::transposed, true> :
                          tail <= 48 ? nvl_dp4a_rescale<48, nvl_w8_layout::transposed, true> :
                                       nvl_dp4a_rescale<64, nvl_w8_layout::transposed, true>;
            kernel<<<dim3(1, M/128), 128, 0, stream>>>(e.q, xq + full*K, tmp + full*M, nullptr, nullptr, M, tail, K);
            CUDA_CHECK(cudaGetLastError());
            ++nvl_ffn_tail_calls;
        }
        return;
    }
    nvl_tt_calls += tt;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, tt ? CUBLAS_OP_T : CUBLAS_OP_N, Np, M, K, &alpha,
                              xq, CUDA_R_8I, K, e.q, CUDA_R_8I, tt ? M : K, &beta, tmp, CUDA_R_32I, Np,
                              CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
}

static void nvl_project_a8(ggml_backend_cuda_context & ctx, const nvl_w8_entry & e, int8_t * xq,
                           const float * xd, float * out, int N) {
    const auto stream = ctx.stream();
    const int M = e.M, Np = (N + 3) / 4 * 4;
    if (nvl_try_dp4a(stream, e, xq, out, xd, N)) {
        return;
    }
    ggml_cuda_pool_alloc<int32_t> tmp(ctx.pool(), size_t(M) * Np);
    auto handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    nvl_w8_gemm(handle, stream, e, xq, tmp.get(), N, Np);
    nvl_w8_rescale_transpose<<<dim3((N + 31) / 32, (M + 31) / 32), dim3(32, 8), 0, stream>>>(
        tmp.get(), out, e.d, xd, M, N, Np);
    CUDA_CHECK(cudaGetLastError());
}

static __device__ __forceinline__ int8_t nvl_a8_rn(float v, float inv) {
    return (int8_t) max(-127, min(127, __float2int_rn(v * inv)));
}

// 每个 warp 按原顺序归约一个 128 维头，所有头共用一份 4096 维行尺度。
// 归一化和门控结果仅驻留寄存器，直接写出下一个投影所需的 A8。
template<int threads>
static __global__ void nvl_gdn_norm_gate_quant(const float4 * x, const float4 * z, const float4 * weight,
                                               const float4 * smooth, float eps, char4 * out, float * scales) {
    static_assert(1024 % threads == 0 && threads % 32 == 0);
    const int row = blockIdx.x, t = threadIdx.x;
    const float4 w = weight[t & 31];
    __shared__ float warp_max[threads / 32];
    float4 values[1024 / threads];
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 1024 / threads; ++j) {
        const int k = t + j * threads;
        const int p = row * 1024 + k;
        const float4 v = x[p], g = z[p], s = smooth[k];
        const float sum = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        const float scale = rsqrtf(warp_reduce_sum<32>(sum) / 128.0f + eps);
        const float4 y = make_float4(scale * v.x * w.x * ggml_cuda_op_silu_single(g.x) * s.x,
                                     scale * v.y * w.y * ggml_cuda_op_silu_single(g.y) * s.y,
                                     scale * v.z * w.z * ggml_cuda_op_silu_single(g.z) * s.z,
                                     scale * v.w * w.w * ggml_cuda_op_silu_single(g.w) * s.w);
        values[j] = y;
        a = fmaxf(a, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
    const float inv = nvl_row_inverse(a, warp_max, scales, row);
#pragma unroll
    for (int j = 0; j < 1024 / threads; ++j) {
        const float4 y = values[j];
        out[row * 1024 + t + j * threads] = make_char4(nvl_a8_rn(y.x, inv), nvl_a8_rn(y.y, inv),
                                                       nvl_a8_rn(y.z, inv), nvl_a8_rn(y.w, inv));
    }
}

bool nvl_pascal_gdn_output(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * weight,
                           ggml_tensor * gate, ggml_tensor * out) {
    const auto stream = ctx.stream();
    cudaStreamCaptureStatus cap;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    // 首次校准和打包仍走普通路径，两次投影都可用后才开始写入。
    std::lock_guard<std::mutex> guard(nvl_w8_lock);
    const nvl_w8_entry * weights[2];
    for (int j = 0; j < 2; ++j) {
        const auto * mm = j == 0 ? gate : out;
        const auto * w = mm->src[0];
        const int K = j == 0 ? 2560 : 4096, M = j == 0 ? 4096 : 2560;
        const auto it = nvl_w8_weights.find(w->data);
        if (!w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || !ggml_is_contiguous(w) ||
                w->ne[0] != K || w->ne[1] != M || w->ne[2] != 1 || w->ne[3] != 1 ||
                ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || it == nvl_w8_weights.end() ||
                it->second.owner != w->buffer || !it->second.q || it->second.K != K || it->second.M != M) {
            return false;
        }
        weights[j] = &it->second;
    }

    const int n = gate->ne[1];
    ggml_cuda_pool_alloc<int8_t> a(ctx.pool(), 4096 * GGML_PAD(n, 4));
    ggml_cuda_pool_alloc<float> scales(ctx.pool(), n);
    nvl_reg_quant<2560><<<n, 256, 0, stream>>>((const float *) gate->src[1]->data, a.get(), scales.get(),
                                              2560, weights[0]->inv_s);
    CUDA_CHECK(cudaGetLastError());
    nvl_project_a8(ctx, *weights[0], a.get(), scales.get(), (float *) gate->data, n);

    constexpr int threads = 512;
    nvl_gdn_norm_gate_quant<threads><<<n, threads, 0, stream>>>(
        (const float4 *) norm->src[0]->data, (const float4 *) gate->data, (const float4 *) weight->data,
        (const float4 *) weights[1]->inv_s, ggml_get_op_params_f32(norm, 0), (char4 *) a.get(), scales.get());
    CUDA_CHECK(cudaGetLastError());
    nvl_project_a8(ctx, *weights[1], a.get(), scales.get(), (float *) out->data, n);
    nvl_w8_calls += 2;
    nvl_w8_hits += 2;
    return true;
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
        x->ne[1] < 64 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(out) || x->nb[0] != 4) {
        nvl_w8_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    int K = w->ne[0], M = w->ne[1], N = x->ne[1];
    if (nvl_weight_layout(K, M) == nvl_w8_layout::blocked && reinterpret_cast<uintptr_t>(out->data) % 16 != 0) {
        return false;
    }
    GGML_ASSERT(K % 4 == 0 && M % 4 == 0 && int64_t(K) * 127 * 127 < INT32_MAX);
    auto                    stream = ctx.stream();
    cudaStreamCaptureStatus cap;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        nvl_w8_fallback.fetch_add(1, std::memory_order_relaxed);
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
        nvl_w8_fallback.fetch_add(1, std::memory_order_relaxed);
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
        const auto layout = nvl_weight_layout(K, M);
        ++nvl_layout_weights[static_cast<int>(layout)];
        nvl_w8_quant_rows<<<M, 256, 0, stream>>>(fw.get(), e0.q, e0.d, K, M, K, nullptr, layout);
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
    if (swiglu) {
        ++nvl_swiglu_calls;
        nvl_swiglu_quant<<<N, 256, 0, stream>>>((const float *) x->src[0]->data, (const float *) x->src[1]->data,
                                                e.inv_s, xq.get(), xd.get());
    } else if (K == 2560) {
        nvl_reg_quant<2560><<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), x->nb[1]/4, e.inv_s);
    } else if (K == 9216) {
        nvl_reg_quant<9216><<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), x->nb[1]/4, e.inv_s);
    } else if (K == 4096) {
        nvl_reg_quant<4096><<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), x->nb[1]/4, e.inv_s);
    } else {
        nvl_w8_quant_rows<<<N, 256, 0, stream>>>((const float *) x->data, xq.get(), xd.get(), K, N, x->nb[1] / 4, e.inv_s);
    }
    CUDA_CHECK(cudaGetLastError());
    nvl_project_a8(ctx, e, xq.get(), xd.get(), (float *) out->data, N);
    return true;
}

// 两次 GEMM 保留原来的整数输出布局。合并缩放、转置与 SwiGLU，只写一份浮点激活。
static __global__ void nvl_pair_output(const int32_t * gate, const int32_t * up, const float * gd, const float * ud,
                                       const float * gx, const float * ux, float * out, int n, int ld) {
    __shared__ float tile[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;
#pragma unroll
    for (int j = ty; j < 32; j += 8) {
        const int k = blockIdx.y * 32 + j;
        if (col < n) {
            const float a = float(gate[k * ld + col]) * gd[k] * gx[col];
            const float b = float(up[k * ld + col]) * ud[k] * ux[col];
            tile[j][tx] = ggml_cuda_op_silu_single(a) * b;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = ty; j < 32; j += 8) {
        const int row = blockIdx.x * 32 + j;
        if (row < n) {
            out[row * 9216 + blockIdx.y * 32 + tx] = tile[tx][j];
        }
    }
}

// 9216 个通道，每个线程分三轮各处理四个通道。
static constexpr int nvl_pair_threads = 768;

// 每块同时处理 128 个 token 和 128 个通道。gate、up 各用自己的
// 平滑权重和 A8 输入，保留两路整数累加器，只将逐点乘积交给下投影的整行量化。
template<bool full>
static __global__ __launch_bounds__(512, 1) void nvl_ffn512(
        const int8_t * __restrict__ gate, const int8_t * __restrict__ up,
        const int8_t * __restrict__ inputs,
        const float * __restrict__ gd, const float * __restrict__ ud,
        const float * __restrict__ scales, float4 * __restrict__ out, int cols, int ld) {
    constexpr int K = 2560, M = 9216;
    __shared__ __align__(16) int sw[2][8][260], sx[2][8][260];
    const int t = threadIdx.x, lane = t & 255, side = t >> 8;
    // 最后一个非满块向前覆盖，保持主循环完全向量化，只写未覆盖的列。
    const int m0 = blockIdx.y * 128, first = blockIdx.x * 128;
    const int n0 = full ? first : min(first, cols - 128);
    const int u = t % 2 + 2 * ((t / 32) % 8), v = (t / 2) % 16 + 16 * (t / 256);
    const int8_t * mat = side ? up : gate;
    int4 w, x;
    auto load = [&](int k) {
        const int * src = (const int *) (mat + (k + (lane/32)*4)*M + m0 + 4*(lane%32));
        const int a0 = src[0], a1 = src[M/4], a2 = src[M/2], a3 = src[3*M/4];
        const int lo0 = __byte_perm(a0, a1, 0x5140), hi0 = __byte_perm(a0, a1, 0x7362);
        const int lo1 = __byte_perm(a2, a3, 0x5140), hi1 = __byte_perm(a2, a3, 0x7362);
        w = make_int4(__byte_perm(lo0, lo1, 0x5410), __byte_perm(lo0, lo1, 0x7632),
                      __byte_perm(hi0, hi1, 0x5410), __byte_perm(hi0, hi1, 0x7632));
        x = *(const int4 *) (inputs + (n0 + (full ? 512 : ld)*side + lane/2)*K + k + (lane%2)*16);
    };
    auto stage = [&](int p) {
        *(int4 *) &sw[p][lane/32][128*side + 4*(lane%32)] = w;
        const int col = 128*side + lane/2, q = 4*(lane%2);
        sx[p][q + 0][col] = x.x;
        sx[p][q + 1][col] = x.y;
        sx[p][q + 2][col] = x.z;
        sx[p][q + 3][col] = x.w;
    };
    int acc[2][4][8] = {};
    load(0);
    stage(0);
#pragma unroll 2
    for (int kb = 0; kb < K; kb += 32) {
        const int p = (kb / 32) & 1;
        __syncthreads();
        if (kb + 32 < K) {
            load(kb + 32);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int4 g = *(const int4 *) &sw[p][k][128*b + u*4];
                const int4 h = *(const int4 *) &sw[p][k][128*b + u*4 + 64];
                const int4 a = *(const int4 *) &sx[p][k][128*b + v*4];
                const int ww[] = {g.x, g.y, g.z, g.w, h.x, h.y, h.z, h.w};
                const int aa[] = {a.x, a.y, a.z, a.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[b][j][i] = __dp4a(ww[i], aa[j], acc[b][j][i]);
                    }
                }
            }
        }
        if (kb + 32 < K) {
            stage(p ^ 1);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int m = m0 + u*4 + r*64;
        const float4 g = *(const float4 *) (gd + m), h = *(const float4 *) (ud + m);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + v*4 + j;
            auto mul = [&](int i, float gs, float us) {
                const float a = float(acc[0][j][4*r+i]) * gs * scales[n];
                const float b = float(acc[1][j][4*r+i]) * us * scales[n + (full ? 512 : cols)];
                return ggml_cuda_op_silu_single(a) * b;
            };
            if (full || n >= first) {
                out[(n*M + m)/4] = make_float4(mul(0, g.x, h.x), mul(1, g.y, h.y), mul(2, g.z, h.z), mul(3, g.w, h.w));
            }
        }
    }
}

// 融合路径已完成激活和乘法，gate 指向 FP32 乘积，其余路径使用两份 INT32 投影。
template<bool Fused>
static __global__ void nvl_pair_quant(const int32_t * gate, const int32_t * up, const float * gd, const float * ud,
                                      const float * gx, const float * ux, const float * smooth,
                                      int8_t * out, float * scales) {
    // 9216 个通道分成 3 轮，每线程读取四个相邻通道，最后按原先的整行最大值量化。
    constexpr int width = 9216 / 4;
    constexpr int count = width / nvl_pair_threads;
    static_assert(width % nvl_pair_threads == 0);
    __shared__ float warp_max[nvl_pair_threads / 32];
    const int row = blockIdx.x, t = threadIdx.x;
    float a = 0.0f;
    float4 values[count];
#pragma unroll
    for (int j = 0; j < count; ++j) {
        const int k = t + j*nvl_pair_threads;
        const int pos = row*width + k;
        float4 v;
        if constexpr (Fused) {
            const float4 a4 = ((const float4 *) gate)[pos];
            const float4 s = ((const float4 *) smooth)[k];
            v = make_float4(a4.x*s.x, a4.y*s.y, a4.z*s.z, a4.w*s.w);
        } else {
            const int4 g = ((const int4 *) gate)[pos], u = ((const int4 *) up)[pos];
            const float4 d = ((const float4 *) gd)[k], e = ((const float4 *) ud)[k], s = ((const float4 *) smooth)[k];
            const auto act = [&](int gate_acc, int up_acc, float gi, float ui, float sm) {
                const float x = float(gate_acc) * gi * gx[row];
                const float y = float(up_acc) * ui * ux[row];
                return (ggml_cuda_op_silu_single(x) * y) * sm;
            };
            v = make_float4(act(g.x, u.x, d.x, e.x, s.x), act(g.y, u.y, d.y, e.y, s.y),
                            act(g.z, u.z, d.z, e.z, s.z), act(g.w, u.w, d.w, e.w, s.w));
        }
        values[j] = v;
        a = fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float inv = nvl_row_inverse(a, warp_max, scales, row);
    const auto cvt = [=](float v) { return (int8_t) max(-127, min(127, __float2int_rn(v*inv))); };
#pragma unroll
    for (int j = 0; j < count; ++j) {
        const float4 v = values[j];
        ((char4 *) out)[row*width + t + j*nvl_pair_threads] = make_char4(cvt(v.x), cvt(v.y), cvt(v.z), cvt(v.w));
    }
}

static unsigned long long nvl_pair_down_calls = 0;

// 沿用 float4 的四项平方和及两级 warp 归约。残差必须写回，下一次残差相加还要读取它。
template<bool Quantize>
static __global__ void nvl_add_rms(
        const float4 * lhs, const float4 * rhs, const float4 * weight, float4 * residual, float4 * dst, float eps,
        const float4 * gate_s, const float4 * up_s, char4 * act, float * scales) {
    constexpr int width = 2560 / 4;
    const int t = threadIdx.x, row = blockIdx.x, pos = row * width + t;
    __shared__ float sums[32], maxima[2][32];

    float4 v = {};
    float sum = 0.0f;
    if (t < width) {
        const float4 x = lhs[pos], y = rhs[pos];
        v = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        residual[pos] = v;
        sum += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    sum = block_reduce<block_reduce_method::SUM, 1024>(sum, sums);
    const float rs = rsqrtf(sum / 2560 + eps);
    if (t < width) {
        const float4 w = weight[t];
        v = make_float4((rs*v.x)*w.x, (rs*v.y)*w.y, (rs*v.z)*w.z, (rs*v.w)*w.w);
    }
    if constexpr (!Quantize) {
        if (t < width) {
            dst[pos] = v;
        }
    } else {
        // 两路独立平滑并取行最大值。每路保留 cuBLAS 需要的四行对齐空间。
        const int ld = (gridDim.x + 3) / 4 * 4;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 u = {};
            float mx = 0.0f;
            if (t < width) {
                const float4 w = (j ? up_s : gate_s)[t];
                u = make_float4(v.x*w.x, v.y*w.y, v.z*w.z, v.w*w.w);
                mx = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
            }
            const float d = block_reduce<block_reduce_method::MAX, 1024>(mx, maxima[j]) / 127.0f;
            if (t == 0) {
                scales[j * gridDim.x + row] = d;
            }
            if (t < width) {
                const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                const auto cvt = [=](float a) { return (int8_t) max(-127, min(127, __float2int_rn(a * inv))); };
                act[j * ld * width + pos] = make_char4(cvt(u.x), cvt(u.y), cvt(u.z), cvt(u.w));
            }
        }
    }
}

static std::atomic<unsigned long long> nvl_add_rms_calls{0}, nvl_add_rms_quant_calls{0};

static void nvl_launch_norm(cudaStream_t stream, ggml_tensor * add, ggml_tensor * mul,
                            const nvl_w8_entry ** weights = nullptr, int8_t * act = nullptr, float * scales = nullptr) {
    const float eps = ggml_get_op_params_f32(mul->src[0], 0);
    auto kernel = weights ? nvl_add_rms<true> : nvl_add_rms<false>;
    kernel<<<add->ne[1], 1024, 0, stream>>>(
        (const float4 *) add->src[0]->data, (const float4 *) add->src[1]->data,
        (const float4 *) mul->src[1]->data, (float4 *) add->data, (float4 *) mul->data, eps,
        weights ? (const float4 *) weights[0]->inv_s : nullptr,
        weights ? (const float4 *) weights[1]->inv_s : nullptr, (char4 *) act, scales);
    CUDA_CHECK(cudaGetLastError());
    (weights ? nvl_add_rms_quant_calls : nvl_add_rms_calls).fetch_add(1, std::memory_order_relaxed);
}

void nvl_pascal_norm(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * mul) {
    nvl_launch_norm(ctx.stream(), add, mul);
}

bool nvl_pascal_pair_glu(ggml_backend_cuda_context & ctx, ggml_tensor * glu, ggml_tensor * down, ggml_tensor * add) {
    const auto * x = glu->src[0]->src[1];
    if (ctx.device != 0 || ggml_cuda_info().devices[ctx.device].cc != 610 ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
        x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != 2560 || x->ne[1] < 64 ||
        x->ne[1] > 512 || x->ne[2] != 1 || x->ne[3] != 1 || glu->ne[0] != 9216 || glu->ne[1] != x->ne[1]) {
        return false;
    }
    const auto stream = ctx.stream();
    cudaStreamCaptureStatus cap;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }

    // 必须先确认两份 SQ 权重均已就绪。校准和首次打包仍走原路径。
    std::lock_guard<std::mutex> guard(nvl_w8_lock);
    if (down && (down->src[1] != glu || !ggml_are_same_shape(down, x) ||
                 reinterpret_cast<uintptr_t>(down->data) % 16 != 0)) {
        return false;
    }
    const nvl_w8_entry * weights[3];
    for (int j = 0; j < (down ? 3 : 2); ++j) {
        const auto * mm = j == 2 ? down : glu->src[j];
        const int K = j == 2 ? 9216 : 2560, M = j == 2 ? 2560 : 9216;
        const auto * w  = mm->src[0];
        const auto   it = nvl_w8_weights.find(w->data);
        if (!w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || !ggml_is_contiguous(w) ||
            w->ne[0] != K || w->ne[1] != M || w->ne[2] != 1 || w->ne[3] != 1 ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || !ggml_are_same_shape(mm, j == 2 ? x : glu) ||
            ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || it == nvl_w8_weights.end() ||
            it->second.owner != w->buffer || !it->second.q || it->second.K != K || it->second.M != M) {
            return false;
        }
        weights[j] = &it->second;
    }
    const int n = x->ne[1], ld = (n + 3) / 4 * 4;
    ggml_cuda_pool_alloc<int8_t>  a(ctx.pool(), ld * (down ? 9216 : 2560));
    ggml_cuda_pool_alloc<float>   scales(ctx.pool(), (down ? 3 : 2) * n);
    // 仅残差融合路径有两份独立的输入。融合 gate/up 时只需一份乘积缓冲。
    const bool full = add && down && n == 512;
    const bool wide = add && down && n > 352 && n <= 384;
    ggml_cuda_pool_alloc<int32_t> acc(ctx.pool(), (full || wide ? 1 : 2) * ld * 9216);
    auto handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    // down 存在时，临时 A8 缓冲区有 9216 列，足够放两份各 2560 列的输入。
    if (add) {
        GGML_ASSERT(down);
        nvl_launch_norm(stream, add, glu->src[0]->src[1], weights, a.get(), scales.get());
    }
    // 第二路输入从 ld 行开始，尺度从实际 n 行开始。
    if (full) {
        nvl_ffn512<true><<<dim3(4, 72), 512, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get(), weights[0]->d, weights[1]->d, scales.get(), (float4 *) acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (wide) {
        nvl_ffn512<false><<<dim3(3, 72), 512, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get(), weights[0]->d, weights[1]->d, scales.get(), (float4 *) acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (add && n <= 112) {
        auto pair = n <= 80 ? nvl_dual_gate<80> : n <= 96 ? nvl_dual_gate<96> : nvl_dual_gate<112>;
        pair<<<dim3(1, 72, 2), 256, 0, stream>>>(weights[0]->q, weights[1]->q, a.get(), acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (add && n > 128 && n <= 176) {
        auto kernel = n <= 144 ? nvl_narrow_gate<144> : n <= 160 ? nvl_narrow_gate<160> : nvl_narrow_gate<176>;
        kernel<<<dim3(1, n <= 160 ? 96 : 144, 2), 256, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get(), acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (add && ((n > 176 && n <= 192) || (n > 256 && n <= 288))) {
        nvl_dual_gate<96><<<dim3((n + 95) / 96, 72, 2), 256, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get(), acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (add && ((n > 208 && n <= 224) || (n > 288 && n <= 336) || (n > 384 && n <= 448))) {
        // 每块复用一份权重，避开补到下一个 128 边界以及单独启动余列内核。
        nvl_dual_gate<112><<<dim3((n + 111) / 112, 72, 2), 256, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get(), acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (add && n > 336 && n <= 352) {
        nvl_narrow_gate<176><<<dim3(2, 144, 2), 256, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get(), acc.get(), n, ld);
        CUDA_CHECK(cudaGetLastError());
    } else if (add && n > 192 && n <= 208) {
        // 前 128 列沿用 cuBLAS，余下 65–80 列合并发射，输出仍按完整 ld 分隔。
        for (int j = 0; j < 2; ++j) {
            nvl_w8_gemm(handle, stream, *weights[j], a.get() + j * ld * 2560,
                        acc.get() + j * ld * 9216, 128, 128, true);
        }
        nvl_dual_gate<80><<<dim3(1, 72, 2), 256, 0, stream>>>(
            weights[0]->q, weights[1]->q, a.get() + 128 * 2560, acc.get() + 128 * 9216, n - 128, ld);
        CUDA_CHECK(cudaGetLastError());
    } else {
        for (int j = 0; j < 2; ++j) {
            if (!add) {
                nvl_reg_quant<2560><<<n, 256, 0, stream>>>((const float *) x->data, a.get(), scales.get() + j * n,
                                                          2560, weights[j]->inv_s);
                CUDA_CHECK(cudaGetLastError());
            }
            int8_t * src = a.get() + (add ? j * ld * 2560 : 0);
            nvl_w8_gemm(handle, stream, *weights[j], src, acc.get() + j * ld * 9216, n, ld, down != nullptr);
        }
    }
    if (down) {
        auto * xd = scales.get() + 2*n;
        auto * dst = (float *) down->data;
        const auto & w = *weights[2];
        if (full || wide) {
            nvl_pair_quant<true><<<n, nvl_pair_threads, 0, stream>>>(
                acc.get(), nullptr, nullptr, nullptr, nullptr, nullptr, w.inv_s, a.get(), xd);
        } else {
            nvl_pair_quant<false><<<n, nvl_pair_threads, 0, stream>>>(
                acc.get(), acc.get() + ld * 9216, weights[0]->d, weights[1]->d,
                scales.get(), scales.get() + n, w.inv_s, a.get(), xd);
        }
        CUDA_CHECK(cudaGetLastError());
        nvl_launch_output<9216>(stream, w, a.get(), dst, xd, n);
        ++nvl_pair_down_calls;
    } else {
        nvl_pair_output<<<dim3((n + 31) / 32, 9216 / 32), dim3(32, 8), 0, stream>>>(
            acc.get(), acc.get() + ld * 9216, weights[0]->d, weights[1]->d, scales.get(), scales.get() + n,
            (float *) glu->data, n, ld);
    }
    CUDA_CHECK(cudaGetLastError());
    nvl_w8_calls += down ? 3 : 2;
    nvl_w8_hits  += down ? 3 : 2;
    ++nvl_pair_calls;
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
    fprintf(stderr, "NVL_W8_LAYOUT linear=%llu blocked=%llu transposed=%llu blocked_dp=%llu transposed_dp=%llu tt=%llu\n",
            nvl_layout_weights[0], nvl_layout_weights[1], nvl_layout_weights[2], nvl_blocked_calls,
            nvl_transposed_calls, nvl_tt_calls);
    fprintf(stderr, "NVL_TUNE_EXTRA n64=%llu ffn_tail=%llu\n", nvl_dp64_calls, nvl_ffn_tail_calls);
    fprintf(stderr, "NVL_TUNE n80=%llu\n", nvl_dp80_calls);
    fprintf(stderr, "NVL_COMPACT calls=%llu\n", nvl_compact_calls);
    fprintf(stderr, "NVL_DP4A n96=%llu n112=%llu\n", nvl_dp96_calls, nvl_dp112_calls);
    fprintf(stderr, "NVL_NORM calls=%llu quant=%llu\n", nvl_add_rms_calls.load(), nvl_add_rms_quant_calls.load());
    fprintf(stderr, "NVL_PAIR_DOWN calls=%llu\n", nvl_pair_down_calls);
    fprintf(stderr, "NVL_PAIR_GLU calls=%llu\n", nvl_pair_calls);
    fprintf(stderr, "NVL_SWIGLU_QUANT calls=%llu\n", nvl_swiglu_calls);
    fprintf(stderr, "NVL_W8A8_VIEW {\"calls\":%llu,\"hits\":%llu,\"weights\":%llu,\"bytes\":%llu,\"fallback\":%llu}\n",
            nvl_w8_calls, nvl_w8_hits, nvl_sq_captures, nvl_w8_bytes, nvl_w8_fallback.load(std::memory_order_relaxed));
}
