#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"

#include <cstdint>
#ifdef NVL_PASCAL_H2O
#include <atomic>
#include "unary.cuh"
#endif

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

#ifdef NVL_PASCAL_H2O
// H2O 的 32 个 V 头共享 16 个 Q/K 头。每次读取的 Q、K 向量复用于四列独立递推。
// 只用于已重排的单序列预填充，不接管回放或多状态快照。
static __global__ __launch_bounds__(128, 2) void nvl_gated_delta_net_x4(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * initial, float * dst, float * state, int n, int sv1, int sv2, float scale) {
    // 每组 8 个线程沿用原来的 16 项乘加顺序和归约树。每个 warp 同时处理 4 组四列。
    const int h = blockIdx.x, lane = threadIdx.x % 8;
    const int col = (blockIdx.z * 4 + threadIdx.y) * 16 + threadIdx.x / 8;
    float s[4][16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[j][r] = initial[(h * 128 + col + 4 * j) * 128 + r * 8 + lane];
        }
    }
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const int off = (t * 16 + h % 16) * 32 + lane;
        float kv[16], qv[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 a = __ldg((const float4 *) k + off + 8 * i);
            const float4 b = __ldg((const float4 *) q + off + 8 * i);
            kv[4 * i + 0] = a.x;
            kv[4 * i + 1] = a.y;
            kv[4 * i + 2] = a.z;
            kv[4 * i + 3] = a.w;
            qv[4 * i + 0] = b.x;
            qv[4 * i + 1] = b.y;
            qv[4 * i + 2] = b.z;
            qv[4 * i + 3] = b.w;
        }
        const float decay = g[t * 32 + h], b = beta[t * 32 + h];
        float partial[4] = {};
#pragma unroll
        for (int r = 0; r < 16; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                partial[j] += s[j][r] * kv[r];
            }
        }
        float delta[4], out[4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            delta[j] = (v[t * sv2 + h * sv1 + col + 4 * j] - decay * warp_reduce_sum<8>(partial[j])) * b;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j][r] = decay * s[j][r] + kv[r] * delta[j];
                out[j] += s[j][r] * qv[r];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y = warp_reduce_sum<8, true>(out[j]);
            if (lane == 0) {
                dst[(t * 32 + h) * 128 + col + 4 * j] = y * scale;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            state[(h * 128 + col + 4 * j) * 128 + r * 8 + lane] = s[j][r];
        }
    }
}

// 计数器跨 CUDA 上下文共享，不参与内核间同步。
// 单槽 H2O，输入按 token 连续。128 线程各算一个通道，连续处理四个 token。
// 仅首块读取并更新三步卷积历史，后续块只读本轮投影。
static __global__ void nvl_conv_prepare(
        const float * __restrict__ x, const float * __restrict__ w, float * history,
        float * __restrict__ qkv, float * gn, float * bn, int n, ggml_cuda_gated_delta_net_prologue p) {
    constexpr int C = 8192;
    const int h = blockIdx.x, tid = threadIdx.x, start = blockIdx.y*4;
    if (h == 64) {
        const int t = start + tid/32, head = tid%32;
        if (t < n) {
            const int64_t off = t*p.sb2 + head*p.sb1;
            const float b = p.beta[off];
            bn[t*32 + head] = 1.0f/(1.0f + expf(-b));
            const float al = p.alpha[off] + p.dt[head];
            gn[t*32 + head] = expf(((al > 20.0f) ? al : log1pf(expf(al))) * p.a[head]);
        }
        return;
    }
    const int ch = h*128 + tid;
    const float4 wc = ((const float4 *)w)[ch];
    float a = start ? x[(start-3)*C+ch] : history[3*ch];
    float b = start ? x[(start-2)*C+ch] : history[3*ch+1];
    float c = start ? x[(start-1)*C+ch] : history[3*ch+2];
    __shared__ __align__(16) float buf[4][128];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = start+j;
        if (t < n) {
            float d = x[t*C+ch], sum = 0.0f;
            sum += a*wc.x;
            sum += b*wc.y;
            sum += c*wc.z;
            sum += d*wc.w;
            float val = ggml_cuda_op_silu_single(sum + 0.0f);
            if (h < 32) {
                buf[j][tid] = val;
            } else {
                qkv[(n+t)*4096 + ch-4096] = val;
            }
            a = b;
            b = c;
            c = d;
        }
    }
    if (start == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            history[3*ch+j] = x[(n-3+j)*C+ch];
        }
    }
    if (h >= 32) {
        return;
    }
    __syncthreads();
    const int warp = tid/32, lane = tid%32, t = start+warp;
    if (t < n) {
        const float * row = buf[warp];
        const float scale = gdn_rms_norm_scale(row, lane, p.eps);
        const int base = ((h/16*n+t)*16+h%16)*128;
        const int r = (lane/8)*32+lane%8;
        const auto norm = [&](int k) { return (scale*row[r+8*k])*p.qk_scale; };
        ((float4 *)(qkv+base))[lane] = make_float4(norm(0),norm(1),norm(2),norm(3));
    }
}

static std::atomic<unsigned long long> nvl_conv_prep_calls{0};

static std::atomic<unsigned long long> nvl_gdn_x4_calls{0};
static std::atomic<unsigned long long> nvl_gdn_prepared_calls{0};
static std::atomic<unsigned long long> nvl_gdn_prepared_tokens{0};

static __global__ void nvl_gdn_prepare_once(bool pre_exp, const float *   q,
                                            const float *   k,
                                            const float *   alpha,
                                            const float *   beta,
                                            float *         qn,
                                            float *         kn,
                                            float *         gn,
                                            float *         bn,
                                            int             H,
                                            int             HQ,
                                            int64_t         sq1,
                                            int64_t         sq2,
                                            int64_t         sb1,
                                            int64_t         sb2,
                                            gdn_replay_args rep) {
    int h = blockIdx.x * 4 + threadIdx.y, t = blockIdx.y, lane = threadIdx.x;
    if (h >= H) {
        return;
    }
    if (h < HQ) {
        const float * qr = q + h * sq1 + t * sq2;
        const float * kr = k + h * sq1 + t * sq2;
        float         qs = gdn_rms_norm_scale(qr, lane, rep.eps), ks = gdn_rms_norm_scale(kr, lane, rep.eps);
        float4        qv = ((const float4 *) qr)[lane], kv = ((const float4 *) kr)[lane];
        qv.x = qs * qv.x;
        qv.x *= rep.qk_scale;
        qv.y = qs * qv.y;
        qv.y *= rep.qk_scale;
        qv.z = qs * qv.z;
        qv.z *= rep.qk_scale;
        qv.w = qs * qv.w;
        qv.w *= rep.qk_scale;
        kv.x = ks * kv.x;
        kv.x *= rep.qk_scale;
        kv.y = ks * kv.y;
        kv.y *= rep.qk_scale;
        kv.z = ks * kv.z;
        kv.z *= rep.qk_scale;
        kv.w = ks * kv.w;
        kv.w *= rep.qk_scale;
        // 四列递推每 8 个线程组成一组。把每 32 行转成 [8 个线程][4 个值]，
        // 使线程 l 用一次 float4 读到原始行 l、l+8、l+16、l+24。
        const int base = (t * HQ + h) * 128;
        const float q_values[] = { qv.x, qv.y, qv.z, qv.w };
        const float k_values[] = { kv.x, kv.y, kv.z, kv.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = 4 * lane + j;
            const int pos = base + (row / 32) * 32 + (row % 8) * 4 + (row / 8) % 4;
            qn[pos] = q_values[j];
            kn[pos] = k_values[j];
        }
    }
    if (lane == 0) {
        float b       = beta[t * sb2 + h * sb1];
        bn[t * H + h] = 1.0f / (1.0f + expf(-b));
        float al      = alpha[t * sb2 + h * sb1] + rep.dt[h];
        const float decay = ((al > 20.0f) ? al : log1pf(expf(al))) * rep.a[h];
        // 四列内核只读衰减因子。普通路径继续读取对数值。
        gn[t * H + h] = pre_exp ? expf(decay) : decay;
    }
}

__attribute__((destructor)) static void nvl_gdn_prep_report() {
    fprintf(stderr, "NVL_CONV_PREP calls=%llu\n", nvl_conv_prep_calls.load());
    const auto calls = nvl_gdn_prepared_calls.load(std::memory_order_relaxed);
    const auto tokens = nvl_gdn_prepared_tokens.load(std::memory_order_relaxed);
    const auto x4 = nvl_gdn_x4_calls.load(std::memory_order_relaxed);
    fprintf(stderr, "NVL_GDN_PREP {\"calls\":%llu,\"tokens\":%llu,\"cols_per_warp\":%d,\"x4_calls\":%llu}\n",
            calls, tokens, x4 == 0 ? 4 : (x4 == calls ? 16 : 0), x4);
}
#endif

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false, bool packed = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#ifdef NVL_PASCAL_H2O
        if constexpr (packed) {
            static_assert(S_v == 128 && lanes_per_col == 8 && !replay && !prologue && !KDA && !keep_rs_t);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = j * lanes_per_col + lane_in_col;
                const float4 kr = __ldg(reinterpret_cast<const float4 *>(k_t) + idx);
                const float4 qr = __ldg(reinterpret_cast<const float4 *>(q_t) + idx);
                k_reg[4*j + 0] = kr.x;
                k_reg[4*j + 1] = kr.y;
                k_reg[4*j + 2] = kr.z;
                k_reg[4*j + 3] = kr.w;
                q_reg[4*j + 0] = qr.x;
                q_reg[4*j + 1] = qr.y;
                q_reg[4*j + 2] = qr.z;
                q_reg[4*j + 3] = qr.w;
            }
        } else
#endif
        {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
#ifdef NVL_PASCAL_H2O
                if constexpr (!prologue && !replay) {
                    k_reg[r] = __ldg(k_t + i);
                    q_reg[r] = __ldg(q_t + i);
                    continue;
                }
#endif
                k_reg[r] = k_t[i];
                q_reg[r] = q_t[i];
            }
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false, bool packed = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay, gdn_cols_per_warp, false, packed>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const float * q_d = pro ? pro->q     : (const float *) src_q->data;
    const float * k_d = pro ? pro->k     : (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(float);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(float);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
#ifdef NVL_PASCAL_H2O
        if (ggml_cuda_info().devices[ctx.device].cc == 610 && !src_pend && !keep_rs && S_v == 128 && n_seqs == 1 && neq3 == 1 &&
            n_tokens >= 32) {
            if (pro->packed_qkv) {
                GGML_ASSERT(H == 32 && neqk1 == 16 && n_tokens <= 512 && sv1 == 128 && sv2 == 8192);
                ggml_cuda_pool_alloc<float> gn(ctx.pool(), H*n_tokens), bn(ctx.pool(), H*n_tokens);
                float * tmp = pro->packed_qkv;
                nvl_conv_prepare<<<dim3(65, (n_tokens+3)/4), 128, 0, stream>>>(
                    pro->conv_x, pro->conv_w, pro->conv_history, tmp, gn.get(), bn.get(), n_tokens, *pro);
                CUDA_CHECK(cudaGetLastError());
                nvl_gated_delta_net_x4<<<dim3(32, 1, 2), dim3(32, 4), 0, stream>>>(
                    tmp, tmp+2048*n_tokens, tmp+4096*n_tokens, gn.get(), bn.get(), s_d, dst_d,
                    state_d, n_tokens, 128, 4096, scale);
                CUDA_CHECK(cudaGetLastError());
                nvl_conv_prep_calls.fetch_add(1, std::memory_order_relaxed);
                nvl_gdn_prepared_calls.fetch_add(1, std::memory_order_relaxed);
                nvl_gdn_prepared_tokens.fetch_add(n_tokens, std::memory_order_relaxed);
                nvl_gdn_x4_calls.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            ggml_cuda_pool_alloc<float> qn(ctx.pool(), 128 * neqk1 * n_tokens), kn(ctx.pool(), 128 * neqk1 * n_tokens),
                gn(ctx.pool(), H * n_tokens), bn(ctx.pool(), H * n_tokens);
            const bool x4 = H == 32 && neqk1 == 16 && n_tokens <= 512 && sv1 == 128 && (sv2 == 4096 || sv2 == 8192);
            nvl_gdn_prepare_once<<<dim3((H + 3) / 4, n_tokens), dim3(32, 4), 0, stream>>>(
                x4, q_d, k_d, g_d, b_d, qn.get(), kn.get(), gn.get(), bn.get(), H, neqk1, sq1, sq2, sb1, sb2, rep);
            CUDA_CHECK(cudaGetLastError());
            nvl_gdn_prepared_calls.fetch_add(1, std::memory_order_relaxed);
            nvl_gdn_prepared_tokens.fetch_add(n_tokens, std::memory_order_relaxed);
            if (x4) {
                nvl_gated_delta_net_x4<<<dim3(32, 1, 2), dim3(32, 4), 0, stream>>>(
                    qn.get(), kn.get(), v_d, gn.get(), bn.get(), s_d, dst_d, state_d, n_tokens, sv1, sv2, scale);
                CUDA_CHECK(cudaGetLastError());
                nvl_gdn_x4_calls.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            launch_gated_delta_net<false, false, false, true>(qn.get(), kn.get(), v_d, gn.get(), bn.get(), s_d, dst_d, state_d, S_v,
                                                        H, n_tokens, n_seqs, 128, 128 * neqk1, 128 * neqk1 * n_tokens, sv1, sv2,
                                                        sv3, 1, H, H * n_tokens, neqk1, rq3, scale, state_slot_stride, K, rep,
                                                        stream, false);
            return;
        }
#endif
        if (src_pend) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
