#pragma once

#include "common.h"

#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <new>
#include <utility>
#include <vector>

struct llama_device_snapshot;

// H2O 的注意力 KV 与循环状态必须在同一位置恢复。每个 slot 独占，
// 在调度线程同步读写，不向其他上下文暴露序列化状态。
struct server_decision_cache {
    static constexpr int32_t max_tokens = 8192;
    static constexpr int32_t min_single_tokens = 1024;
    static constexpr size_t max_heads = 4;
    static constexpr size_t max_bytes = 320u * 1024 * 1024;
    using cuts = std::vector<int32_t>;

    // 按题计量。已提交的计算只在已有同步点结算，不能把排队或保存快照的时间记作前向计算。
    struct meter {
        int64_t pending_since = 0;
        int64_t computed_us   = 0;
        int64_t avoided_us    = 0;
        int64_t overhead_us   = 0;
        int32_t covered       = 0;
        bool    known         = true;

        void discard_prefix() {
            // 恢复失败后从头执行。保留已经付出的缓存开销，丢弃旧前缀的抵扣。
            pending_since = computed_us = avoided_us = 0;
            covered = 0;
            known = true;
        }

        void begin(int64_t start) {
            if (!pending_since) {
                pending_since = start;
            }
        }

        int64_t checkpoint(int64_t ready) {
            if (pending_since) {
                computed_us += ready - pending_since;
                pending_since = 0;
            }
            return known ? computed_us + avoided_us : -1;
        }

        void restored(int32_t tokens, int64_t prefix_us, int32_t kept = 0) {
            // 深头可能覆盖刚算出的浅头。用累计前缀成本扣除已算部分，不能相加。
            // 已重算到 kept 时，本次仅新增 [kept, tokens) 的复用量。
            covered = kept ? covered + tokens - kept : tokens;
            known = prefix_us > 0;
            avoided_us = known ? prefix_us - computed_us : 0;
        }
    };

    struct head {
        int64_t prefix_us = -1;
        int32_t origin = -1;
        size_t state_bytes = 0;
        llama_tokens tokens;
        cuts ends;
        common_state_data data;
        std::shared_ptr<llama_device_snapshot> recurrent;
        std::shared_ptr<llama_device_snapshot> kv;
        size_t kv_bytes = 0;
        size_t host_bytes = 0;
        bool live_only = false; // 仅引用已有循环检查点，不拥有 K/V
    };

    std::list<head> heads; // 最近使用的排在最前

    size_t kv_remaining(size_t left) const {
        for (const auto & h : heads) {
            left -= std::min(left, h.kv_bytes);
        }
        return left;
    }

    // 多槽、多主检查点沿用原有预算。
    size_t kv_available(int checkpoints) const {
        return kv_remaining(size_t(std::max(0, 3 - checkpoints)) * 48 * 1024 * 1024);
    }

    // 单卡单槽按空闲显存逐头申请。上限只针对独立 KV，循环状态、活跃 KV、
    // 主检查点和分叉仍按原路径分配。被淘汰头已经摘链，原缓冲可重用或先释放。
    size_t kv_available_single(size_t total, size_t free_bytes, size_t recycled) const {
        constexpr size_t mib = 1024 * 1024;
        constexpr size_t reserve = 128 * mib;
        if (free_bytes == 0 || free_bytes > total) {
            return 0;
        }
        // P4 开启 ECC 后可见容量约 7.5 GiB。仅将超过该容量的部分用于扩大池子。
        // 总量封顶避免首个长头在其他循环状态尚未分配时提前耗尽余量。
        const size_t extra = total - std::min(total, size_t(7680 * mib));
        const size_t limit = 160 * mib + std::min(extra, size_t(352 * mib));
        const size_t usable = std::min(free_bytes, limit + reserve) + std::min(recycled, limit);
        return usable > reserve ? std::min(kv_remaining(limit), usable - reserve) : 0;
    }

    // 即使清空模板也不能突破 KV 池上限，仍需回退主机时保留模板。
    bool templates_can_fit_kv(size_t total, size_t available, size_t recycled, size_t reclaimable, size_t need) const {
        return available > 0 && available <= total &&
               need > kv_available_single(total, available, recycled) &&
               need <= kv_available_single(total, available + std::min(reclaimable, total - available), recycled);
    }

    // 正文相同还需确认上次的计算块末相同，才可沿用活跃序列上的 KV。
    static int32_t live_prefix(const cuts & previous, const cuts & current, int32_t common) {
        int32_t limit = 0;
        for (size_t i = 0; i < std::min(previous.size(), current.size()); ++i) {
            if (previous[i] != current[i] || current[i] > common) {
                break;
            }
            limit = current[i];
        }
        return limit;
    }

    // 以原来的检查点为起点。即使 token 相同，[40, 72] 与 [112] 也不能互换。
    static void extend(cuts & ends, int32_t end) {
        int32_t pos = ends.empty() ? 0 : ends.back();
        while (pos < end) {
            pos = std::min(pos + 512, end);
            ends.push_back(pos);
        }
    }

    // 完整的 512 块由执行器自然切分。恢复失败后仍须在每个历史短块末停下。
    static int32_t next_split(const cuts & ends, int32_t pos, int32_t target) {
        for (auto it = std::upper_bound(ends.begin(), ends.end(), pos); it != ends.end() && *it < target; ++it) {
            if (*it - pos != 512) {
                return *it;
            }
            pos = *it;
        }
        return target;
    }

    // 固定主检查点与整组题目无关的历史只在相同的物理块末相交。
    static int32_t group_target(int32_t shared) {
        return shared / 8 * 8;
    }

    static bool compatible(int32_t kept, int32_t target, const cuts & saved) {
        if (kept <= 0 || kept > target || saved.empty() || saved.back() != kept) {
            return false;
        }
        int32_t pos = 0;
        for (int32_t next : saved) {
            if (pos == target || next != std::min(pos + 512, target)) {
                return false;
            }
            pos = next;
        }
        return true;
    }

    // 更深的临时分叉只能落在主检查点之后的自然块末，不额外切短尾块。
    static int32_t branch_end(int32_t target, int32_t common) {
        const int32_t limit = std::min(common, max_tokens);
        if (target <= 0 || limit < target + 512) {
            return 0;
        }
        const int32_t pos = target + (limit - target) / 512 * 512;
        return pos >= 1024 ? pos : 0;
    }

    static bool pin_short(int32_t target, int32_t n, int32_t shared, int32_t displaced) {
        return shared == 0 && n < min_single_tokens && target > 0 && target < 512 && target < n && displaced > target;
    }

    static int32_t capture(int32_t target, int32_t n, int32_t shared) {
        // 单题只有潜在的未来读者。多题已经知道共享范围，仍按原来的完整块末保存。
        if (shared == 0 && n < min_single_tokens) {
            return 0;
        }
        const int32_t limit = std::min({n - 1, max_tokens, shared > 0 ? shared : max_tokens});
        return limit >= target + 512 ? target + (limit - target) / 512 * 512 : 0;
    }

    // 只缓存短单问原本就要生成的主检查点，保留末尾读出。短模板不进入长头 LRU。
    static int32_t template_target(int32_t target, int32_t n, int32_t kept, const cuts & ends) {
        if (target >= n || n >= min_single_tokens || ends.empty()) {
            return 0;
        }
        if (target == 40 && kept == 0 && ends[0] == 40) {
            return 40;
        }
        // 只复用实际恢复过 40 再补 8 的路径。直接算 48 的状态不可互换。
        if (target == 48 && kept == 40 && ends.size() >= 2 && ends[0] == 40 && ends[1] == 48) {
            return 48;
        }
        return 0;
    }

    struct template_entry {
        llama_tokens tokens;
        std::shared_ptr<llama_device_snapshot> recurrent;
        std::shared_ptr<llama_device_snapshot> kv;
        int64_t prefix_us = -1;

        bool matches(const llama_tokens & input, int32_t n) const {
            return kv && recurrent && n > 0 && tokens.size() == size_t(n) && tokens.size() < input.size() &&
                   std::equal(tokens.begin(), tokens.end(), input.begin());
        }
    };

    template_entry short40;
    template_entry short48;

    template_entry & template_at(int32_t n) {
        GGML_ASSERT(n == 40 || n == 48);
        return n == 40 ? short40 : short48;
    }

    // 长前缀按 LRU 替换。短前缀只能占用空位或另一个短前缀的位置。
    auto victim(int32_t n) {
        auto it = heads.end();
        while (it != heads.begin()) {
            --it;
            if (n >= 512 || it->tokens.size() < 512) {
                return it;
            }
        }
        return heads.end();
    }

    bool can_admit(int32_t n) {
        return heads.size() < max_heads || victim(n) != heads.end();
    }

    // 只接受已完成的原始块末，最后一个 token 始终交给本题读出。
    auto find(const llama_tokens & input, const cuts & ends, int32_t kept, int32_t live_limit = 0) {
        auto best = heads.end();
        for (auto it = heads.begin(); it != heads.end(); ++it) {
            const int32_t n = (int32_t) it->tokens.size();
            if (n <= kept || n >= (int32_t) input.size() || (it->live_only && n > live_limit) ||
                    it->ends.size() > ends.size() || !std::equal(it->ends.begin(), it->ends.end(), ends.begin()) ||
                    !std::equal(it->tokens.begin(), it->tokens.end(), input.begin())) {
                continue;
            }
            best = it;
            kept = n;
        }
        return best;
    }

    // 短单题发生回退时只借用已经算好的 GDN 状态。长分支被覆盖后必须重新计算。
    bool pin(const llama_tokens & input, const cuts & ends, int32_t n,
             const std::shared_ptr<llama_device_snapshot> & state, int64_t prefix_us = -1) {
        if (!state || n <= 0 || n >= 512 || n >= (int32_t) input.size() || ends.size() != 1 || ends.front() != n) {
            return false;
        }
        auto it = find(input, ends, 0, n);
        if (it != heads.end()) {
            heads.splice(heads.begin(), heads, it);
            return true;
        }
        return insert(input, ends, n, [&](head & h) {
            h = {};
            h.recurrent = state;
            h.prefix_us = prefix_us;
            h.live_only = true;
            return true;
        });
    }

    template<class Write>
    bool save(const llama_tokens & input, const cuts & ends, int32_t n, size_t bytes, Write write) {
        if (n <= 0 || n > max_tokens || n >= (int32_t) input.size() || bytes == 0 || bytes > max_bytes ||
                !std::binary_search(ends.begin(), ends.end(), n)) {
            return false;
        }
        return insert(input, ends, n, [&](head & h) {
            if (h.live_only) {
                h = {};
            }
            if (h.data.capacity() < bytes) {
                common_state_data().swap(h.data);
            }
            h.data.resize(bytes);
            return write(h) == bytes;
        });
    }

private:
    template<class Init>
    bool insert(const llama_tokens & input, const cuts & ends, int32_t n, Init init) {
        // 先释放或复用最老的缓冲区，整个过程中最多四份大块内存。
        head h;
        if (heads.size() == max_heads) {
            auto it = victim(n);
            if (it == heads.end()) {
                return false;
            }
            h = std::move(*it);
            heads.erase(it);
        }
        try {
            // 淘汰后可复用显存，但不能继承旧题面的目录位置。
            h.origin = -1;
            h.state_bytes = 0;
            if (!init(h)) {
                return false;
            }
            h.tokens.assign(input.begin(), input.begin() + n);
            h.ends.assign(ends.begin(), std::upper_bound(ends.begin(), ends.end(), n));
            heads.push_front(std::move(h));
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }
};
