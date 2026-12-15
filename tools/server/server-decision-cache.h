#pragma once

#include "common.h"

#include <algorithm>
#include <cstdint>
#include <list>
#include <new>
#include <utility>
#include <vector>

// H2O 的注意力 KV 与循环状态必须在同一位置恢复。每个 slot 独占，
// 在调度线程同步读写，不向其他上下文暴露序列化状态。
struct server_decision_cache {
    static constexpr int32_t max_tokens = 8192;
    static constexpr size_t max_heads = 4;
    static constexpr size_t max_bytes = 320u * 1024 * 1024;
    using cuts = std::vector<int32_t>;

    struct head {
        llama_tokens tokens;
        cuts ends;
        common_state_data data;
    };

    std::list<head> heads; // 最近使用的排在最前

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

    static int32_t capture(int32_t target, int32_t n, int32_t shared, int32_t displaced = 0) {
        const int32_t limit = std::min({n - 1, max_tokens, shared > 0 ? shared : max_tokens});
        if (limit >= target + 512) {
            return target + (limit - target) / 512 * 512;
        }
        // 单题从更深的检查点退回时，保留已证实发生分叉的短公共前缀。
        return shared == 0 && target > 0 && target < 512 && target <= limit && displaced > target ? target : 0;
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
    auto find(const llama_tokens & input, const cuts & ends, int32_t kept) {
        auto best = heads.end();
        for (auto it = heads.begin(); it != heads.end(); ++it) {
            const int32_t n = (int32_t) it->tokens.size();
            if (n <= kept || n >= (int32_t) input.size() ||
                    it->ends.size() > ends.size() || !std::equal(it->ends.begin(), it->ends.end(), ends.begin()) ||
                    !std::equal(it->tokens.begin(), it->tokens.end(), input.begin())) {
                continue;
            }
            best = it;
            kept = n;
        }
        return best;
    }

    template<class Write>
    bool save(const llama_tokens & input, const cuts & ends, int32_t n, size_t bytes, Write write) {
        if (n <= 0 || n > max_tokens || n >= (int32_t) input.size() || bytes == 0 || bytes > max_bytes ||
                !std::binary_search(ends.begin(), ends.end(), n)) {
            return false;
        }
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
            h.tokens.assign(input.begin(), input.begin() + n);
            h.ends.assign(ends.begin(), std::upper_bound(ends.begin(), ends.end(), n));
            if (h.data.capacity() < bytes) {
                common_state_data().swap(h.data);
            }
            h.data.resize(bytes);
            if (write(h.data) != bytes) {
                return false;
            }
            heads.push_front(std::move(h));
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }
};
