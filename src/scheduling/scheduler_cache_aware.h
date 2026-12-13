#pragma once

#include "request.h"

#include <algorithm>
#include <cstddef>
#include <deque>
#include <stdexcept>
#include <utility>

namespace leaf {

// Waiting side of SchedulerContinuous. The single owner supplies fresh logical
// costs and binds the chosen request before it leaves the queue. No page IDs,
// retained references or cached estimates survive a decision.
class SchedulerCacheAware {
public:
    struct Cost {
        std::size_t reused_tokens;
        std::size_t additional_blocks; // Including any hit pages not already held by active requests.
    };

    SchedulerCacheAware(std::size_t capacity, std::size_t max_bypasses, std::size_t batch_tokens)
        : capacity_(capacity), max_bypasses_(max_bypasses), batch_tokens_(batch_tokens) {
        if (!batch_tokens_) throw std::invalid_argument("zero admission token budget");
    }

    [[nodiscard]] bool empty() const noexcept { return queue_.empty(); }
    [[nodiscard]] bool contains(SeqId id) const { return find(id) != queue_.end(); }

    // Only requests that can run cold are eligible to wait. The engine checks
    // context, pool, token IDs and unchunked budgets before calling enqueue.
    void enqueue(Request request) {
        if (contains(request.id)) throw std::invalid_argument("duplicate waiting request");
        if (queue_.size() >= capacity_) throw std::length_error("prefix admission queue full");
        queue_.push_back({std::move(request), 0});
    }
    bool cancel(SeqId id) {
        const auto it = find(id);
        if (it == queue_.end()) return false;
        queue_.erase(it);
        return true;
    }

    // Prefer a hit that can finish prefill in one batch, then more reuse,
    // fewer new pages and arrival order. Misses retain FIFO order when they fit.
    // Once a waiter has exhausted its bypass allowance, nobody behind it may
    // pass, even if this means waiting for an active request to release pages.
    template<class Inspect, class Activate>
    bool promote_one(std::size_t available_blocks, Inspect inspect, Activate activate) {
        auto best = queue_.end();
        Cost selected{};
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            const Request& request = it->request;
            const Cost cost = request.max_new_tokens ? inspect(request) : Cost{};
            if (cost.reused_tokens >= request.prompt_tokens.size())
                throw std::logic_error("cache hit must leave a prompt token");
            if (cost.additional_blocks <= available_blocks &&
                (best == queue_.end() || better(request, cost, best->request, selected))) {
                best = it;
                selected = cost;
            }
            if (it->bypasses >= max_bypasses_) break;
        }
        if (best == queue_.end()) return false;
        activate(std::as_const(best->request), selected);
        for (auto it = queue_.begin(); it != best; ++it) ++it->bypasses;
        queue_.erase(best);
        return true;
    }

private:
    struct Waiting { Request request; std::size_t bypasses; };
    using Queue = std::deque<Waiting>;
    Queue::const_iterator find(SeqId id) const {
        return std::ranges::find_if(queue_, [id](const auto& item) { return item.request.id == id; });
    }
    bool better(const Request& a, Cost x, const Request& b, Cost y) const {
        if (!x.reused_tokens || !y.reused_tokens) return x.reused_tokens > y.reused_tokens;
        const bool fits_a = a.prompt_tokens.size() - x.reused_tokens <= batch_tokens_;
        const bool fits_b = b.prompt_tokens.size() - y.reused_tokens <= batch_tokens_;
        if (fits_a != fits_b) return fits_a;
        if (x.reused_tokens != y.reused_tokens) return x.reused_tokens > y.reused_tokens;
        return x.additional_blocks < y.additional_blocks;
    }
    const std::size_t capacity_, max_bypasses_, batch_tokens_;
    Queue queue_;
};

} // namespace leaf
