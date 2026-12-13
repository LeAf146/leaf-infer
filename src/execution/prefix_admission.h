#pragma once

#include "scheduler_cache_aware.h"

#include <cstddef>
#include <unordered_set>

namespace leaf::detail {

// Rebuild once per admission decision, while the engine owns all live KV.
// Index-only pages are reclaimable. Each active tail reserves its worst case
// even before append materializes pages. Shared live pages are charged once.
template<class Cache>
class PrefixAdmission {
public:
    using Cost = SchedulerCacheAware::Cost;
    PrefixAdmission(Cache& cache, std::size_t pool_blocks, const auto& active)
        : cache_(cache), block_(cache.layer(0).block_size()), available_(pool_blocks) {
        for (const auto& [id, pages] : active) {
            if (!pages) continue;
            const auto ids = cache_.block_ids(id);
            if (ids.size() > pages || pages - ids.size() > available_)
                throw std::logic_error("prefix reservation accounting mismatch");
            held_.insert(ids.begin(), ids.end());
            outstanding_ += pages - ids.size();
            available_ -= pages - ids.size();
        }
        if (held_.size() > available_) throw std::logic_error("overcommitted prefix pool");
        available_ -= held_.size();
    }

    [[nodiscard]] std::size_t available() const noexcept { return available_; }
    [[nodiscard]] Cost inspect(const Request& r) const {
        if (!r.max_new_tokens) return {};
        return cost(r, cache_.peek_cached_blocks(r.prompt_tokens));
    }
    [[nodiscard]] std::size_t pages(const Request& r) const {
        if (!r.max_new_tokens) return 0;
        const auto capacity = r.prompt_tokens.size() + static_cast<std::size_t>(r.max_new_tokens);
        return 1 + (capacity - 1) / block_;
    }

    // Caller prepares and owns the empty sequence and releases it on failure.
    // No other mutation may interleave inspect and bind. Bind first, then evict:
    // the target must still be indexed when caller references are transferred.
    bool bind(const Request& r, Cost selected) {
        if (!r.max_new_tokens || selected.additional_blocks > available_)
            throw std::logic_error("invalid prefix activation");
        auto& layer = cache_.layer(0);
        const auto hit = layer.find_cached_blocks(r.prompt_tokens, block_);
        const auto actual = cost(r, hit);
        if (actual.reused_tokens != selected.reused_tokens || actual.additional_blocks != selected.additional_blocks)
            throw std::logic_error("prefix estimate changed before activation");
        if (!hit.empty()) {
            layer.retain_blocks(hit);
            try { cache_.bind_prefix(r.id, hit); }
            catch (...) { layer.release_blocks(hit); throw; }
        }
        const auto needed = outstanding_ + (pages(r) - hit.size());
        if (cache_.free_blocks() >= needed) return false;
        if (!cache_.reclaim_for(needed)) throw std::logic_error("prefix tail reservation not recoverable");
        return true;
    }
private:
    Cost cost(const Request& r, const auto& hit) const {
        std::size_t shared = 0;
        for (auto id : hit) shared += held_.contains(id);
        return {hit.size() * block_, pages(r) - shared};
    }
    Cache& cache_;
    std::size_t block_, available_, outstanding_ = 0;
    std::unordered_set<BlockId> held_;
};
} // namespace leaf::detail
