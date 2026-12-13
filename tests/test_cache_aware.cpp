#include "kv_cache_prefix.h"
#include "prefix_admission.h"

#include <array>
#include <iostream>
#include <unordered_map>

namespace {
using namespace leaf;
using Cost = SchedulerCacheAware::Cost;
using Cache = KVCachePagedWithPrefix;
using Active = std::unordered_map<SeqId, std::size_t>;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class Error, class F> void rejects(F action) {
    try { action(); } catch (const Error&) { return; }
    throw std::runtime_error("operation was not rejected");
}
Request request(SeqId id, std::size_t length, TokenId token = 11) {
    return {id, std::vector<TokenId>(length, token), 1};
}
void publish(Cache& cache, SeqId id, TokenId token) {
    cache.prepare_sequence(id, 8);
    std::array<float, 8> values{};
    const std::int64_t shape[]{8, 1, 1};
    const Tensor t{values.data(), DType::F32, shape, {}};
    cache.layer(0).append(id, 0, t, t);
    cache.publish_prefix(id, request(id, 8, token).prompt_tokens, 8);
    cache.release_sequence(id);
}
void selection() {
    SchedulerCacheAware waiting(4, 2, 4);
    for (const auto& r : {request(1, 9), request(2, 21), request(3, 10), request(4, 10)}) waiting.enqueue(r);
    rejects<std::invalid_argument>([&]{ waiting.enqueue(request(1, 4)); });
    rejects<std::length_error>([&]{ waiting.enqueue(request(5, 4)); });
    const auto lookup = [](const Request& r) -> Cost {
        if (r.id == 1) return {0, 3};
        if (r.id == 2) return {16, 2};
        return {8, r.id == 3 ? 2U : 1U};
    };
    SeqId selected = 0;
    const auto accept = [&](const Request& r, Cost) { selected = r.id; };
    rejects<std::runtime_error>([&]{
        waiting.promote_one(3, lookup, [](const Request&, Cost){throw std::runtime_error("bind failed");});
    });
    require(waiting.contains(4), "failed activation consumed the request");
    require(waiting.promote_one(3, lookup, accept) && selected == 4, "suffix fit / page tie-break");
    require(waiting.promote_one(3, lookup, accept) && selected == 3, "failed admission aged the head");
    require(!waiting.promote_one(2, lookup, accept), "starved head bypassed while blocked");
    require(waiting.promote_one(3, lookup, accept) && selected == 1, "head not protected");
    require(waiting.cancel(2) && !waiting.cancel(2) && waiting.empty(), "cancellation");
    waiting.enqueue({2, {1}, 0});
    require(waiting.promote_one(0, [](const Request&) -> Cost {throw std::logic_error("zero lookup");}, accept),
            "zero budget consumed a block");
    SchedulerCacheAware fifo(2, 0, 4);
    fifo.enqueue(request(1, 9)); fifo.enqueue(request(3, 10));
    require(!fifo.promote_one(2, lookup, accept), "FIFO head bypassed");
    require(fifo.promote_one(3, lookup, accept) && selected == 1, "FIFO order");
    SchedulerCacheAware disabled(0, 0, 1);
    rejects<std::length_error>([&]{ disabled.enqueue(request(1, 1)); });
}
void pool() {
    Cache cache(1, 1, 1, 3, 32, 5, 4, "test", DType::F32, 4);
    Active active;
    SchedulerCacheAware waiting(3, 2, 8);
    waiting.enqueue(request(1, 10, 99));
    waiting.enqueue(request(2, 10));
    publish(cache, 100, 11); // Arrives after enqueue.
    publish(cache, 101, 22);
    const auto query = request(3, 10);
    require(cache.peek_cached_blocks(query.prompt_tokens).size() == 2, "missing preview");
    cache.evict_prefixes(2);
    require(cache.peek_cached_blocks(query.prompt_tokens).empty(), "preview changed LRU");
    publish(cache, 100, 11);
    const auto promote = [&] {
        detail::PrefixAdmission snapshot(cache, 5, active);
        return waiting.promote_one(snapshot.available(), [&](const Request& r){return snapshot.inspect(r);},
            [&](const Request& r, Cost cost){
                cache.prepare_sequence(r.id, static_cast<Pos>(r.prompt_tokens.size() + r.max_new_tokens));
                snapshot.bind(r, cost);
                active.emplace(r.id, snapshot.pages(r));
            });
    };
    require(promote() && active.contains(2) && cache.block_ids(2).size() == 2, "stale cold estimate");
    detail::PrefixAdmission first(cache, 5, active);
    require(first.available() == 2 && first.inspect(query).additional_blocks == 1,
            "bound pages double charged or unallocated tail ignored");
    require(!promote(), "cold request exceeded capacity");
    waiting.enqueue(query);
    require(promote() && cache.block_ids(2) == cache.block_ids(3), "shared request rejected");
    detail::PrefixAdmission both(cache, 5, active);
    require(both.available() == 1 && cache.free_blocks() >= 2, "shared pages or tail reservations incorrect");
    cache.evict_prefixes(0);
    require(cache.free_blocks() == 3 && cache.block_ids(2).size() == 2, "active references lost");
    cache.release_sequence(2); active.erase(2);
    require(!promote(), "remaining owner capacity lost");
    cache.release_sequence(3); active.erase(3);
    require(promote() && active.contains(1), "cold head stalled");
    cache.release_sequence(1);
    require(cache.free_blocks() == 5, "pool leak");
}
} // namespace
int main() {
    try { selection(); pool(); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
