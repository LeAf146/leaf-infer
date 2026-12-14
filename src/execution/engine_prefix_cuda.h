#pragma once

#include "engine_cuda.h"

#include <chrono>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace leaf {

// Selected at setup. Both graph modes require a graph-enabled build.
// The batch modes share work for 2..8 pure decode rows; only
// FlashPagedBatchGraph replays each covered batch in one launch.
enum class PrefixExecution { Naive, FlashPaged, FlashPagedGraph, FlashPagedBatch, FlashPagedBatchGraph };

struct PrefixCacheOptions {
    std::size_t pool_blocks;
    std::size_t max_cached_blocks;
    std::string model_identity;
    std::size_t max_queued_requests = 16;
    std::size_t max_bypasses = 2; // Zero keeps waiting requests strictly FIFO.
    PrefixExecution execution = PrefixExecution::Naive;
};

struct PrefixGenerationStats {
    std::size_t requests=0,cache_hits=0,reused_tokens=0,prefill_tokens=0,decode_tokens=0;
    std::size_t published_requests=0,eviction_passes=0,cached_blocks=0,free_blocks=0;
    bool failed=false;
    // Completed batches only. Mixed prefill/decode is eager as a whole.
    // Graph launches equal replay_batches in batch mode and replay_rows in serial mode.
    std::size_t replay_batches=0, replay_rows=0, eager_decode_rows=0;
};

// Explicit opt-in, single owner. Weights/config/tokenizer outlive this engine.
// Finite calls and online sessions share cached prefixes, never active requests.
class CudaQwen3PrefixEngine {
public:
    CudaQwen3PrefixEngine(const Qwen3Config& config,const DeviceModelWeights& weights,
                         const Tokenizer& tokenizer,PrefixCacheOptions cache_options,
                         int device=0,std::size_t max_active_sequences=1,
                         std::size_t max_batch_tokens=Qwen3Config::context_limit,
                         bool chunked_prefill=false);
    // Quantized owners require an explicit paged FLASH mode. Only
    // W8 and W4-LS3 are accepted; the KV pool remains BF16 in either mode.
    CudaQwen3PrefixEngine(const Qwen3Config& config, const CudaQuantWeights& weights,
                          const Tokenizer& tokenizer, PrefixCacheOptions cache_options,
                          int device = 0, std::size_t max_active_sequences = 1,
                          std::size_t max_batch_tokens = Qwen3Config::context_limit,
                          bool chunked_prefill = false);
    ~CudaQwen3PrefixEngine();
    CudaQwen3PrefixEngine(const CudaQwen3PrefixEngine&)=delete;
    CudaQwen3PrefixEngine& operator=(const CudaQwen3PrefixEngine&)=delete;

    [[nodiscard]] std::string generate(std::string_view prompt,Pos max_new_tokens);
    // Output vectors preserve request order and include EOS. Expected input and
    // capacity errors before forward roll back prepared sequences; cache entries
    // may be evicted. After any execution-phase failure, recreate this Engine.
    [[nodiscard]] std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests);
    using FirstTokenTime = std::optional<std::chrono::steady_clock::duration>;
    // One entry per request, written only on success. Measures from call entry
    // to the host seeing the first sample at batch synchronization, before
    // prefix publication. Zero-budget requests have no sample. Not streaming.
    [[nodiscard]] std::vector<std::vector<TokenId>> generate_batch(
        std::span<const Request> requests,std::span<FirstTokenTime> first_token_times);
    // One poll executes at most one batch. Waiters hold no KV and must fit
    // after a cold miss. Completed IDs stay reserved until take or cancel.
    void submit_request(Request request);
    [[nodiscard]] EnginePollResult poll();
    [[nodiscard]] std::vector<TokenId> take_result(SeqId id);
    void cancel_request(SeqId id);
    [[nodiscard]] bool has_online_requests() const noexcept;

    void clear_prefix_cache();
    // Last successful finite call or latest online session. Online requests
    // count on activation, not enqueue. Pool/index/failed are always current.
    [[nodiscard]] PrefixGenerationStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
