#pragma once

#include "qwen3_executor_cuda.h"
#include "sampler_cuda.h"
#include "scheduler_continuous.h"
#include "sequence.h"

#include <span>
#include <vector>

namespace leaf {

struct EnginePollResult {
    bool batch_executed=false;
    std::vector<SeqId> completed; // sorted IDs; retrieve token vectors with take_result().
};

// Synchronous single-GPU eager driver. `generate` is the single-request FIFO
// path; `generate_batch` runs a bounded SchedulerContinuous tokenized request set.
// Model weights/config/tokenizer are externally owned and must outlive this Engine.
template<CudaAttentionMode Attention>
class CudaQwen3EngineT {
    static_assert(Attention == CudaAttentionMode::Naive || Attention == CudaAttentionMode::Flash ||
                  Attention == CudaAttentionMode::FlashBorrowed || Attention == CudaAttentionMode::FlashFast ||
                  Attention == CudaAttentionMode::FlashPaged, "unsupported CUDA Engine attention");
public:
    static constexpr CudaAttentionMode attention_mode = Attention;
    CudaQwen3EngineT(const Qwen3Config& config,const DeviceModelWeights& weights,
                    const Tokenizer& tokenizer,int device=0,
                    std::size_t max_active_sequences=1,
                    std::size_t max_batch_tokens=Qwen3Config::context_limit,
                    bool chunked_prefill=false,
                    std::size_t max_queued_requests=16);
    ~CudaQwen3EngineT();
    CudaQwen3EngineT(const CudaQwen3EngineT&)=delete;
    CudaQwen3EngineT& operator=(const CudaQwen3EngineT&)=delete;

    [[nodiscard]] std::string generate(std::string_view prompt,Pos max_new_tokens);
    // Requests carry tokenizer IDs; output vectors preserve input order and include EOS IDs.
    [[nodiscard]] std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests);

    // Online session API; calls are synchronous and single-thread-owned. Waiting
    // requests use a FIFO bounded by max_queued_requests (0 disables queuing).
    // poll() promotes waiters into free slots and executes at most one batch;
    // it returns immediately when idle. Zero-budget requests occupy a logical
    // slot until collected by poll(), but allocate no KV. Completed results
    // retain their IDs until take/cancel; callers must drain this host backlog.
    // cancel_request() frees active/waiting/result ownership; promotion is on
    // the next poll. A poll/cancellation execution error fails the session.
    void submit_request(Request request);
    [[nodiscard]] EnginePollResult poll();
    [[nodiscard]] std::vector<TokenId> take_result(SeqId id);
    void cancel_request(SeqId id);
    [[nodiscard]] bool has_online_requests() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Only FlashPaged binds a paged pool. Existing callers keep contiguous NAIVE.
using CudaQwen3Engine = CudaQwen3EngineT<CudaAttentionMode::Naive>;
using CudaQwen3FlashEngine = CudaQwen3EngineT<CudaAttentionMode::Flash>;
using CudaQwen3BorrowedFlashEngine = CudaQwen3EngineT<CudaAttentionMode::FlashBorrowed>;
using CudaQwen3FastFlashEngine = CudaQwen3EngineT<CudaAttentionMode::FlashFast>;
using CudaQwen3FlashPagedEngine = CudaQwen3EngineT<CudaAttentionMode::FlashPaged>;

// Explicit weight-only quantization. BF16 activations, tied output head and
// contiguous KV. The config and device weight owner must outlive the engine.
template<CudaWeightMode Format>
class CudaQwen3QuantEngineT {
    static_assert(Format == CudaWeightMode::W8 || Format == CudaWeightMode::W4);
public:
    CudaQwen3QuantEngineT(const Qwen3Config& config, const CudaQuantWeights& weights,
                          std::size_t max_active_sequences = 1,
                          std::size_t max_batch_tokens = Qwen3Config::context_limit,
                          bool chunked_prefill = false);
    ~CudaQwen3QuantEngineT();
    CudaQwen3QuantEngineT(const CudaQwen3QuantEngineT&) = delete;
    CudaQwen3QuantEngineT& operator=(const CudaQwen3QuantEngineT&) = delete;
    [[nodiscard]] std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
using CudaQwen3W8Engine = CudaQwen3QuantEngineT<CudaWeightMode::W8>;
using CudaQwen3W4Engine = CudaQwen3QuantEngineT<CudaWeightMode::W4>;

#ifdef LEAF_ENABLE_CUDA_GRAPH
struct DynamicGraphOptions {
    std::size_t max_active_sequences = 1;
    std::size_t max_batch_tokens = Qwen3Config::context_limit;
    bool chunked_prefill = false;
    std::size_t max_queued_requests = 16;
    // Opt in at construction. Keep the single-row graphs; replay pure decode
    // batches of 2..8 rows once. Mixed or larger batches use eager fallback.
    bool batch_decode = false;
    // With batch_decode, optionally replay the decode subset of mixed batches
    // of up to eight rows. A lone decode still uses the whole-batch fallback.
    bool group_mixed_decode = false;
};
struct DynamicGraphStats {
    // replay_rows counts valid requests, not padded lanes. Successful SDK
    // launches equal replay_batches in batch mode, replay_rows otherwise.
    std::size_t buckets = 0, replay_batches = 0, replay_rows = 0, eager_decode_rows = 0;
    // Subsets of replay_batches and replay_rows, not additional work.
    std::size_t mixed_replay_batches = 0, mixed_replay_rows = 0;
};

// Tokenized FlashFast generation. The config and device weights are borrowed.
class CudaQwen3DynamicGraphEngine {
public:
    CudaQwen3DynamicGraphEngine(const Qwen3Config& config, const DeviceModelWeights& weights,
                                DynamicGraphOptions options = {}, int device = 0);
    CudaQwen3DynamicGraphEngine(const Qwen3Config& config, const CudaQuantWeights& weights,
                                DynamicGraphOptions options = {});
    ~CudaQwen3DynamicGraphEngine();
    CudaQwen3DynamicGraphEngine(const CudaQwen3DynamicGraphEngine&) = delete;
    CudaQwen3DynamicGraphEngine& operator=(const CudaQwen3DynamicGraphEngine&) = delete;

    [[nodiscard]] std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests);
    // The same FIFO ownership rules as CudaQwen3EngineT. An online session
    // starts on its first accepted request and ends after the last take/cancel.
    void submit_request(Request request);
    [[nodiscard]] EnginePollResult poll();
    [[nodiscard]] std::vector<TokenId> take_result(SeqId id);
    void cancel_request(SeqId id);
    [[nodiscard]] bool has_online_requests() const noexcept;
    // Last successful finite call or completed batches of the current/latest session.
    [[nodiscard]] DynamicGraphStats stats() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Explicit, single-owner tokenized batch driver. Only slot-zero decode at
// the given positions is recorded. All other batches use FlashFast eager.
// Weights/config must outlive this engine. Recreate after a device failure.
class CudaQwen3FastGraphEngine {
public:
    CudaQwen3FastGraphEngine(const Qwen3Config& config, const DeviceModelWeights& weights,
                            std::span<const Pos> positions, int device = 0,
                            std::size_t max_active_sequences = 1,
                            std::size_t max_batch_tokens = Qwen3Config::context_limit,
                            bool chunked_prefill = false);
    ~CudaQwen3FastGraphEngine();
    CudaQwen3FastGraphEngine(const CudaQwen3FastGraphEngine&) = delete;
    CudaQwen3FastGraphEngine& operator=(const CudaQwen3FastGraphEngine&) = delete;

    [[nodiscard]] std::vector<std::vector<TokenId>> generate_batch(std::span<const Request> requests);
    [[nodiscard]] std::size_t last_replay_count() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

} // namespace leaf
