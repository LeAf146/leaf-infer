#pragma once

#include "scheduler_fifo.h"

namespace leaf {

// P0 logical continuous-batching scheduler. Prefill may be whole or explicitly
// chunked; cached admission skips a bound full-block prefix. Decode consumes
// one token. Ready sequences rotate after each successfully committed batch.
class SchedulerContinuous {
public:
    explicit SchedulerContinuous(std::vector<TokenId> eos_tokens,
                                 Pos context_limit=Qwen3Config::context_limit,
                                 std::size_t max_active_sequences=8,
                                 std::size_t max_batch_sequences=4,
                                 std::size_t max_batch_tokens=Qwen3Config::context_limit,
                                 bool chunked_prefill=false);

    // Admission may occur while a batch is outstanding; the request becomes
    // schedulable after that batch commits. Finished results retain capacity
    // until take_finished removes the sequence.
    void enqueue(Request request);
    // Admission-only logical prefix acknowledgement, after L5 bound its KV.
    // Existing/outstanding sequences cannot be rebound. A zero prefix is a
    // cache miss; a zero-budget request only accepts that zero prefix.
    void enqueue_cached(Request request,Pos prefix_length,std::size_t block_size);
    void cancel(SeqId id);
    [[nodiscard]] bool has_pending() const noexcept;
    [[nodiscard]] Batch next_batch();
    void on_batch_done(const Batch& batch,
                       std::span<const std::optional<TokenId>> sampled_tokens);

    [[nodiscard]] const Sequence& sequence(SeqId id) const;
    [[nodiscard]] std::vector<TokenId> take_finished(SeqId id);
    [[nodiscard]] std::size_t active_sequences() const noexcept { return sequences_.size(); }

private:
    void enqueue_impl(Request request,Pos prefix_length,std::size_t block_size,bool cached);
    [[nodiscard]] bool matches_outstanding(const Batch& batch) const noexcept;
    [[nodiscard]] std::size_t scheduled_length(const Sequence& sequence) const;

    std::vector<TokenId> eos_tokens_;
    Pos context_limit_;
    std::size_t max_active_sequences_;
    std::size_t max_batch_sequences_;
    std::size_t max_batch_tokens_;
    bool chunked_prefill_;
    std::unordered_map<SeqId,std::unique_ptr<Sequence>> sequences_;
    std::deque<SeqId> ready_;
    std::optional<Batch> outstanding_;
};

} // namespace leaf
