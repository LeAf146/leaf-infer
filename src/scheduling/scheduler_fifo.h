#pragma once

#include "sequence.h"
#include "request.h"
#include "config.h"

#include <deque>
#include <memory>
#include <optional>
#include <unordered_map>

namespace leaf {

struct Batch {
    std::vector<SeqId> seq_ids;
    std::vector<Pos> token_positions;
    std::vector<std::uint8_t> is_prefill;
    std::vector<std::uint8_t> sample_logits;
    std::vector<std::int32_t> scheduled_len;
    std::vector<std::vector<BlockId>> external_blocks;
};

// Single-owner baseline scheduler. One request stays at the FIFO head through
// prefill and decode until EOS/budget completion. It owns logical Sequence state,
// but never allocates KV or activation storage.
class SchedulerFIFO {
public:
    explicit SchedulerFIFO(std::vector<TokenId> eos_tokens,
                           Pos context_limit=Qwen3Config::context_limit);

    void enqueue(Request request);
    [[nodiscard]] bool has_pending() const noexcept;
    [[nodiscard]] Batch next_batch();
    void on_batch_done(const Batch& batch,
                       std::span<const std::optional<TokenId>> sampled_tokens);

    [[nodiscard]] const Sequence& sequence(SeqId id) const;
    [[nodiscard]] std::vector<TokenId> take_finished(SeqId id);

private:
    [[nodiscard]] bool matches_outstanding(const Batch& batch) const noexcept;

    std::vector<TokenId> eos_tokens_;
    Pos context_limit_;
    std::unordered_map<SeqId,std::unique_ptr<Sequence>> sequences_;
    std::deque<SeqId> fifo_;
    std::optional<Batch> outstanding_;
};

} // namespace leaf
