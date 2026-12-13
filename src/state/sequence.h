#pragma once

#include "tensor.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace leaf {

enum class SequencePhase : std::uint8_t { Prefill, Decode, Finished };

// Single-owner request state. Call commit_sample only after forward and greedy
// sampling succeed; failures therefore never advance logical positions.
class Sequence {
public:
    Sequence(SeqId id,std::vector<TokenId> prompt_tokens,Pos max_new_tokens,
             std::vector<TokenId> eos_tokens,Pos context_limit=2048);

    [[nodiscard]] SeqId id() const noexcept { return id_; }
    [[nodiscard]] SequencePhase phase() const noexcept { return phase_; }
    [[nodiscard]] bool finished() const noexcept { return phase_==SequencePhase::Finished; }
    [[nodiscard]] Pos context_length() const noexcept;
    [[nodiscard]] Pos remaining_generation() const noexcept;
    [[nodiscard]] std::span<const TokenId> prefill_tokens() const;
    [[nodiscard]] Pos prefill_position() const;
    [[nodiscard]] TokenId decode_input() const;
    [[nodiscard]] Pos decode_position() const;
    [[nodiscard]] std::span<const TokenId> prompt_tokens() const noexcept { return prompt_; }
    [[nodiscard]] std::span<const TokenId> generated_tokens() const noexcept { return generated_; }

    // Called before dispatch, after L5 verified/bound a completed cache prefix.
    // Full blocks only; at least one prompt token remains. No sample or budget
    // is consumed. This state does not verify physical blocks or token identity.
    void accept_cached_prefix(Pos prefix_length,std::size_t block_size);
    void commit_prefill_chunk(std::size_t token_count,std::optional<TokenId> sampled_token);
    void commit_prefill_sample(TokenId token);
    void commit_decode_sample(TokenId token);

private:
    void commit_sample(TokenId token,SequencePhase expected);
    [[nodiscard]] bool is_eos(TokenId token) const noexcept;

    SeqId id_;
    std::vector<TokenId> prompt_;
    std::vector<TokenId> generated_;
    std::vector<TokenId> eos_tokens_;
    std::size_t prefill_cursor_=0;
    Pos max_new_tokens_;
    SequencePhase phase_;
};

} // namespace leaf
