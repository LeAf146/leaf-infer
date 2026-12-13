#include "sequence.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace leaf {

Sequence::Sequence(SeqId id,std::vector<TokenId> prompt_tokens,Pos max_new_tokens,
                   std::vector<TokenId> eos_tokens,Pos context_limit)
    :id_(id),prompt_(std::move(prompt_tokens)),eos_tokens_(std::move(eos_tokens)),
     max_new_tokens_(max_new_tokens),phase_(SequencePhase::Prefill){
    if(context_limit<=0||prompt_.empty()||max_new_tokens<0)
        throw std::invalid_argument("invalid prompt or generation budget");
    if(static_cast<std::uint64_t>(prompt_.size())>static_cast<std::uint64_t>(context_limit)||
       max_new_tokens>context_limit-static_cast<Pos>(prompt_.size()))
        throw std::length_error("prompt plus generation budget exceeds context limit");
    if(eos_tokens_.empty())throw std::invalid_argument("EOS token set must not be empty");
    std::ranges::sort(eos_tokens_);
    if(std::ranges::adjacent_find(eos_tokens_)!=eos_tokens_.end())
        throw std::invalid_argument("duplicate EOS token");
    generated_.reserve(static_cast<std::size_t>(max_new_tokens_));
    if(max_new_tokens_==0)phase_=SequencePhase::Finished;
}

Pos Sequence::context_length()const noexcept{
    return static_cast<Pos>(prompt_.size()+generated_.size());
}
Pos Sequence::remaining_generation()const noexcept{
    return max_new_tokens_-static_cast<Pos>(generated_.size());
}
std::span<const TokenId> Sequence::prefill_tokens()const{
    if(phase_!=SequencePhase::Prefill)throw std::logic_error("sequence is not in prefill");
    return std::span<const TokenId>(prompt_).subspan(prefill_cursor_);
}
Pos Sequence::prefill_position()const{
    if(phase_!=SequencePhase::Prefill)throw std::logic_error("sequence is not in prefill");
    return static_cast<Pos>(prefill_cursor_);
}
TokenId Sequence::decode_input()const{
    if(phase_!=SequencePhase::Decode||generated_.empty())throw std::logic_error("sequence has no decode input");
    return generated_.back();
}
Pos Sequence::decode_position()const{
    if(phase_!=SequencePhase::Decode||generated_.empty())throw std::logic_error("sequence has no decode position");
    return static_cast<Pos>(prompt_.size()+generated_.size()-1);
}
bool Sequence::is_eos(TokenId token)const noexcept{
    return std::ranges::binary_search(eos_tokens_,token);
}
void Sequence::commit_sample(TokenId token,SequencePhase expected){
    if(phase_!=expected)throw std::logic_error("sample committed in the wrong sequence phase");
    if(generated_.size()>=static_cast<std::size_t>(max_new_tokens_))
        throw std::length_error("generation budget already exhausted");
    generated_.push_back(token);
    if(is_eos(token)||generated_.size()==static_cast<std::size_t>(max_new_tokens_))phase_=SequencePhase::Finished;
    else phase_=SequencePhase::Decode;
}
void Sequence::accept_cached_prefix(Pos length,std::size_t block_size){
    if(phase_!=SequencePhase::Prefill||prefill_cursor_!=0)
        throw std::logic_error("cached prefix requires a fresh prefill sequence");
    if(block_size==0||length<0||static_cast<std::uint64_t>(length)>=prompt_.size()||
       static_cast<std::size_t>(length)%block_size!=0)
        throw std::invalid_argument("cached prefix must contain full blocks and leave a prompt token");
    prefill_cursor_=static_cast<std::size_t>(length);
}
void Sequence::commit_prefill_chunk(std::size_t token_count,std::optional<TokenId> sampled_token){
    if(phase_!=SequencePhase::Prefill)throw std::logic_error("prefill chunk committed in the wrong sequence phase");
    const auto remaining=prompt_.size()-prefill_cursor_;
    if(token_count==0||token_count>remaining)throw std::invalid_argument("prefill chunk length is outside remaining prompt");
    const bool final_chunk=token_count==remaining;
    if(final_chunk!=sampled_token.has_value())
        throw std::invalid_argument("only the final prefill chunk requires a sampled token");
    prefill_cursor_+=token_count;
    if(final_chunk)commit_sample(*sampled_token,SequencePhase::Prefill);
}
void Sequence::commit_prefill_sample(TokenId token){
    commit_prefill_chunk(prefill_tokens().size(),token);
}
void Sequence::commit_decode_sample(TokenId token){commit_sample(token,SequencePhase::Decode);}

} // namespace leaf
