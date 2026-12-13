#include "scheduler_fifo.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace leaf {

SchedulerFIFO::SchedulerFIFO(std::vector<TokenId> eos_tokens,Pos context_limit)
    :eos_tokens_(std::move(eos_tokens)),context_limit_(context_limit){
    if(context_limit_<=0||eos_tokens_.empty())
        throw std::invalid_argument("FIFO scheduler requires a positive context and nonempty EOS set");
    std::ranges::sort(eos_tokens_);
    if(std::ranges::adjacent_find(eos_tokens_)!=eos_tokens_.end())
        throw std::invalid_argument("FIFO scheduler EOS set contains duplicates");
}

void SchedulerFIFO::enqueue(Request request){
    if(sequences_.contains(request.id))throw std::invalid_argument("duplicate active or uncollected sequence ID");
    auto sequence=std::make_unique<Sequence>(request.id,std::move(request.prompt_tokens),request.max_new_tokens,
                                             eos_tokens_,context_limit_);
    const auto id=sequence->id();
    const bool pending=!sequence->finished();
    auto [entry,inserted]=sequences_.emplace(id,std::move(sequence));
    if(!inserted)throw std::invalid_argument("duplicate sequence ID");
    if(pending){
        try{fifo_.push_back(id);}
        catch(...){sequences_.erase(entry);throw;}
    }
}

bool SchedulerFIFO::has_pending()const noexcept{return !fifo_.empty();}

Batch SchedulerFIFO::next_batch(){
    if(outstanding_)throw std::logic_error("previous FIFO batch has not been committed");
    if(fifo_.empty())throw std::logic_error("FIFO scheduler has no pending work");
    const auto id=fifo_.front();
    const auto found=sequences_.find(id);
    if(found==sequences_.end())throw std::logic_error("FIFO queue references a missing sequence");
    const auto& sequence=*found->second;
    Batch batch;
    batch.seq_ids.push_back(id);
    batch.external_blocks.clear();
    if(sequence.phase()==SequencePhase::Prefill){
        batch.token_positions.push_back(0);
        batch.is_prefill.push_back(1);
        batch.sample_logits.push_back(1);
        batch.scheduled_len.push_back(static_cast<std::int32_t>(sequence.prefill_tokens().size()));
    }else if(sequence.phase()==SequencePhase::Decode){
        batch.token_positions.push_back(sequence.decode_position());
        batch.is_prefill.push_back(0);
        batch.sample_logits.push_back(1);
        batch.scheduled_len.push_back(1);
    }else{
        throw std::logic_error("finished sequence must not remain in FIFO queue");
    }
    outstanding_=batch;
    return batch;
}

bool SchedulerFIFO::matches_outstanding(const Batch& batch)const noexcept{
    if(!outstanding_)return false;
    const auto& active=*outstanding_;
    return batch.seq_ids==active.seq_ids&&batch.token_positions==active.token_positions&&
           batch.is_prefill==active.is_prefill&&batch.sample_logits==active.sample_logits&&batch.scheduled_len==active.scheduled_len&&
           batch.external_blocks==active.external_blocks;
}

void SchedulerFIFO::on_batch_done(const Batch& batch,
                                  std::span<const std::optional<TokenId>> sampled_tokens){
    if(!matches_outstanding(batch))throw std::invalid_argument("batch completion does not match outstanding FIFO work");
    if(sampled_tokens.size()!=1||!sampled_tokens.front())
        throw std::invalid_argument("FIFO full-prompt/decode batch requires exactly one sampled token");
    if(fifo_.empty()||fifo_.front()!=batch.seq_ids.front())
        throw std::logic_error("FIFO outstanding sequence is no longer at the head");
    auto& sequence=*sequences_.at(batch.seq_ids.front());
    if(sequence.phase()==SequencePhase::Prefill)sequence.commit_prefill_sample(*sampled_tokens.front());
    else if(sequence.phase()==SequencePhase::Decode)sequence.commit_decode_sample(*sampled_tokens.front());
    else throw std::logic_error("cannot complete work for a finished sequence");
    if(sequence.finished())fifo_.pop_front();
    outstanding_.reset();
}

const Sequence& SchedulerFIFO::sequence(SeqId id)const{
    const auto found=sequences_.find(id);
    if(found==sequences_.end())throw std::out_of_range("unknown FIFO sequence ID");
    return *found->second;
}

std::vector<TokenId> SchedulerFIFO::take_finished(SeqId id){
    const auto found=sequences_.find(id);
    if(found==sequences_.end())throw std::out_of_range("unknown FIFO sequence ID");
    if(!found->second->finished())throw std::logic_error("cannot collect an unfinished sequence");
    if(outstanding_&&!outstanding_->seq_ids.empty()&&outstanding_->seq_ids.front()==id)
        throw std::logic_error("cannot collect a sequence with outstanding work");
    std::vector<TokenId> output(found->second->generated_tokens().begin(),found->second->generated_tokens().end());
    sequences_.erase(found);
    return output;
}

} // namespace leaf
