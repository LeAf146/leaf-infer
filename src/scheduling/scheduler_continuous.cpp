#include "scheduler_continuous.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace leaf {

SchedulerContinuous::SchedulerContinuous(std::vector<TokenId> eos_tokens,Pos context_limit,
                                         std::size_t max_active_sequences,
                                         std::size_t max_batch_sequences,
                                         std::size_t max_batch_tokens,bool chunked_prefill)
    :eos_tokens_(std::move(eos_tokens)),context_limit_(context_limit),
     max_active_sequences_(max_active_sequences),max_batch_sequences_(max_batch_sequences),
     max_batch_tokens_(max_batch_tokens),chunked_prefill_(chunked_prefill){
    if(context_limit_<=0||eos_tokens_.empty()||max_active_sequences_==0||
       max_batch_sequences_==0||max_batch_sequences_>max_active_sequences_||
       max_batch_tokens_==0||max_batch_tokens_>static_cast<std::size_t>(context_limit_))
        throw std::invalid_argument("invalid continuous scheduler limits");
    std::ranges::sort(eos_tokens_);
    if(std::ranges::adjacent_find(eos_tokens_)!=eos_tokens_.end())
        throw std::invalid_argument("continuous scheduler EOS set contains duplicates");
}

void SchedulerContinuous::enqueue(Request request){
    enqueue_impl(std::move(request),0,0,false);
}
void SchedulerContinuous::enqueue_cached(Request request,Pos prefix_length,std::size_t block_size){
    enqueue_impl(std::move(request),prefix_length,block_size,true);
}
void SchedulerContinuous::enqueue_impl(Request request,Pos prefix_length,std::size_t block_size,bool cached){
    if(sequences_.contains(request.id))throw std::invalid_argument("duplicate active or uncollected sequence ID");
    if(sequences_.size()>=max_active_sequences_)throw std::length_error("continuous scheduler active sequence limit reached");
    auto sequence=std::make_unique<Sequence>(request.id,std::move(request.prompt_tokens),request.max_new_tokens,
                                             eos_tokens_,context_limit_);
    const auto id=sequence->id();
    const bool pending=!sequence->finished();
    if(cached){
        if(block_size==0)throw std::invalid_argument("cached admission requires a positive block size");
        if(pending)sequence->accept_cached_prefix(prefix_length,block_size);
        else if(prefix_length!=0)throw std::logic_error("finished sequence cannot accept a cached prefix");
    }
    if(pending&&!chunked_prefill_&&sequence->prefill_tokens().size()>max_batch_tokens_)
        throw std::length_error("full prompt exceeds continuous scheduler per-batch token budget");
    auto [entry,inserted]=sequences_.emplace(id,std::move(sequence));
    if(!inserted)throw std::invalid_argument("duplicate sequence ID");
    if(pending){
        try{ready_.push_back(id);}
        catch(...){sequences_.erase(entry);throw;}
    }
}

void SchedulerContinuous::cancel(SeqId id){
    if(outstanding_&&std::ranges::find(outstanding_->seq_ids,id)!=outstanding_->seq_ids.end())
        throw std::logic_error("cannot cancel a sequence with outstanding batch work");
    const auto found=sequences_.find(id);
    if(found==sequences_.end())throw std::out_of_range("unknown continuous sequence ID");
    const auto ready=std::ranges::find(ready_,id);
    if(ready!=ready_.end())ready_.erase(ready);
    else if(!found->second->finished())throw std::logic_error("unfinished sequence is missing from ready queue");
    sequences_.erase(found);
}

bool SchedulerContinuous::has_pending()const noexcept{
    return outstanding_.has_value()||!ready_.empty();
}

std::size_t SchedulerContinuous::scheduled_length(const Sequence& sequence)const{
    if(sequence.phase()==SequencePhase::Prefill)return sequence.prefill_tokens().size();
    if(sequence.phase()==SequencePhase::Decode)return 1;
    throw std::logic_error("finished sequence cannot be scheduled");
}

Batch SchedulerContinuous::next_batch(){
    if(outstanding_)throw std::logic_error("previous continuous batch has not been committed");
    if(ready_.empty())throw std::logic_error("continuous scheduler has no pending work");
    Batch batch;
    std::size_t remaining_tokens=max_batch_tokens_;
    const auto candidates=ready_.size();
    for(std::size_t visited=0;visited<candidates&&batch.seq_ids.size()<max_batch_sequences_;++visited){
        const auto id=ready_.front();
        ready_.pop_front();
        const auto found=sequences_.find(id);
        if(found==sequences_.end())throw std::logic_error("ready queue references a missing sequence");
        const auto& sequence=*found->second;
        auto length=scheduled_length(sequence);
        if(sequence.phase()==SequencePhase::Prefill&&chunked_prefill_)
            length=std::min(length,remaining_tokens);
        if(length>0&&length<=remaining_tokens){
            batch.seq_ids.push_back(id);
            batch.token_positions.push_back(sequence.phase()==SequencePhase::Prefill?sequence.prefill_position():sequence.decode_position());
            batch.is_prefill.push_back(sequence.phase()==SequencePhase::Prefill?1:0);
            const bool sample_logits=sequence.phase()!=SequencePhase::Prefill||length==sequence.prefill_tokens().size();
            batch.sample_logits.push_back(sample_logits?1:0);
            batch.scheduled_len.push_back(static_cast<std::int32_t>(length));
            remaining_tokens-=length;
        }else{
            ready_.push_back(id);
        }
    }
    if(batch.seq_ids.empty())throw std::logic_error("no ready sequence fits the configured token budget");
    outstanding_=batch;
    return batch;
}

bool SchedulerContinuous::matches_outstanding(const Batch& batch)const noexcept{
    if(!outstanding_)return false;
    const auto& active=*outstanding_;
    return batch.seq_ids==active.seq_ids&&batch.token_positions==active.token_positions&&
           batch.is_prefill==active.is_prefill&&batch.sample_logits==active.sample_logits&&batch.scheduled_len==active.scheduled_len&&
           batch.external_blocks==active.external_blocks;
}

void SchedulerContinuous::on_batch_done(const Batch& batch,
                                        std::span<const std::optional<TokenId>> sampled_tokens){
    if(!matches_outstanding(batch))throw std::invalid_argument("batch completion does not match outstanding continuous work");
    const auto count=batch.seq_ids.size();
    if(count==0||sampled_tokens.size()!=count||batch.token_positions.size()!=count||
       batch.is_prefill.size()!=count||batch.sample_logits.size()!=count||batch.scheduled_len.size()!=count)
        throw std::invalid_argument("continuous batch result arrays have inconsistent lengths");
    for(std::size_t i=0;i<count;++i){
        const auto found=sequences_.find(batch.seq_ids[i]);
        if(found==sequences_.end())throw std::logic_error("continuous batch sequence disappeared");
        const auto& sequence=*found->second;
        if(sequence.finished())throw std::logic_error("finished sequence appears in a continuous batch");
        if(sequence.phase()==SequencePhase::Prefill){
            const auto remaining=sequence.prefill_tokens().size();
            const auto length=static_cast<std::size_t>(batch.scheduled_len[i]);
            if(batch.is_prefill[i]!=1||batch.token_positions[i]!=sequence.prefill_position()||
               length==0||length>remaining||(!chunked_prefill_&&length!=remaining))
                throw std::invalid_argument("continuous prefill chunk does not match sequence cursor");
            const bool final_chunk=length==remaining;
            const bool should_sample=final_chunk||!chunked_prefill_;
            if(batch.sample_logits[i]!=(should_sample?1:0)||sampled_tokens[i].has_value()!=should_sample)
                throw std::invalid_argument("prefill chunk sampling flag/result does not match chunk finality");
        }else{
            if(batch.is_prefill[i]!=0||batch.sample_logits[i]!=1||
               batch.token_positions[i]!=sequence.decode_position()||batch.scheduled_len[i]!=1||!sampled_tokens[i])
                throw std::invalid_argument("continuous decode row requires one input token and one sample");
        }
    }
    std::vector<SeqId> requeue;
    requeue.reserve(count);
    for(std::size_t i=0;i<count;++i){
        auto& sequence=*sequences_.at(batch.seq_ids[i]);
        if(batch.is_prefill[i]){
            sequence.commit_prefill_chunk(static_cast<std::size_t>(batch.scheduled_len[i]),sampled_tokens[i]);
        }else{
            sequence.commit_decode_sample(*sampled_tokens[i]);
        }
        if(!sequence.finished())requeue.push_back(sequence.id());
    }
    outstanding_.reset();
    for(const auto id:requeue)ready_.push_back(id);
}

const Sequence& SchedulerContinuous::sequence(SeqId id)const{
    const auto found=sequences_.find(id);
    if(found==sequences_.end())throw std::out_of_range("unknown continuous sequence ID");
    return *found->second;
}

std::vector<TokenId> SchedulerContinuous::take_finished(SeqId id){
    const auto found=sequences_.find(id);
    if(found==sequences_.end())throw std::out_of_range("unknown continuous sequence ID");
    if(!found->second->finished())throw std::logic_error("cannot collect an unfinished sequence");
    if(outstanding_&&std::ranges::find(outstanding_->seq_ids,id)!=outstanding_->seq_ids.end())
        throw std::logic_error("cannot collect a sequence with outstanding work");
    std::vector<TokenId> output(found->second->generated_tokens().begin(),found->second->generated_tokens().end());
    sequences_.erase(found);
    return output;
}

} // namespace leaf
