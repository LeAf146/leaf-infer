#include "scheduler_continuous.h"

#include <array>
#include <stdexcept>
#include <vector>

namespace {
template<class Error,class F>bool throws(F&&f){try{f();}catch(const Error&){return true;}catch(...){}return false;}
}
int main(){
    using namespace leaf;
    const std::vector<TokenId> eos{151645,151643};
    SchedulerContinuous scheduler(eos,8,2,1,8);
    scheduler.enqueue(Request{1,{10},4});
    auto batch=scheduler.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{1}||batch.sample_logits[0]!=1)return 1;

    // A request may arrive while device work for the current batch is outstanding.
    scheduler.enqueue(Request{2,{20},1});
    if(scheduler.active_sequences()!=2||scheduler.has_pending()==false)return 1;
    if(!throws<std::logic_error>([&]{(void)scheduler.next_batch();}))return 1;
    if(!throws<std::length_error>([&]{scheduler.enqueue(Request{3,{1,2,3,4,5,6,7,8},1});})||
       scheduler.active_sequences()!=2)return 1;

    const std::array<std::optional<TokenId>,1> first_sample{11};
    scheduler.on_batch_done(batch,first_sample);
    // Newly admitted sequence is ahead of the unfinished sequence requeued by completion.
    batch=scheduler.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{2}||batch.is_prefill[0]!=1)return 1;
    const std::array<std::optional<TokenId>,1> second_eos{151645};
    scheduler.on_batch_done(batch,second_eos);
    if(scheduler.sequence(2).phase()!=SequencePhase::Finished||scheduler.active_sequences()!=2)return 1;

    // Finished state still owns the result/capacity until the caller collects it.
    if(!throws<std::length_error>([&]{scheduler.enqueue(Request{3,{30},1});})||scheduler.active_sequences()!=2)return 1;
    if(scheduler.take_finished(2)!=std::vector<TokenId>{151645}||scheduler.active_sequences()!=1)return 1;
    scheduler.enqueue(Request{3,{30},1});
    if(scheduler.active_sequences()!=2)return 1;

    batch=scheduler.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{1}||batch.is_prefill[0]!=0||batch.token_positions[0]!=1)return 1;
    const std::array<std::optional<TokenId>,1> first_eos{151643};
    scheduler.on_batch_done(batch,first_eos);
    if(scheduler.take_finished(1)!=std::vector<TokenId>{11,151643})return 1;

    batch=scheduler.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{3}||batch.is_prefill[0]!=1)return 1;
    const std::array<std::optional<TokenId>,1> budget_end{31};
    scheduler.on_batch_done(batch,budget_end);
    if(scheduler.take_finished(3)!=std::vector<TokenId>{31}||scheduler.active_sequences()!=0||scheduler.has_pending())return 1;
}
