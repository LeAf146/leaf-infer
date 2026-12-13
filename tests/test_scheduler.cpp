#include "scheduler_fifo.h"

#include <array>
#include <stdexcept>
#include <vector>

namespace {
template<class Error,class F>bool throws(F&& f){try{f();}catch(const Error&){return true;}catch(...){}return false;}
}
int main(){
    using namespace leaf;
    const std::vector<TokenId> eos{151645,151643};
    SchedulerFIFO scheduler(eos,8);
    if(scheduler.has_pending()||!throws<std::logic_error>([&]{(void)scheduler.next_batch();}))return 1;

    scheduler.enqueue(Request{1,{10,11},4});
    scheduler.enqueue(Request{2,{12},1});
    if(!scheduler.has_pending()||!throws<std::invalid_argument>([&]{scheduler.enqueue(Request{1,{13},1});}))return 1;

    auto batch=scheduler.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{1}||batch.token_positions!=std::vector<Pos>{0}||
       batch.is_prefill!=std::vector<std::uint8_t>{1}||batch.scheduled_len!=std::vector<std::int32_t>{2}||
       !batch.external_blocks.empty())return 1;
    if(!throws<std::logic_error>([&]{(void)scheduler.next_batch();}))return 1;
    if(!throws<std::invalid_argument>([&]{scheduler.on_batch_done(batch,{});}))return 1;
    const std::array<std::optional<TokenId>,1> no_sample{std::nullopt};
    if(!throws<std::invalid_argument>([&]{scheduler.on_batch_done(batch,no_sample);}))return 1;
    auto bad=batch;bad.token_positions[0]=1;
    const std::array<std::optional<TokenId>,1> sample20{20};
    if(!throws<std::invalid_argument>([&]{scheduler.on_batch_done(bad,sample20);}))return 1;
    if(scheduler.sequence(1).phase()!=SequencePhase::Prefill)return 1;

    scheduler.on_batch_done(batch,sample20);
    if(scheduler.sequence(1).phase()!=SequencePhase::Decode||
       scheduler.sequence(1).context_length()!=3||scheduler.sequence(1).decode_input()!=20)return 1;
    batch=scheduler.next_batch();
    if(batch.seq_ids[0]!=1||batch.token_positions[0]!=2||batch.is_prefill[0]!=0||batch.scheduled_len[0]!=1)return 1;
    const std::array<std::optional<TokenId>,1> sample21{21};
    scheduler.on_batch_done(batch,sample21);
    batch=scheduler.next_batch();
    if(batch.token_positions[0]!=3||batch.scheduled_len[0]!=1)return 1;
    const std::array<std::optional<TokenId>,1> eos_a{151645};
    scheduler.on_batch_done(batch,eos_a);
    if(scheduler.sequence(1).phase()!=SequencePhase::Finished||!scheduler.has_pending())return 1;
    const auto output_a=scheduler.take_finished(1);
    if(output_a!=std::vector<TokenId>{20,21,151645})return 1;

    batch=scheduler.next_batch();
    if(batch.seq_ids[0]!=2||batch.token_positions[0]!=0||batch.scheduled_len[0]!=1||batch.is_prefill[0]!=1)return 1;
    const std::array<std::optional<TokenId>,1> eos_b{151643};
    scheduler.on_batch_done(batch,eos_b);
    if(scheduler.sequence(2).phase()!=SequencePhase::Finished)return 1;
    if(scheduler.take_finished(2)!=std::vector<TokenId>{151643})return 1;
    if(scheduler.has_pending())return 1;

    scheduler.enqueue(Request{3,{14},0});
    if(scheduler.has_pending()||scheduler.sequence(3).phase()!=SequencePhase::Finished||
       !scheduler.take_finished(3).empty())return 1;
    if(!throws<std::out_of_range>([&]{(void)scheduler.sequence(99);})||
       !throws<std::logic_error>([&]{(void)scheduler.take_finished(1);}))return 1;

    SchedulerFIFO invalid_budget(eos,3);
    if(!throws<std::length_error>([&]{invalid_budget.enqueue(Request{8,{1,2,3},1});})||invalid_budget.has_pending())return 1;
}
