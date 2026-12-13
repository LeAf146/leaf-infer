#include "scheduler_continuous.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
int fail(int line){std::cerr<<"continuous scheduler test failed at line "<<line<<'\n';return 1;}
template<class Error,class F>bool throws(F&&f){try{f();}catch(const Error&){return true;}catch(...){}return false;}
}
int main(){
    using namespace leaf;
    const std::vector<TokenId> eos{151645,151643};
    const std::array<std::optional<TokenId>,1> no_sample{std::nullopt};

    // Round-robin fairness with one sequence per batch.
    SchedulerContinuous fair(eos,16,4,1,16);
    fair.enqueue(Request{1,{1,2},3});fair.enqueue(Request{2,{3},2});
    auto batch=fair.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{1}||batch.is_prefill[0]!=1||batch.scheduled_len[0]!=2||batch.sample_logits[0]!=1)return fail(__LINE__);
    if(!throws<std::invalid_argument>([&]{fair.on_batch_done(batch,no_sample);})||fair.sequence(1).phase()!=SequencePhase::Prefill)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> a10{10};fair.on_batch_done(batch,a10);
    batch=fair.next_batch();
    if(batch.seq_ids[0]!=2||batch.is_prefill[0]!=1)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> b20{20};fair.on_batch_done(batch,b20);
    batch=fair.next_batch();
    if(batch.seq_ids[0]!=1||batch.is_prefill[0]!=0||batch.token_positions[0]!=2)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> a11{11};fair.on_batch_done(batch,a11);
    batch=fair.next_batch();
    if(batch.seq_ids[0]!=2||batch.token_positions[0]!=1)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> b_eos{151643};fair.on_batch_done(batch,b_eos);
    batch=fair.next_batch();
    if(batch.seq_ids[0]!=1||batch.token_positions[0]!=3)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> a12{12};fair.on_batch_done(batch,a12);
    if(fair.has_pending()||fair.active_sequences()!=2)return fail(__LINE__);
    if(fair.take_finished(1)!=std::vector<TokenId>{10,11,12}||fair.take_finished(2)!=std::vector<TokenId>{20,151643}||fair.active_sequences()!=0)return fail(__LINE__);

    // Token-budgeted mixed decode and prefill in one logical batch.
    SchedulerContinuous mixed(eos,8,4,3,4);
    mixed.enqueue(Request{3,{1,2,3},2});mixed.enqueue(Request{4,{4},3});
    batch=mixed.next_batch();
    if(batch.seq_ids.size()!=2||batch.scheduled_len[0]!=3||batch.scheduled_len[1]!=1)return fail(__LINE__);
    const std::array<std::optional<TokenId>,2> prefill_samples{30,40};mixed.on_batch_done(batch,prefill_samples);
    mixed.enqueue(Request{5,{5},2});batch=mixed.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{3,4,5}||batch.is_prefill!=std::vector<std::uint8_t>{0,0,1}||
       batch.sample_logits!=std::vector<std::uint8_t>{1,1,1}||batch.scheduled_len!=std::vector<std::int32_t>{1,1,1}||
       batch.token_positions!=std::vector<Pos>{3,1,0})return fail(__LINE__);
    const std::array<std::optional<TokenId>,3> mixed_samples{151645,41,50};mixed.on_batch_done(batch,mixed_samples);
    batch=mixed.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{4,5}||batch.is_prefill!=std::vector<std::uint8_t>{0,0})return fail(__LINE__);
    const std::array<std::optional<TokenId>,2> final_samples{151643,151645};mixed.on_batch_done(batch,final_samples);
    if(mixed.has_pending())return fail(__LINE__);
    if(mixed.take_finished(3)!=std::vector<TokenId>{30,151645}||mixed.take_finished(4)!=std::vector<TokenId>{40,41,151643}||mixed.take_finished(5)!=std::vector<TokenId>{50,151645})return fail(__LINE__);

    SchedulerContinuous token_capped(eos,8,3,3,3);
    token_capped.enqueue(Request{8,{1,2,3},1});token_capped.enqueue(Request{9,{4,5},1});
    batch=token_capped.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{8}||batch.scheduled_len[0]!=3)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> eos8{151645};token_capped.on_batch_done(batch,eos8);
    batch=token_capped.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{9}||batch.scheduled_len[0]!=2)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> eos9{151643};token_capped.on_batch_done(batch,eos9);
    if(token_capped.take_finished(8)!=std::vector<TokenId>{151645}||token_capped.take_finished(9)!=std::vector<TokenId>{151643})return fail(__LINE__);

    // Chunked prompt rotates behind ready decode work. Only final prompt chunk samples.
    SchedulerContinuous chunker(eos,8,3,1,2,true);
    chunker.enqueue(Request{10,{1,2,3,4,5},2});chunker.enqueue(Request{11,{6},3});
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{10}||batch.token_positions[0]!=0||batch.scheduled_len[0]!=2||batch.sample_logits[0]!=0)return fail(__LINE__);
    chunker.on_batch_done(batch,no_sample);
    if(chunker.sequence(10).phase()!=SequencePhase::Prefill||chunker.sequence(10).prefill_position()!=2)return fail(__LINE__);
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{11}||batch.token_positions[0]!=0||batch.sample_logits[0]!=1)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> prompt_sample{60};chunker.on_batch_done(batch,prompt_sample);
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{10}||batch.token_positions[0]!=2||batch.scheduled_len[0]!=2||batch.sample_logits[0]!=0)return fail(__LINE__);
    chunker.on_batch_done(batch,no_sample);
    if(chunker.sequence(10).prefill_position()!=4||chunker.sequence(10).phase()!=SequencePhase::Prefill)return fail(__LINE__);
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{11}||batch.is_prefill[0]!=0||batch.token_positions[0]!=1)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> decode_sample{61};chunker.on_batch_done(batch,decode_sample);
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{10}||batch.token_positions[0]!=4||batch.scheduled_len[0]!=1||batch.sample_logits[0]!=1)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> final_prefill_sample{70};chunker.on_batch_done(batch,final_prefill_sample);
    if(chunker.sequence(10).phase()!=SequencePhase::Decode||chunker.sequence(10).decode_position()!=5)return fail(__LINE__);
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{11}||batch.token_positions[0]!=2)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> eos11{151645};chunker.on_batch_done(batch,eos11);
    batch=chunker.next_batch();
    if(batch.seq_ids!=std::vector<SeqId>{10}||batch.token_positions[0]!=5)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> eos10{151643};chunker.on_batch_done(batch,eos10);
    if(chunker.take_finished(10)!=std::vector<TokenId>{70,151643}||chunker.take_finished(11)!=std::vector<TokenId>{60,61,151645})return fail(__LINE__);

    SchedulerContinuous legacy(eos,8,2,2,2,false);
    if(!throws<std::length_error>([&]{legacy.enqueue(Request{12,{1,2,3},1});}))return fail(__LINE__);
    SchedulerContinuous bounded(eos,8,1,1,2);
    if(!throws<std::length_error>([&]{bounded.enqueue(Request{6,{1,2,3},1});})||bounded.active_sequences()!=0)return fail(__LINE__);
    bounded.enqueue(Request{6,{1,2},1});
    if(!throws<std::length_error>([&]{bounded.enqueue(Request{7,{2},1});})||bounded.active_sequences()!=1)return fail(__LINE__);
    batch=bounded.next_batch();
    if(batch.scheduled_len[0]!=2)return fail(__LINE__);
    const std::array<std::optional<TokenId>,1> last{61};bounded.on_batch_done(batch,last);
    if(bounded.take_finished(6)!=std::vector<TokenId>{61})return fail(__LINE__);
}
