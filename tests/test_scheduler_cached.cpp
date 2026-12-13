#include "scheduler_continuous.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace leaf;
const std::vector<TokenId> eos{151645,151643};
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class Error,class F> void expect_error(F&& action,const char* message){
    try{std::forward<F>(action)();}catch(const Error&){return;}
    catch(const std::exception& error){throw std::runtime_error(std::string(message)+": wrong exception: "+error.what());}
    throw std::runtime_error(std::string(message)+": accepted invalid operation");
}
std::vector<TokenId> prompt(std::size_t length){
    std::vector<TokenId> result(length);
    for(std::size_t i=0;i<length;++i)result[i]=static_cast<TokenId>(i+1);
    return result;
}
void one(const Batch& batch,SeqId id,Pos position,std::int32_t length,bool prefill,bool sample){
    require(batch.seq_ids==std::vector<SeqId>{id}&&batch.token_positions==std::vector<Pos>{position}&&
            batch.scheduled_len==std::vector<std::int32_t>{length}&&
            batch.is_prefill==std::vector<std::uint8_t>{static_cast<std::uint8_t>(prefill)}&&
            batch.sample_logits==std::vector<std::uint8_t>{static_cast<std::uint8_t>(sample)}&&batch.external_blocks.empty(),
            "cached batch row differs from absolute-position contract");
}
void done(SchedulerContinuous& scheduler,const Batch& batch,std::initializer_list<std::optional<TokenId>> samples){
    scheduler.on_batch_done(batch,{samples.begin(),samples.size()});
}
void sequence_contract(){
    const auto ids=prompt(33);Sequence sequence(1,ids,5,eos,64);
    const auto unchanged=[&]{
        require(sequence.phase()==SequencePhase::Prefill&&sequence.prefill_position()==0&&
                sequence.prefill_tokens().size()==33&&sequence.context_length()==33&&
                sequence.remaining_generation()==5&&sequence.generated_tokens().empty()&&
                std::ranges::equal(sequence.prompt_tokens(),ids),"invalid cached prefix mutated fresh sequence");
    };
    expect_error<std::invalid_argument>([&]{sequence.accept_cached_prefix(-16,16);},"negative prefix");unchanged();
    expect_error<std::invalid_argument>([&]{sequence.accept_cached_prefix(0,0);},"zero block size");unchanged();
    expect_error<std::invalid_argument>([&]{sequence.accept_cached_prefix(17,16);},"unaligned prefix");unchanged();
    expect_error<std::invalid_argument>([&]{sequence.accept_cached_prefix(33,1);},"whole prompt cached");unchanged();
    expect_error<std::invalid_argument>([&]{sequence.accept_cached_prefix(std::numeric_limits<Pos>::max(),16);},"overflow-sized prefix");unchanged();
    sequence.accept_cached_prefix(0,16);unchanged(); // A miss consumes neither sample nor generation budget.
    sequence.accept_cached_prefix(32,16);
    require(sequence.prefill_position()==32&&sequence.prefill_tokens().size()==1&&sequence.prefill_tokens()[0]==33&&
            sequence.context_length()==33&&sequence.remaining_generation()==5&&sequence.generated_tokens().empty(),
            "prefix acknowledgement changed tokens, context or generation budget");
    expect_error<std::logic_error>([&]{sequence.accept_cached_prefix(0,16);},"second acknowledgement after positive prefix");
    require(sequence.prefill_position()==32,"second acknowledgement changed cursor");
    sequence.commit_prefill_chunk(1,TokenId{40});
    require(sequence.phase()==SequencePhase::Decode&&sequence.decode_position()==33&&
            sequence.decode_input()==40&&sequence.context_length()==34&&sequence.remaining_generation()==4,
            "cached final prompt token did not transition to decode");
    expect_error<std::logic_error>([&]{sequence.accept_cached_prefix(0,16);},"cached prefix after sampling");
    sequence.commit_decode_sample(151645);
    require(sequence.finished()&&std::ranges::equal(sequence.generated_tokens(),std::array<TokenId,2>{40,151645}),"cached sequence EOS missing");
    expect_error<std::logic_error>([&]{sequence.accept_cached_prefix(0,16);},"cached prefix after EOS");

    Sequence chunk(2,prompt(21),2,eos,64);chunk.accept_cached_prefix(16,16);chunk.commit_prefill_chunk(2,std::nullopt);
    expect_error<std::logic_error>([&]{chunk.accept_cached_prefix(16,16);},"rebind after partial chunk");
    require(chunk.prefill_position()==18&&chunk.remaining_generation()==2&&chunk.generated_tokens().empty(),"failed chunk rebind mutated state");
    Sequence boundary(3,prompt(2047),1,eos);boundary.accept_cached_prefix(2032,16);
    require(boundary.prefill_position()==2032&&boundary.prefill_tokens().size()==15&&boundary.context_length()==2047&&
            boundary.remaining_generation()==1,"cached prefix changed full-context budget");
    boundary.commit_prefill_chunk(15,TokenId{50});
    require(boundary.finished()&&boundary.context_length()==2048&&boundary.remaining_generation()==0,"2048 context completion failed");
    Sequence zero(4,{1},0,eos);expect_error<std::logic_error>([&]{zero.accept_cached_prefix(0,16);},"finished zero-budget Sequence accepted prefix");
    std::cout<<"Sequence cached prefix validation, miss, budget, chunk rejection, EOS and 2048 context passed\n";
}
void nonchunked_suffix_admission(){
    SchedulerContinuous scheduler(eos,64,2,2,16,false);
    const auto long_prompt=prompt(33);
    expect_error<std::length_error>([&]{scheduler.enqueue({10,long_prompt,5});},"legacy full prompt must exceed batch budget");
    expect_error<std::length_error>([&]{scheduler.enqueue_cached({10,long_prompt,5},0,16);},"cached miss bypassed batch budget");
    expect_error<std::length_error>([&]{scheduler.enqueue_cached({10,long_prompt,5},16,16);},"oversized remaining suffix accepted");
    expect_error<std::invalid_argument>([&]{scheduler.enqueue_cached({10,long_prompt,5},31,16);},"unaligned cached admission");
    expect_error<std::invalid_argument>([&]{scheduler.enqueue_cached({10,long_prompt,5},33,1);},"full-prompt cached admission");
    expect_error<std::invalid_argument>([&]{scheduler.enqueue_cached({10,long_prompt,5},0,0);},"cached admission zero block size");
    require(scheduler.active_sequences()==0&&!scheduler.has_pending(),"invalid cached admission retained ID or ready state");
    scheduler.enqueue_cached({10,long_prompt,5},32,16); // Reuses the rejected ID.
    auto work=scheduler.next_batch();one(work,10,32,1,true,true);
    done(scheduler,work,{60});
    require(scheduler.sequence(10).decode_position()==33&&scheduler.sequence(10).remaining_generation()==4,"prefill sample spent wrong budget");
    for(Pos position=33;position<=36;++position){
        work=scheduler.next_batch();one(work,10,position,1,false,true);
        done(scheduler,work,{static_cast<TokenId>(position+28)});
    }
    require(!scheduler.has_pending()&&scheduler.take_finished(10)==std::vector<TokenId>({60,61,62,63,64}),"cached suffix budget output differs");
    scheduler.enqueue_cached({10,{7,8},1},0,16);work=scheduler.next_batch();one(work,10,0,2,true,true);
    done(scheduler,work,{151643});require(scheduler.take_finished(10)==std::vector<TokenId>{151643},"cached miss/EOS changed generation");
    std::cout<<"Nonchunked cached suffix admission, atomic rejects, absolute decode positions and miss passed\n";
}
void cached_chunks_rotate(){
    SchedulerContinuous scheduler(eos,64,3,1,2,true);
    scheduler.enqueue_cached({20,prompt(21),2},16,16);scheduler.enqueue({21,{7},3});
    auto work=scheduler.next_batch();one(work,20,16,2,true,false);
    expect_error<std::invalid_argument>([&]{done(scheduler,work,{99});},"intermediate cached chunk sampled");
    auto altered=work;altered.token_positions[0]=0;
    expect_error<std::invalid_argument>([&]{done(scheduler,altered,{std::nullopt});},"malformed cached completion accepted");
    require(scheduler.sequence(20).prefill_position()==16&&scheduler.sequence(20).remaining_generation()==2,
            "invalid completion advanced cached cursor");
    done(scheduler,work,{std::nullopt});
    expect_error<std::invalid_argument>([&]{done(scheduler,work,{std::nullopt});},"cached chunk committed twice");
    work=scheduler.next_batch();one(work,21,0,1,true,true);done(scheduler,work,{70});
    work=scheduler.next_batch();one(work,20,18,2,true,false);done(scheduler,work,{std::nullopt});
    require(scheduler.sequence(20).prefill_position()==20&&scheduler.sequence(20).remaining_generation()==2&&
            scheduler.sequence(20).generated_tokens().empty(),"cached chunk consumed generation budget");
    work=scheduler.next_batch();one(work,21,1,1,false,true);done(scheduler,work,{71});
    work=scheduler.next_batch();one(work,20,20,1,true,true);done(scheduler,work,{80});
    work=scheduler.next_batch();one(work,21,2,1,false,true);done(scheduler,work,{151645});
    work=scheduler.next_batch();one(work,20,21,1,false,true);done(scheduler,work,{151643});
    require(scheduler.take_finished(20)==std::vector<TokenId>({80,151643})&&
            scheduler.take_finished(21)==std::vector<TokenId>({70,71,151645})&&!scheduler.has_pending(),
            "cached chunk/decode rotation changed result order");
    std::cout<<"Cached 2+2+1 suffix chunks, completion atomicity and round-robin decode fairness passed\n";
}
void outstanding_mixed_and_ownership(){
    SchedulerContinuous scheduler(eos,64,2,2,3,false);
    scheduler.enqueue({30,{7,8},3});auto outstanding=scheduler.next_batch();one(outstanding,30,0,2,true,true);
    scheduler.enqueue_cached({31,prompt(33),1},32,16);
    expect_error<std::invalid_argument>([&]{scheduler.enqueue_cached({30,{1},1},0,16);},"outstanding ID rebound");
    expect_error<std::invalid_argument>([&]{scheduler.enqueue_cached({31,prompt(33),1},32,16);},"queued cached ID rebound");
    expect_error<std::length_error>([&]{scheduler.enqueue_cached({32,{1},1},0,16);},"cached admission ignored active cap");
    expect_error<std::logic_error>([&]{(void)scheduler.next_batch();},"cached arrival replaced outstanding batch");
    expect_error<std::logic_error>([&]{scheduler.cancel(30);},"outstanding work cancelled");
    require(scheduler.sequence(30).prefill_position()==0&&scheduler.sequence(31).prefill_position()==32,
            "admission mutated outstanding state");
    done(scheduler,outstanding,{90});
    auto work=scheduler.next_batch();
    require(work.seq_ids==std::vector<SeqId>({31,30})&&work.token_positions==std::vector<Pos>({32,2})&&
            work.scheduled_len==std::vector<std::int32_t>({1,1})&&work.is_prefill==std::vector<std::uint8_t>({1,0})&&
            work.sample_logits==std::vector<std::uint8_t>({1,1}),"new cached tail did not mix with requeued decode");
    expect_error<std::invalid_argument>([&]{done(scheduler,work,{100,std::nullopt});},"invalid mixed completion accepted");
    require(scheduler.sequence(31).prefill_position()==32&&scheduler.sequence(31).generated_tokens().empty()&&
            scheduler.sequence(30).decode_position()==2&&scheduler.sequence(30).remaining_generation()==2,
            "mixed validation committed an earlier valid row");
    done(scheduler,work,{100,91});
    require(scheduler.active_sequences()==2&&scheduler.sequence(31).finished(),"finished cached result lost ownership");
    expect_error<std::length_error>([&]{scheduler.enqueue_cached({32,{1},0},0,16);},"uncollected finished slot reused");
    require(scheduler.take_finished(31)==std::vector<TokenId>{100},"cached one-token result differs");
    expect_error<std::logic_error>([&]{scheduler.enqueue_cached({32,prompt(17),0},16,16);},"zero-budget cached prefix accepted");
    expect_error<std::invalid_argument>([&]{scheduler.enqueue_cached({32,{1},0},0,0);},"zero-budget zero block size accepted");
    require(scheduler.active_sequences()==1,"failed zero-budget admission retained ID");
    scheduler.enqueue_cached({32,prompt(17),0},0,16);
    require(scheduler.sequence(32).finished()&&scheduler.active_sequences()==2&&scheduler.take_finished(32).empty(),
            "zero-budget miss was not immediately collectable");
    scheduler.enqueue_cached({33,prompt(17),1},16,16);scheduler.cancel(33);
    require(scheduler.active_sequences()==1,"cancel retained cached sequence slot");
    scheduler.enqueue_cached({33,prompt(17),1},16,16);work=scheduler.next_batch();
    require(work.seq_ids==std::vector<SeqId>({30,33})&&work.token_positions==std::vector<Pos>({3,16}),
            "cancel/re-admission changed absolute positions or ready order");
    done(scheduler,work,{151643,151645});
    require(scheduler.take_finished(30)==std::vector<TokenId>({90,91,151643})&&
            scheduler.take_finished(33)==std::vector<TokenId>{151645}&&scheduler.active_sequences()==0&&!scheduler.has_pending(),
            "mixed cached requests did not drain");
    std::cout<<"Outstanding cached arrivals, mixed absolute rows, capacity, zero budget and cancel/reuse passed\n";
}
}
int main(){
    try{sequence_contract();nonchunked_suffix_admission();cached_chunks_rotate();outstanding_mixed_and_ownership();}
    catch(const std::exception& error){std::cerr<<"Cached admission test failed: "<<error.what()<<'\n';return 1;}
}
