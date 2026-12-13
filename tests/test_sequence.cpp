#include "sequence.h"

#include <array>
#include <stdexcept>

namespace {
template<class Error,class F>bool throws(F&&f){try{f();}catch(const Error&){return true;}catch(...){}return false;}
}
int main(){
 using namespace leaf;
 const std::array<TokenId,2> eos{151645,151643};
 const std::vector<TokenId> eos_set(eos.begin(),eos.end());
 Sequence seq(9,{10,11,12},4,eos_set,8);
 if(seq.id()!=9||seq.phase()!=SequencePhase::Prefill||seq.context_length()!=3||seq.remaining_generation()!=4||seq.prefill_tokens().size()!=3||seq.prefill_tokens()[2]!=12)return 1;
 seq.commit_prefill_sample(20);
 if(seq.phase()!=SequencePhase::Decode||seq.context_length()!=4||seq.remaining_generation()!=3||seq.decode_input()!=20||seq.decode_position()!=3)return 1;
 seq.commit_decode_sample(21);
 if(seq.decode_input()!=21||seq.decode_position()!=4||seq.context_length()!=5)return 1;
 seq.commit_decode_sample(22);
 if(seq.decode_position()!=5||seq.remaining_generation()!=1)return 1;
 seq.commit_decode_sample(23);
 if(!seq.finished()||seq.generated_tokens().size()!=4||seq.remaining_generation()!=0)return 1;
 if(!throws<std::logic_error>([&]{(void)seq.decode_input();})||!throws<std::logic_error>([&]{seq.commit_decode_sample(1);}))return 1;
 Sequence eos_stop(10,{1},8,eos_set,9);eos_stop.commit_prefill_sample(151643);
 if(!eos_stop.finished()||eos_stop.generated_tokens().back()!=151643)return 1;
 Sequence other_eos(11,{1},8,eos_set,9);other_eos.commit_prefill_sample(2);other_eos.commit_decode_sample(151645);
 if(!other_eos.finished())return 1;
 Sequence no_generation(12,{1},0,eos_set,1);
 if(!no_generation.finished()||no_generation.remaining_generation()!=0)return 1;
 Sequence exact_context(13,{1,2,3},2,eos_set,5);
 if(exact_context.phase()!=SequencePhase::Prefill)return 1;
 if(!throws<std::length_error>([&]{Sequence bad(1,{1,2},2,eos_set,3);})||
    !throws<std::invalid_argument>([&]{Sequence bad(1,{},1,eos_set,8);})||
    !throws<std::invalid_argument>([&]{Sequence bad(1,{1},-1,eos_set,8);})||
    !throws<std::invalid_argument>([&]{Sequence bad(1,{1},1,{},8);})||
    !throws<std::invalid_argument>([&]{Sequence bad(1,{1},1,{7,7},8);}))return 1;
 Sequence failed_forward(14,{4,5},2,eos_set,8);
 if(failed_forward.phase()!=SequencePhase::Prefill||failed_forward.context_length()!=2)return 1;
 failed_forward.commit_prefill_sample(6);
 if(failed_forward.decode_position()!=2)return 1;
 Sequence chunked(15,{1,2,3,4,5},3,eos_set,8);
 if(chunked.prefill_position()!=0||chunked.prefill_tokens().size()!=5)return 1;
 if(!throws<std::invalid_argument>([&]{chunked.commit_prefill_chunk(2,7);})||chunked.prefill_position()!=0)return 1;
 chunked.commit_prefill_chunk(2,std::nullopt);
 if(chunked.phase()!=SequencePhase::Prefill||chunked.prefill_position()!=2||chunked.prefill_tokens().size()!=3||chunked.prefill_tokens()[0]!=3)return 1;
 if(!throws<std::invalid_argument>([&]{chunked.commit_prefill_chunk(3,std::nullopt);})||chunked.prefill_position()!=2)return 1;
 chunked.commit_prefill_chunk(2,std::nullopt);
 if(chunked.prefill_position()!=4||chunked.prefill_tokens().size()!=1)return 1;
 chunked.commit_prefill_chunk(1,60);
 if(chunked.phase()!=SequencePhase::Decode||chunked.decode_position()!=5||chunked.decode_input()!=60)return 1;
 if(!throws<std::logic_error>([&]{chunked.commit_prefill_chunk(1,61);})||
    !throws<std::invalid_argument>([&]{Sequence empty_chunk(16,{1,2},1,eos_set,8);empty_chunk.commit_prefill_chunk(0,std::nullopt);}))return 1;
}
