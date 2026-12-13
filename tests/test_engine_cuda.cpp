#include "engine_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
}
int main(int argc,char**argv){
 if(argc!=2)return 2;
 try{
  check(cudaSetDevice(0));
  const std::filesystem::path directory(argv[1]);
  const auto config=leaf::load_qwen3_config(directory);
  const auto tokenizer=leaf::Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
  const leaf::MappedModelWeights host(directory/"model.safetensors",config);
  leaf::CudaModelWeights weights(host.weights(),0,cudaStreamPerThread);
  leaf::CudaQwen3Engine engine(config,weights.weights(),tokenizer,0,2,3,true);
  const auto no_output=engine.generate("Hello.",0);
   if(!no_output.empty())throw std::runtime_error("zero-token budget returned output");
   const auto generated=engine.generate("Hello.",2);
  const auto ids=tokenizer.encode(generated);
  if(ids.size()>2)throw std::runtime_error("generation budget exceeded");
  std::cout<<"Generated "<<ids.size()<<" visible token(s) within max_new_tokens=2\n";
   const auto second=engine.generate("Hi.",1);
   const auto second_ids=tokenizer.encode(second);
   if(second_ids.size()>1)throw std::runtime_error("second request generation budget exceeded");
   const auto hello_ids=tokenizer.encode("Hello.");
   const auto hi_ids=tokenizer.encode("Hi.");
   if(hello_ids.size()+hi_ids.size()<=3)throw std::runtime_error("test prompts do not exercise token-budget deferral");
   const std::array<leaf::Request,3> oversized{{{101,hello_ids,2},{102,hi_ids,1},{103,hello_ids,1}}};
   bool rejected=false;
   try{(void)engine.generate_batch(oversized);}catch(const std::length_error&){rejected=true;}
   if(!rejected)throw std::runtime_error("Engine accepted a request set above max_active_sequences");
   const std::array<leaf::Request,2> requests{{{101,hello_ids,2},{102,hi_ids,1}}};
   const auto outputs=engine.generate_batch(requests);
   if(outputs.size()!=2||outputs[0]!=ids||outputs[1]!=second_ids)
    throw std::runtime_error("continuous batch differs from serial FIFO reference outputs");
       const std::string long_prompt="Hello. Hi. Hello.";
    const auto long_prompt_ids=tokenizer.encode(long_prompt);
    if(long_prompt_ids.size()<=2)throw std::runtime_error("chunked prompt fixture does not exceed max_batch_tokens");
    const auto long_serial=tokenizer.encode(engine.generate(long_prompt,2));
    const auto short_serial=tokenizer.encode(engine.generate("Hi.",1));
    const std::array<leaf::Request,2> chunked_requests{{{105,long_prompt_ids,2},{106,hi_ids,1}}};
    const auto chunked_outputs=engine.generate_batch(chunked_requests);
    if(chunked_outputs.size()!=2||chunked_outputs[0]!=long_serial||chunked_outputs[1]!=short_serial)
     throw std::runtime_error("chunked Engine outputs differ from serial FIFO references");
    std::cout<<"Chunked Engine requests matched FIFO references for "<<long_prompt_ids.size()<<"-token long prompt\n";
    const std::array<leaf::Request,1> zero_budget{{{104,hello_ids,0}}};
   const auto empty_outputs=engine.generate_batch(zero_budget);
   if(empty_outputs.size()!=1||!empty_outputs[0].empty())throw std::runtime_error("continuous zero-budget request failed");
   const std::array<leaf::Request,1> hello_one_request{{{107,hello_ids,1}}};
    const auto hello_one=engine.generate_batch(hello_one_request).front();
    std::cout<<"Continuous mixed-stage batch matched serial outputs and released KV\n";
    engine.submit_request(leaf::Request{201,hello_ids,2});
    auto poll=engine.poll();
    if(!poll.batch_executed||!poll.completed.empty())throw std::runtime_error("online prefill did not remain active");
    bool premature_rejected=false;try{(void)engine.take_result(201);}catch(const std::logic_error&){premature_rejected=true;}
    if(!premature_rejected)throw std::runtime_error("online result available before completion");
    engine.submit_request(leaf::Request{202,hi_ids,1});
    engine.submit_request(leaf::Request{203,hello_ids,1}); // queued behind two active slots
    poll=engine.poll();
    if(!poll.batch_executed||poll.completed!=std::vector<leaf::SeqId>{201,202})
        throw std::runtime_error("online mixed decode/prefill completion mismatch");
    if(engine.take_result(201)!=ids||engine.take_result(202)!=second_ids)
        throw std::runtime_error("online active results differ from serial references");
    poll=engine.poll();
    if(!poll.batch_executed||poll.completed!=std::vector<leaf::SeqId>{203}||
       engine.take_result(203)!=hello_one||engine.has_online_requests())
        throw std::runtime_error("queued request did not promote after active capacity freed");
    poll=engine.poll();if(poll.batch_executed||!poll.completed.empty())throw std::runtime_error("idle poll ran work");
    engine.submit_request(leaf::Request{204,hi_ids,4});engine.cancel_request(204);
    if(engine.has_online_requests())throw std::runtime_error("cancel did not release online ownership");
    engine.submit_request(leaf::Request{204,hello_ids,1});poll=engine.poll();
    if(!poll.batch_executed||poll.completed!=std::vector<leaf::SeqId>{204}||engine.take_result(204)!=hello_one)
        throw std::runtime_error("cancel/re-admission lifecycle failed");
    engine.submit_request(leaf::Request{205,hello_ids,0});poll=engine.poll();
    if(poll.batch_executed||poll.completed!=std::vector<leaf::SeqId>{205}||!engine.take_result(205).empty())
        throw std::runtime_error("online zero-budget lifecycle failed");
    std::cout<<"Online submit/poll mixed batch, idle, cancel and KV reuse passed\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
