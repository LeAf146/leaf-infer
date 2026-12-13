#include "engine_cuda.h"
#include "json.h"
#include "mapped_file.h"
#include "kv_cache_paged_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <memory>
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
void check(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
std::vector<leaf::TokenId> token_ids(const leaf::json::Value&value){
 std::vector<leaf::TokenId> result;
 for(const auto&v:std::get<leaf::json::Value::Array>(value.data))result.push_back(static_cast<leaf::TokenId>(std::get<std::uint64_t>(v.data)));
 return result;
}
class Buffer{
public:explicit Buffer(std::size_t bytes){check(cudaMalloc(&data_,bytes));}~Buffer(){if(data_)cudaFree(data_);}void*get()const{return data_;}
private:void*data_=nullptr;
};
}
template<class Executor>
int run_reference(int argc,char**argv,const char* residual_mode){
 if(argc!=5&&argc!=6&&argc!=7)return 2;
 const bool paged=argc==7;
 if(paged&&std::string_view(argv[6])!="paged")return 2;
 std::size_t chunk_size=0;
 if(argc>=6){
  const std::string_view value(argv[5]);
  const auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),chunk_size);
  if(error!=std::errc{}||end!=value.data()+value.size()||chunk_size==0||chunk_size>2048)return 2;
 }
 try{
  using namespace leaf;const std::filesystem::path model_dir(argv[1]);
  const MappedFile metadata_file(argv[3]);const auto meta_bytes=metadata_file.bytes();
  const auto document=json::parse({reinterpret_cast<const char*>(meta_bytes.data()),meta_bytes.size()});
  const auto&meta=std::get<json::Value::Object>(document.data);
  const auto prompt=std::get<std::string>(meta.at("prompt").data);
  const auto torch_version=std::get<std::string>(meta.at("torch_version").data);
  const auto transformers_version=std::get<std::string>(meta.at("transformers_version").data);
  const auto tokenizers_version=std::get<std::string>(meta.at("tokenizers_version").data);
  if(std::get<std::string>(meta.at("model_type").data)!="qwen3")throw std::runtime_error("reference model type is not Qwen3");
  const auto fixture_type=meta.contains("fixture_type")?std::get<std::string>(meta.at("fixture_type").data):std::string{};
  const bool context_only=fixture_type=="full_context_prefill_logits_only";
  const auto prompt_ids=token_ids(meta.at("prompt_ids"));const auto expected_ids=token_ids(meta.at("generated_ids"));
  const auto expected_next=context_only?static_cast<TokenId>(std::get<std::uint64_t>(meta.at("expected_next_token").data)):-1;
  std::vector<float> expected_margins;
  for(const auto&v:std::get<json::Value::Array>(meta.at("top1_margins").data))expected_margins.push_back(static_cast<float>(std::get<double>(v.data)));
  const auto vocab=std::get<std::uint64_t>(meta.at("vocab_size").data);
  const auto steps=std::get<std::uint64_t>(meta.at("steps").data);
  const bool output_shape_ok=context_only?(steps==1&&expected_ids.empty()&&prompt_ids.size()==static_cast<std::size_t>(Qwen3Config::context_limit)):expected_ids.size()==steps;
  if(prompt!=argv[2]||!output_shape_ok||expected_margins.size()!=steps||steps==0||prompt_ids.empty()||
     prompt_ids.size()>static_cast<std::size_t>(Qwen3Config::context_limit)||
     expected_ids.size()>static_cast<std::size_t>(Qwen3Config::context_limit)-prompt_ids.size())
   throw std::runtime_error("invalid or mismatched reference metadata");
  const auto ref_file=MappedFile(argv[4]);const auto ref=ref_file.bytes();
  if(ref.size()!=checked_multiply(checked_multiply(steps,static_cast<std::size_t>(vocab)),sizeof(float)))
   throw std::runtime_error("reference logits length mismatch");
  const auto config=load_qwen3_config(model_dir);const auto tokenizer=Tokenizer::load(model_dir/"tokenizer.json",config.vocab_size);
  if(vocab!=static_cast<std::uint64_t>(config.vocab_size)||(!context_only&&tokenizer.encode(prompt)!=prompt_ids))
   throw std::runtime_error("tokenizer IDs or vocabulary differ from reference");
  const MappedModelWeights host(model_dir/"model.safetensors",config);
  check(cudaSetDevice(0));cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  {
   const CudaModelWeights weights(host.weights(),0,stream);
   std::unique_ptr<KVCacheGroupCuda> kv;
   if(paged)kv=std::make_unique<KVCachePagedCuda>(config.num_hidden_layers,config.num_key_value_heads,
       config.head_dim,1,2048,128,DType::BF16,0,stream);
   else kv=std::make_unique<KVCacheCuda>(config.num_hidden_layers,config.num_key_value_heads,
       config.head_dim,1,2048,DType::BF16,0,stream);
   kv->prepare_sequence(1,static_cast<Pos>(prompt_ids.size()+expected_ids.size()));
   cuda::BlasContext blas(stream);Executor executor(config,weights.weights(),*kv,blas,2048);
   Buffer input_buffer(2048*sizeof(TokenId)),logits_buffer(static_cast<std::size_t>(config.vocab_size)*sizeof(float)),sample_buffer(sizeof(TokenId));
   std::vector<float> actual(static_cast<std::size_t>(config.vocab_size));TokenId sampled=-1;
   std::cout<<"reference residual="<<residual_mode<<" kv="<<(paged?"paged":"contiguous")<<" torch="<<torch_version<<" transformers="<<transformers_version<<" tokenizers="<<tokenizers_version;
   if(chunk_size)std::cout<<" prefill_chunk_size="<<chunk_size;
   std::cout<<'\n';
   double total_sq=0;float maximum=0,min_margin=std::numeric_limits<float>::infinity();
   for(std::size_t step=0;step<steps;++step){
    const std::vector<TokenId> input=step==0?prompt_ids:std::vector<TokenId>{expected_ids[step-1]};
    const std::int64_t logits_shape[]{1,config.vocab_size},sample_shape[]{1};
    Tensor logits{logits_buffer.get(),DType::F32,logits_shape,{Backend::CUDA,0}};
    Tensor sample{sample_buffer.get(),DType::I32,sample_shape,{Backend::CUDA,0}};
    const Pos position=step==0?0:static_cast<Pos>(prompt_ids.size()+step-1);
    if(step==0&&chunk_size){
     for(std::size_t cursor=0;cursor<input.size();){
      const auto length=std::min(chunk_size,input.size()-cursor);
      check(cudaMemcpyAsync(input_buffer.get(),input.data()+cursor,length*sizeof(TokenId),cudaMemcpyHostToDevice,stream));
      const std::int64_t chunk_shape[]{static_cast<std::int64_t>(length)};
      const Tensor chunk_ids{input_buffer.get(),DType::I32,chunk_shape,{Backend::CUDA,0}};
      Batch batch;batch.seq_ids={1};batch.token_positions={static_cast<Pos>(cursor)};
      batch.is_prefill={1};batch.scheduled_len={static_cast<std::int32_t>(length)};
      const bool final_chunk=cursor+length==input.size();batch.sample_logits={static_cast<std::uint8_t>(final_chunk)};
      std::array<Tensor,1> chunk_logits{final_chunk?logits:Tensor{}};
      const std::array<Tensor,1> chunk_inputs{chunk_ids};
      executor.forward_batch(batch,chunk_inputs,chunk_logits);
      cursor+=length;
     }
    }else{
     check(cudaMemcpyAsync(input_buffer.get(),input.data(),input.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream));
     const std::int64_t ids_shape[]{static_cast<std::int64_t>(input.size())};
     const Tensor ids{input_buffer.get(),DType::I32,ids_shape,{Backend::CUDA,0}};
     executor.forward_tokens(1,position,ids,logits);
    }
    cuda::greedy(logits,sample,stream);
    check(cudaMemcpyAsync(actual.data(),logits_buffer.get(),actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(&sampled,sample_buffer.get(),sizeof(sampled),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    const auto* expected=reinterpret_cast<const float*>(ref.data())+step*static_cast<std::size_t>(vocab);
    double step_sq=0;float step_max=0,ref_best=-std::numeric_limits<float>::infinity(),ref_second=ref_best;std::size_t ref_argmax=0;
    for(std::size_t i=0;i<actual.size();++i){
     if(!std::isfinite(actual[i])||!std::isfinite(expected[i]))throw std::runtime_error("nonfinite logit");
     const auto delta=std::abs(actual[i]-expected[i]);step_max=std::max(step_max,delta);step_sq+=delta*delta;
     if(delta>0.35F+0.01F*std::abs(expected[i]))throw std::runtime_error("logit exceeds BF16 parity tolerance at step "+std::to_string(step)+" id="+std::to_string(i));
     if(expected[i]>ref_best){ref_second=ref_best;ref_best=expected[i];ref_argmax=i;}else if(expected[i]>ref_second)ref_second=expected[i];
    }
    const float margin=ref_best-ref_second;
    if(std::abs(margin-expected_margins[step])>1e-3F)throw std::runtime_error("reference top1 margin metadata mismatch");
    min_margin=std::min(min_margin,margin);maximum=std::max(maximum,step_max);total_sq+=step_sq;
    const auto expected_token=context_only?expected_next:expected_ids[step];
    if(sampled!=expected_token||sampled!=static_cast<TokenId>(ref_argmax))
     throw std::runtime_error("greedy token mismatch at step "+std::to_string(step)+" expected="+std::to_string(expected_token)+" actual="+std::to_string(sampled));
    std::cout<<"step="<<step<<" token="<<sampled<<" max_abs="<<step_max<<" rmse="<<std::sqrt(step_sq/actual.size())<<" top1_margin="<<margin<<'\n';
   }
   const auto rms=std::sqrt(total_sq/(static_cast<double>(steps)*vocab));
   std::cout<<"Qwen3 reference token parity passed steps="<<steps<<" max_abs="<<maximum<<" global_rmse="<<rms<<" min_top1_margin="<<min_margin<<'\n';
   if(paged){
    auto& paged_kv=static_cast<KVCachePagedCuda&>(*kv);
    const auto expected_blocks=(prompt_ids.size()+static_cast<std::size_t>(steps)-1+15)/16;
    for(std::size_t layer=0;layer<static_cast<std::size_t>(config.num_hidden_layers);++layer)
     if(kv->layer(layer).num_blocks(1)!=expected_blocks)throw std::runtime_error("paged reference Group block count mismatch");
    if(paged_kv.free_blocks()+expected_blocks!=128)throw std::runtime_error("paged reference pool accounting mismatch");
    kv->release_sequence(1);
    if(paged_kv.free_blocks()!=128)throw std::runtime_error("paged reference pool did not fully recover");
    std::cout<<"paged Group layers="<<config.num_hidden_layers<<" mapped_blocks="<<expected_blocks<<" released_free_blocks="<<paged_kv.free_blocks()<<'\n';
   }
  }
  check(cudaStreamDestroy(stream));
  return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

int main(int argc,char** argv){
 bool flash=false,direct=false,borrowed=false,fast=false,fused=false;
 while(argc>=6){
  const std::string_view flag(argv[argc-1]);
  if(flag=="--flash"&&!flash&&!direct&&!borrowed)flash=true;
  else if(flag=="--flash-paged"&&!direct&&!flash&&!borrowed)direct=true;
  else if(flag=="--flash-borrowed"&&!borrowed&&!flash&&!direct)borrowed=true;
  else if(flag=="--flash-fast"&&!borrowed&&!flash&&!direct)borrowed=fast=true;
  else if(flag=="--fused-residual"&&!fused)fused=true;
  else break;
  --argc;
 }
 if(borrowed){
  if(argc==7)return 2; // no device-prefix borrowing from Paged KV
  if(fast){
   std::cout<<"attention=FLASH_FAST\n";
   using FastFused=leaf::CudaQwen3ExecutorT<leaf::ResidualNormMode::Fused,leaf::CudaAttentionMode::FlashFast>;
   if(fused)return run_reference<FastFused>(argc,argv,"fused");
   return run_reference<leaf::CudaQwen3FastFlashExecutor>(argc,argv,"separate");
  }
  std::cout<<"attention=FLASH_BORROWED\n";
  using Combined=leaf::CudaQwen3ExecutorT<leaf::ResidualNormMode::Fused,leaf::CudaAttentionMode::FlashBorrowed>;
  if(fused)return run_reference<Combined>(argc,argv,"fused");
  return run_reference<leaf::CudaQwen3BorrowedFlashExecutor>(argc,argv,"separate");
 }
 if(direct){
  if(argc!=7||std::string_view(argv[6])!="paged")return 2;
  std::cout<<"attention=FLASH_PAGED\n";
  using Combined=leaf::CudaQwen3ExecutorT<leaf::ResidualNormMode::Fused,leaf::CudaAttentionMode::FlashPaged>;
  if(fused)return run_reference<Combined>(argc,argv,"fused");
  return run_reference<leaf::CudaQwen3FlashPagedExecutor>(argc,argv,"separate");
 }
 std::cout<<"attention="<<(flash?"FLASH":"NAIVE")<<'\n';
 if(flash){
  using Combined=leaf::CudaQwen3ExecutorT<leaf::ResidualNormMode::Fused,leaf::CudaAttentionMode::Flash>;
  if(fused)return run_reference<Combined>(argc,argv,"fused");
  return run_reference<leaf::CudaQwen3FlashExecutor>(argc,argv,"separate");
 }
 if(fused)return run_reference<leaf::CudaQwen3FusedResidualExecutor>(argc,argv,"fused");
 return run_reference<leaf::CudaQwen3Executor>(argc,argv,"separate");
}
