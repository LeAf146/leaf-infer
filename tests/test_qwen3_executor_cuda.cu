#include "engine_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
struct DeviceBuffer{
 void* data=nullptr;explicit DeviceBuffer(std::size_t n){check(cudaMalloc(&data,n));}
 ~DeviceBuffer(){if(data)cudaFree(data);}
};
}
int main(int argc,char**argv){
 if(argc!=2)return 2;
 try{
  using namespace leaf;
  check(cudaSetDevice(0));cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  {
   const std::filesystem::path directory(argv[1]);
   const auto config=load_qwen3_config(directory);
   const auto tokenizer=Tokenizer::load(directory/"tokenizer.json",config.vocab_size);
   const auto prompt=tokenizer.encode("Hello.");
   if(prompt.empty()||prompt.size()+1>32)throw std::runtime_error("unexpected test prompt length");
   const MappedModelWeights host(directory/"model.safetensors",config);
   CudaModelWeights device_weights(host.weights(),0,stream);
   KVCacheCuda kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,1,32,DType::BF16,0,stream);
   kv.prepare_sequence(1,32);
   cuda::BlasContext blas(stream);
   CudaQwen3Executor executor(config,device_weights.weights(),kv,blas,32);

   DeviceBuffer device_ids(prompt.size()*sizeof(TokenId));
   DeviceBuffer device_logits(static_cast<std::size_t>(config.vocab_size)*sizeof(float));
   check(cudaMemcpyAsync(device_ids.data,prompt.data(),prompt.size()*sizeof(TokenId),cudaMemcpyHostToDevice,stream));
   const std::int64_t ids_shape[]{static_cast<std::int64_t>(prompt.size())},logit_shape[]{1,config.vocab_size};
   const Tensor ids{device_ids.data,DType::I32,ids_shape,{Backend::CUDA,0}};
   Tensor logits{device_logits.data,DType::F32,logit_shape,{Backend::CUDA,0}};
   executor.forward_tokens(1,0,ids,logits);
   std::vector<float> host_logits(static_cast<std::size_t>(config.vocab_size));
   check(cudaMemcpyAsync(host_logits.data(),device_logits.data,host_logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
   check(cudaStreamSynchronize(stream));
   if(!std::ranges::all_of(host_logits,[](float x){return std::isfinite(x);}))throw std::runtime_error("nonfinite prefill logits");
   const auto next=static_cast<TokenId>(std::ranges::max_element(host_logits)-host_logits.begin());
   if(next<0||next>=config.vocab_size)throw std::runtime_error("greedy ID outside vocabulary");
   std::cout<<"Qwen3 prefill tokens="<<prompt.size()<<" greedy="<<next<<" logit="<<host_logits[next]<<'\n';

   DeviceBuffer decode_id(sizeof(TokenId));
   check(cudaMemcpyAsync(decode_id.data,&next,sizeof(next),cudaMemcpyHostToDevice,stream));
   const std::int64_t decode_shape[]{1};
   const Tensor decode{decode_id.data,DType::I32,decode_shape,{Backend::CUDA,0}};
   executor.forward_tokens(1,static_cast<Pos>(prompt.size()),decode,logits);
   check(cudaMemcpyAsync(host_logits.data(),device_logits.data,host_logits.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
   check(cudaStreamSynchronize(stream));
   if(!std::ranges::all_of(host_logits,[](float x){return std::isfinite(x);}))throw std::runtime_error("nonfinite decode logits");
   for(std::size_t layer=0;layer<kv.layers();++layer)
     if(kv.layer(layer).num_blocks(1)==0)throw std::runtime_error("KV not committed for a model layer");
   std::cout<<"Qwen3 decode position="<<prompt.size()<<" complete\n";
  }
  check(cudaStreamDestroy(stream));
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
