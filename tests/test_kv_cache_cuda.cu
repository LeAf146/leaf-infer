#include "kv_cache_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
}
int main(){
 try{
  check(cudaSetDevice(0));cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  {
   leaf::KVCacheCuda cache(2,2,3,2,17,leaf::DType::BF16,0,stream,16);
   cache.prepare_sequence(5,17);
   const std::int64_t in_shape[]{3,2,3},out_shape[]{3,2,3};
   std::array<__nv_bfloat16,18> hk{},hv{},gk{},gv{};
   for(int i=0;i<18;++i){hk[i]=__float2bfloat16(static_cast<float>(100+i));hv[i]=__float2bfloat16(static_cast<float>(200+i));}
   void *dk=nullptr,*dv=nullptr,*dok=nullptr,*dov=nullptr;
   check(cudaMalloc(&dk,sizeof(hk)));check(cudaMalloc(&dv,sizeof(hv)));
   check(cudaMalloc(&dok,sizeof(gk)));check(cudaMalloc(&dov,sizeof(gv)));
   check(cudaMemcpyAsync(dk,hk.data(),sizeof(hk),cudaMemcpyHostToDevice,stream));
   check(cudaMemcpyAsync(dv,hv.data(),sizeof(hv),cudaMemcpyHostToDevice,stream));
   const leaf::Tensor k{dk,leaf::DType::BF16,in_shape,{leaf::Backend::CUDA,0}},v{dv,leaf::DType::BF16,in_shape,{leaf::Backend::CUDA,0}};
   auto& layer=cache.layer(0);
   layer.append(5,0,k,v);
   if(layer.num_blocks(5)!=1)return 1;
   leaf::Tensor outk{dok,leaf::DType::BF16,out_shape,{leaf::Backend::CUDA,0}},outv{dov,leaf::DType::BF16,out_shape,{leaf::Backend::CUDA,0}};
   layer.gather(5,3,outk,outv);
   check(cudaMemcpyAsync(gk.data(),dok,sizeof(gk),cudaMemcpyDeviceToHost,stream));
   check(cudaMemcpyAsync(gv.data(),dov,sizeof(gv),cudaMemcpyDeviceToHost,stream));
   check(cudaStreamSynchronize(stream));
   for(int i=0;i<18;++i)if(__bfloat162float(gk[i])!=100+i||__bfloat162float(gv[i])!=200+i)return 1;
   bool position_error=false;
   try{layer.append(5,0,k,v);}catch(const std::invalid_argument&){position_error=true;}
   if(!position_error)return 1;
   bool gather_error=false;
   try{layer.gather(5,4,outk,outv);}catch(const std::invalid_argument&){gather_error=true;}
   if(!gather_error)return 1;
   check(cudaFree(dk));check(cudaFree(dv));check(cudaFree(dok));check(cudaFree(dov));
  }
  check(cudaStreamDestroy(stream));
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
