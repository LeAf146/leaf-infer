#include "sampler_cuda.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace leaf::cuda {
namespace {
void check(cudaError_t s,const char* op){if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));}
__global__ void greedy_kernel(const float* logits,TokenId* output,std::size_t batch,std::size_t vocab){
 __shared__ float best_values[256];__shared__ std::int32_t best_ids[256];
 const auto row=static_cast<std::size_t>(blockIdx.x);
 float local_best=-3.402823466e+38F;std::int32_t local_id=0;
 for(std::size_t col=threadIdx.x;col<vocab;col+=blockDim.x){
  float value=logits[row*vocab+col];if(isnan(value))value=-3.402823466e+38F;
  if(value>local_best||(value==local_best&&static_cast<std::int32_t>(col)<local_id)){
   local_best=value;local_id=static_cast<std::int32_t>(col);
  }
 }
 best_values[threadIdx.x]=local_best;best_ids[threadIdx.x]=local_id;__syncthreads();
 for(unsigned stride=blockDim.x/2;stride>0;stride>>=1){
  if(threadIdx.x<stride){const auto other=best_values[threadIdx.x+stride];const auto other_id=best_ids[threadIdx.x+stride];
   if(other>best_values[threadIdx.x]||(other==best_values[threadIdx.x]&&other_id<best_ids[threadIdx.x])){
    best_values[threadIdx.x]=other;best_ids[threadIdx.x]=other_id;
   }
  }
  __syncthreads();
 }
 if(threadIdx.x==0)output[row]=best_ids[0];
}
bool overlaps(const void*a,std::size_t as,const void*b,std::size_t bs){
 const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);return x<=y?y-x<as:x-y<bs;
}
}
void greedy(const Tensor& logits,Tensor& token_ids,cudaStream_t stream){
 if(logits.device.backend!=Backend::CUDA||logits.device.index<0||logits.dtype!=DType::F32||logits.quant||
    logits.shape.size()!=2||logits.shape[0]<=0||logits.shape[1]<=0||
    logits.shape[1]>std::numeric_limits<TokenId>::max()||!logits.data)
  throw std::invalid_argument("CUDA greedy expects FP32 [batch,vocab]");
 const std::int64_t expected[]{logits.shape[0]};
 if(token_ids.device!=logits.device||token_ids.dtype!=DType::I32||token_ids.quant||
    !std::ranges::equal(token_ids.shape,expected)||!token_ids.data||
    reinterpret_cast<std::uintptr_t>(token_ids.data)%alignof(TokenId))
  throw std::invalid_argument("CUDA greedy output must be I32 [batch]");
 const auto input_bytes=tensor_byte_size(logits.dtype,logits.shape),output_bytes=tensor_byte_size(token_ids.dtype,token_ids.shape);
 if(overlaps(logits.data,input_bytes,token_ids.data,output_bytes))throw std::invalid_argument("greedy buffers overlap");
 int current=-1;check(cudaGetDevice(&current),"cudaGetDevice");if(current!=logits.device.index)throw std::invalid_argument("CUDA greedy device is not current");
 const auto batch=static_cast<std::size_t>(logits.shape[0]),vocab=static_cast<std::size_t>(logits.shape[1]);
 if(batch>std::numeric_limits<unsigned>::max())throw std::overflow_error("CUDA greedy batch grid overflow");
 greedy_kernel<<<static_cast<unsigned>(batch),256,0,stream>>>(static_cast<const float*>(logits.data),
  static_cast<TokenId*>(token_ids.data),batch,vocab);
 check(cudaGetLastError(),"greedy launch");
}
} // namespace leaf::cuda
