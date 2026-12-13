#include "sampler_cuda.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace { void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));} }
int main(){
 try{
  check(cudaSetDevice(0));cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  constexpr std::int64_t shape[]{4,6},out_shape[]{4};
  const auto nan=std::numeric_limits<float>::quiet_NaN();
  const std::array<float,24> values{
   0,1,5,5,2,-1,nan,-4,nan,-2,-3,-5,-std::numeric_limits<float>::infinity(),-9,-3,-3,-8,-7,nan,nan,nan,nan,nan,nan};
  void *input=nullptr,*output=nullptr;check(cudaMalloc(&input,sizeof(values)));check(cudaMalloc(&output,4*sizeof(leaf::TokenId)));
  check(cudaMemcpyAsync(input,values.data(),sizeof(values),cudaMemcpyHostToDevice,stream));
  const leaf::Tensor logits{input,leaf::DType::F32,shape,{leaf::Backend::CUDA,0}};
  leaf::Tensor ids{output,leaf::DType::I32,out_shape,{leaf::Backend::CUDA,0}};
  leaf::cuda::greedy(logits,ids,stream);
  std::array<leaf::TokenId,4> got{};check(cudaMemcpyAsync(got.data(),output,sizeof(got),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
  check(cudaFree(input));check(cudaFree(output));check(cudaStreamDestroy(stream));
  return got==std::array<leaf::TokenId,4>{2,3,2,0}?0:1;
 }catch(...){return 1;}
}
