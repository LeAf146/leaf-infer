#include "model_weights_cuda.h"
#include "ops_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
std::size_t weight_bytes(const leaf::safetensors::TensorView& w){return w.bytes.size();}
}
int main(int argc,char**argv){
 if(argc!=2)return 2;
 try{
  check(cudaSetDevice(0));cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  {
   const std::filesystem::path dir(argv[1]);
   const auto config=leaf::load_qwen3_config(dir);
   const leaf::MappedModelWeights host(dir/"model.safetensors",config);
   leaf::CudaModelWeights device(host.weights(),0,stream);
   const auto& w=device.weights();
   if(w.layers.size()!=28||&w.embedding!=&w.lm_head()||w.embedding.dtype!=leaf::DType::BF16||
      w.embedding.shape!=std::vector<std::int64_t>{151936,1024})return 1;
   std::size_t expected=weight_bytes(host.weights().embedding)+weight_bytes(host.weights().final_norm);
   for(const auto& l:host.weights().layers){
    expected+=weight_bytes(l.input_norm)+weight_bytes(l.q_proj)+weight_bytes(l.k_proj)+weight_bytes(l.v_proj)+
      weight_bytes(l.q_norm)+weight_bytes(l.k_norm)+weight_bytes(l.o_proj)+weight_bytes(l.post_attention_norm)+
      weight_bytes(l.gate_proj)+weight_bytes(l.up_proj)+weight_bytes(l.down_proj);
   }
   if(device.bytes()!=expected)return 1;
   const auto compare=[&](const leaf::safetensors::TensorView& src,const leaf::DeviceWeight& dst){
    std::array<std::byte,32> got{};const auto n=std::min(got.size(),src.bytes.size());
    check(cudaMemcpyAsync(got.data(),dst.data,n,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
    return std::equal(got.begin(),got.begin()+n,src.bytes.begin());
   };
   if(!compare(host.weights().embedding,w.embedding)||!compare(host.weights().layers[27].q_proj,w.layers[27].q_proj)||
      !compare(host.weights().layers[27].down_proj,w.layers[27].down_proj))return 1;
   const auto embedding_view=w.embedding.tensor(0);
   constexpr std::array<leaf::TokenId,6> ids{0,1,151645,151935,-1,151936};
   void *device_ids=nullptr,*device_output=nullptr;
   check(cudaMalloc(&device_ids,sizeof(ids)));
   constexpr std::int64_t id_shape[]{6},output_shape[]{6,1024};
   check(cudaMalloc(&device_output,6*1024*sizeof(__nv_bfloat16)));
   check(cudaMemcpyAsync(device_ids,ids.data(),sizeof(ids),cudaMemcpyHostToDevice,stream));
   const leaf::Tensor id_tensor{device_ids,leaf::DType::I32,id_shape,{leaf::Backend::CUDA,0}};
   leaf::Tensor output_tensor{device_output,leaf::DType::BF16,output_shape,{leaf::Backend::CUDA,0}};
   leaf::cuda::embedding_lookup(embedding_view,id_tensor,output_tensor,stream);
   std::array<std::byte,6*1024*sizeof(__nv_bfloat16)> gathered{};
   check(cudaMemcpyAsync(gathered.data(),device_output,gathered.size(),cudaMemcpyDeviceToHost,stream));
   check(cudaStreamSynchronize(stream));
   for(std::size_t row=0;row<4;++row){
    const auto source=host.weights().embedding.bytes.data()+static_cast<std::size_t>(ids[row])*1024*sizeof(__nv_bfloat16);
    if(std::memcmp(gathered.data()+row*1024*sizeof(__nv_bfloat16),source,1024*sizeof(__nv_bfloat16))!=0)return 1;
   }
   for(std::size_t i=4*1024*sizeof(__nv_bfloat16);i<gathered.size();++i)if(gathered[i]!=std::byte{0})return 1;
   check(cudaFree(device_ids));check(cudaFree(device_output));
   const auto embedding_ptr=w.embedding.data;
   leaf::CudaModelWeights moved(std::move(device));
   if(moved.bytes()!=expected||moved.weights().embedding.data!=embedding_ptr)return 1;
   std::cout<<"Uploaded "<<moved.bytes()<<" bytes across 28 layers\n";
  }
  check(cudaStreamDestroy(stream));
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
