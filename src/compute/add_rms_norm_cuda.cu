#include "ops_cuda.h"
#include "pointwise_detail.h"
#include "rms_norm_detail.h"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace leaf::cuda {
namespace {
bool overlaps(const void* a,std::size_t as,const void* b,std::size_t bs){
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y?y-x<as:x-y<bs;
}
template<class T>
__global__ void fused_kernel(const T* a,const T* b,const T* weight,T* residual,T* output,
                             std::size_t rows,std::size_t width,float epsilon){
    __shared__ float sums[256];
    for(std::size_t row=blockIdx.x;row<rows;row+=gridDim.x){
        const auto base=row*width;
        float sum=0;
        for(std::size_t col=threadIdx.x;col<width;col+=blockDim.x){
            const T rounded=static_cast<T>(static_cast<float>(a[base+col])+static_cast<float>(b[base+col]));
            residual[base+col]=rounded;
            const float value=static_cast<float>(rounded);
            sum+=value*value;
        }
        sums[threadIdx.x]=sum;
        __syncthreads();
        for(unsigned stride=blockDim.x/2;stride;stride/=2){
            if(threadIdx.x<stride)sums[threadIdx.x]+=sums[threadIdx.x+stride];
            __syncthreads();
        }
        const float scale=rsqrtf(sums[0]/static_cast<float>(width)+epsilon);
        for(std::size_t col=threadIdx.x;col<width;col+=blockDim.x)
            output[base+col]=static_cast<T>(static_cast<float>(residual[base+col])*scale*static_cast<float>(weight[col]));
        __syncthreads();
    }
}
}
void add_rms_norm(const Tensor& a,const Tensor& b,const Tensor& weight,float epsilon,
                  Tensor& residual,Tensor& output,cudaStream_t stream){
    if(a.device.backend!=Backend::CUDA||a.device.index<0||(a.dtype!=DType::F32&&a.dtype!=DType::BF16))
        throw std::invalid_argument("fused add RMSNorm requires CUDA FP32/BF16");
    (void)detail::check_pointwise(a,b,residual,a.device);
    const auto [rows,width]=detail::check_rms_norm(residual,weight,output,epsilon,a.device);
    const auto bytes=tensor_byte_size(a.dtype,a.shape),weight_bytes=tensor_byte_size(weight.dtype,weight.shape);
    for(const Tensor* destination:{static_cast<const Tensor*>(&residual),static_cast<const Tensor*>(&output)}){
        if(overlaps(destination->data,bytes,a.data,bytes)||overlaps(destination->data,bytes,b.data,bytes)||
           overlaps(destination->data,bytes,weight.data,weight_bytes))
            throw std::invalid_argument("fused add RMSNorm output overlaps input");
    }
    if(overlaps(residual.data,bytes,output.data,bytes))
        throw std::invalid_argument("fused add RMSNorm outputs overlap");
    int current=-1;
    auto status=cudaGetDevice(&current);
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    if(current!=a.device.index)throw std::invalid_argument("fused add RMSNorm device is not current");
    const auto blocks=static_cast<unsigned>(std::min<std::size_t>(rows,65535));
    if(a.dtype==DType::BF16)
        fused_kernel<<<blocks,256,0,stream>>>(static_cast<const __nv_bfloat16*>(a.data),static_cast<const __nv_bfloat16*>(b.data),
            static_cast<const __nv_bfloat16*>(weight.data),static_cast<__nv_bfloat16*>(residual.data),
            static_cast<__nv_bfloat16*>(output.data),rows,width,epsilon);
    else
        fused_kernel<<<blocks,256,0,stream>>>(static_cast<const float*>(a.data),static_cast<const float*>(b.data),
            static_cast<const float*>(weight.data),static_cast<float*>(residual.data),static_cast<float*>(output.data),rows,width,epsilon);
    status=cudaGetLastError();
    if(status!=cudaSuccess)throw std::runtime_error(std::string("fused add RMSNorm launch: ")+cudaGetErrorString(status));
}
} // namespace leaf::cuda
