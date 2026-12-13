#include "ops_cuda.h"

#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace leaf;
void check(cudaError_t error){if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));}
void require(bool valid,const char* message){if(!valid)throw std::runtime_error(message);}
class Stream {
public:Stream(){check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamSynchronize(value);cudaStreamDestroy(value);}
    cudaStream_t value=nullptr;
};
class Buffer {
public:Buffer(std::size_t bytes,cudaStream_t s):stream(s){check(cudaMalloc(&value,bytes));}
    ~Buffer(){cudaStreamSynchronize(stream);cudaFree(value);}
    void* value=nullptr;cudaStream_t stream;
};
class Drain {
public:explicit Drain(cudaStream_t s):stream(s){}~Drain(){cudaStreamSynchronize(stream);}
private:cudaStream_t stream;
};
template<class F>void rejects(F action){
    try{action();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("invalid fused descriptor accepted");
}
template<class T>void run(std::size_t rows,std::size_t width,cudaStream_t stream){
    constexpr DType dtype = (std::is_same_v<T, float>) ? DType::F32 : DType::BF16;
    const auto count=rows*width,bytes=count*sizeof(T);
    std::vector<T> a(count),b(count),w(width),residual(count),output(count),reference_residual(count),reference_output(count);
    Drain drain(stream);
    for(std::size_t i=0;i<count;++i){
        a[i]=static_cast<T>((static_cast<int>(i%37)-18)*0.125F);
        b[i]=static_cast<T>((static_cast<int>(i%19)-9)*0.0078125F);
    }
    if(count>=4){
        a[0]=static_cast<T>(1.0F);b[0]=static_cast<T>(0.00390625F); // BF16 midpoint, even lower mantissa.
        a[1]=static_cast<T>(1.0078125F);b[1]=static_cast<T>(0.00390625F); // Midpoint, even upper mantissa.
        a[2]=static_cast<T>(-1.0F);b[2]=static_cast<T>(-0.00390625F);
        a[3]=static_cast<T>(1.0F);b[3]=static_cast<T>(-1.0F);
    }
    for(std::size_t i=0;i<width;++i)w[i]=static_cast<T>(0.75F+static_cast<float>(i%13)*0.03125F);
    Buffer da(bytes,stream),db(bytes,stream),dw(width*sizeof(T),stream),dr(bytes,stream),dy(bytes,stream),rr(bytes,stream),ry(bytes,stream);
    check(cudaMemcpyAsync(da.value,a.data(),bytes,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(db.value,b.data(),bytes,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dw.value,w.data(),width*sizeof(T),cudaMemcpyHostToDevice,stream));
    const std::int64_t shape[]{static_cast<std::int64_t>(rows),static_cast<std::int64_t>(width)},weight_shape[]{static_cast<std::int64_t>(width)};
    const Tensor at{da.value,dtype,shape,{Backend::CUDA,0}},bt{db.value,dtype,shape,{Backend::CUDA,0}},wt{dw.value,dtype,weight_shape,{Backend::CUDA,0}};
    Tensor rt{dr.value,dtype,shape,{Backend::CUDA,0}},yt{dy.value,dtype,shape,{Backend::CUDA,0}};
    Tensor rrt{rr.value,dtype,shape,{Backend::CUDA,0}},ryt{ry.value,dtype,shape,{Backend::CUDA,0}};
    const auto fused=[&]{cuda::add_rms_norm(at,bt,wt,1e-6F,rt,yt,stream);};
    const auto separate=[&]{cuda::add(at,bt,rrt,stream);cuda::rms_norm(rrt,wt,1e-6F,ryt,stream);};
    separate();fused();
    check(cudaMemcpyAsync(residual.data(),rt.data,bytes,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(output.data(),yt.data,bytes,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(reference_residual.data(),rrt.data,bytes,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(reference_output.data(),ryt.data,bytes,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    require(std::memcmp(residual.data(),reference_residual.data(),bytes)==0,"residual differs from separate add");
    require(std::memcmp(output.data(),reference_output.data(),bytes)==0,"norm differs from separate add + RMSNorm");
    float maximum=0;
    for(std::size_t row=0;row<rows;++row){
        double sum=0;
        for(std::size_t col=0;col<width;++col){
            const auto i=row*width+col;
            const T rounded=static_cast<T>(static_cast<float>(a[i])+static_cast<float>(b[i]));
            require(static_cast<float>(rounded)==static_cast<float>(residual[i]),"CPU rounded residual mismatch");
            sum+=static_cast<double>(static_cast<float>(rounded))*static_cast<float>(rounded);
        }
        const auto scale=1.0/std::sqrt(sum/static_cast<double>(width)+1e-6);
        for(std::size_t col=0;col<width;++col){
            const auto i=row*width+col;
            const float expected=static_cast<float>(static_cast<float>(residual[i])*scale*static_cast<float>(w[col]));
            const auto error=std::abs(static_cast<float>(output[i])-expected);maximum=std::max(maximum,error);
            require(std::isfinite(static_cast<float>(output[i]))&&error<=(dtype==DType::F32?2e-5F:0.016F),"FP64 reference tolerance exceeded");
        }
    }
    // Invalid calls must reject before changing either destination.
    rejects([&]{cuda::add_rms_norm(at,bt,wt,0,rt,yt,stream);});
    rejects([&]{cuda::add_rms_norm(at,bt,wt,std::numeric_limits<float>::quiet_NaN(),rt,yt,stream);});
    Tensor alias=rt;rejects([&]{cuda::add_rms_norm(at,bt,wt,1e-6F,rt,alias,stream);});
    alias=at;rejects([&]{cuda::add_rms_norm(at,bt,wt,1e-6F,alias,yt,stream);});
    Tensor wrong=bt;wrong.dtype=DType::I32;rejects([&]{cuda::add_rms_norm(at,wrong,wt,1e-6F,rt,yt,stream);});
    wrong=bt;wrong.device={};rejects([&]{cuda::add_rms_norm(at,wrong,wt,1e-6F,rt,yt,stream);});
    wrong=bt;wrong.data=nullptr;rejects([&]{cuda::add_rms_norm(at,wrong,wt,1e-6F,rt,yt,stream);});
    if(count>1){
        alias=yt;alias.data=static_cast<std::byte*>(rt.data)+sizeof(T);
        rejects([&]{cuda::add_rms_norm(at,bt,wt,1e-6F,rt,alias,stream);});
    }
    wrong=wt;wrong.data=rt.data;rejects([&]{cuda::add_rms_norm(at,bt,wrong,1e-6F,rt,yt,stream);});
    QuantMeta quant{dtype,dtype,1,nullptr,nullptr};
    wrong=bt;wrong.quant=&quant;rejects([&]{cuda::add_rms_norm(at,wrong,wt,1e-6F,rt,yt,stream);});
    wrong=bt;wrong.data=static_cast<std::byte*>(bt.data)+1;
    rejects([&]{cuda::add_rms_norm(at,wrong,wt,1e-6F,rt,yt,stream);});
    alias=bt;rejects([&]{cuda::add_rms_norm(at,bt,wt,1e-6F,rt,alias,stream);});
    alias=yt;alias.dtype=DType::I32;rejects([&]{cuda::add_rms_norm(at,bt,wt,1e-6F,rt,alias,stream);});
    const std::int64_t bad_weight_shape[]{static_cast<std::int64_t>(width+1)};
    wrong=wt;wrong.shape=bad_weight_shape;rejects([&]{cuda::add_rms_norm(at,bt,wrong,1e-6F,rt,yt,stream);});
    check(cudaMemcpyAsync(reference_residual.data(),rt.data,bytes,cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(reference_output.data(),yt.data,bytes,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
    require(std::memcmp(residual.data(),reference_residual.data(),bytes)==0&&std::memcmp(output.data(),reference_output.data(),bytes)==0,
            "invalid descriptor changed outputs");
    std::cout<<(dtype==DType::F32?"F32":"BF16")<<" rows="<<rows<<" width="<<width<<" separate=byte_equal cpu_max_abs="<<maximum<<'\n';
    if(width==1024&&(rows==1||rows==2048)){
        // Diagnostic timing only, no flaky performance assertion or policy change.
        cudaEvent_t start=nullptr,end=nullptr;check(cudaEventCreate(&start));check(cudaEventCreate(&end));
        for(int warm=0;warm<10;++warm){separate();fused();}
        const auto timing=[&](auto operation){
            check(cudaEventRecord(start,stream));for(int i=0;i<100;++i)operation();check(cudaEventRecord(end,stream));
            check(cudaEventSynchronize(end));float ms=0;check(cudaEventElapsedTime(&ms,start,end));return ms*10;
        };
        const auto unfused_us=timing(separate),fused_us=timing(fused);
        check(cudaEventDestroy(end));check(cudaEventDestroy(start));
        std::cout<<"diagnostic separate_us="<<unfused_us<<" fused_us="<<fused_us<<" launches=2/1\n";
    }
}
}
int main(){
    try{
        check(cudaSetDevice(0));Stream stream;
        for(const auto shape:std::array<std::array<std::size_t,2>,7>{{{1,1},{3,7},{5,128},{1,1024},{3,3072},{2048,1024},{65536,7}}}){
            run<float>(shape[0],shape[1],stream.value);run<__nv_bfloat16>(shape[0],shape[1],stream.value);
        }
        std::cout<<"fused add RMSNorm CUDA parity and validation passed\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
