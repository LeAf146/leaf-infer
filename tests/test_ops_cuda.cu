#include "ops.h"
#include "ops_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
struct Buffer {
    void* data = nullptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(&data, n)); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template<class T> T narrow(float x);
template<> float narrow(float x) { return x; }
template<> __half narrow(float x) { return __float2half(x); }
template<> __nv_bfloat16 narrow(float x) { return __float2bfloat16(x); }
template<class T> float widen(T x);
template<> float widen(float x) { return x; }
template<> float widen(__half x) { return __half2float(x); }
template<> float widen(__nv_bfloat16 x) { return __bfloat162float(x); }

template<class T, class Out = T>
bool run(leaf::cuda::BlasContext& context, leaf::DType dtype, leaf::DType output_dtype) {
    constexpr std::int64_t m = 3, n = 7, k = 5;
    const std::array<std::int64_t, 2> xs{m, k}, ws{n, k}, ys{m, n};
    std::vector<float> x(m * k), w(n * k), expected(m * n);
    std::vector<T> hx(x.size()), hw(w.size());
    std::vector<Out> hy(expected.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        hx[i] = narrow<T>(static_cast<float>(static_cast<int>(i % 9) - 4) / 8);
        x[i] = widen(hx[i]);
    }
    for (std::size_t i = 0; i < w.size(); ++i) {
        hw[i] = narrow<T>(static_cast<float>(static_cast<int>(i % 7) - 3) / 8);
        w[i] = widen(hw[i]);
    }
    const leaf::Tensor cx{x.data(), leaf::DType::F32, xs, {}};
    const leaf::Tensor cw{w.data(), leaf::DType::F32, ws, {}};
    leaf::Tensor cy{expected.data(), leaf::DType::F32, ys, {}};
    leaf::cpu::matmul(cx, cw, cy);
    Buffer dx(hx.size() * sizeof(T)), dw(hw.size() * sizeof(T)), dy(hy.size() * sizeof(Out));
    check(cudaMemcpyAsync(dx.data, hx.data(), hx.size() * sizeof(T), cudaMemcpyHostToDevice, context.stream()));
    check(cudaMemcpyAsync(dw.data, hw.data(), hw.size() * sizeof(T), cudaMemcpyHostToDevice, context.stream()));
    const leaf::Tensor tx{dx.data, dtype, xs, {leaf::Backend::CUDA, 0}};
    const leaf::Tensor tw{dw.data, dtype, ws, {leaf::Backend::CUDA, 0}};
    leaf::Tensor ty{dy.data, output_dtype, ys, {leaf::Backend::CUDA, 0}};
    leaf::cuda::matmul(context, tx, tw, ty);
    check(cudaMemcpyAsync(hy.data(), dy.data, hy.size() * sizeof(Out), cudaMemcpyDeviceToHost, context.stream()));
    check(cudaStreamSynchronize(context.stream()));
    for (std::size_t i = 0; i < hy.size(); ++i) {
        const auto reference = widen(narrow<Out>(expected[i]));
        const auto actual = widen(hy[i]);
        if (!std::isfinite(actual) || std::abs(actual - reference) > 1e-5F) return false;
    }
    return true;
}
template<class T>
bool swiglu(cudaStream_t stream, leaf::DType dtype) {
    constexpr std::size_t count = 1031;
    const std::int64_t shape[]{1, static_cast<std::int64_t>(count)};
    std::vector<T> gate(count), up(count), output(count);
    std::vector<float> x(count), u(count), expected(count);
    for (std::size_t i = 0; i < count; ++i) {
        constexpr float values[]{-100.0F, -20.0F, -5.0F, -1.0F, -0.01F, 0.0F, 0.01F, 1.0F, 5.0F, 20.0F, 100.0F};
        gate[i] = narrow<T>(values[i % 11]);
        up[i] = narrow<T>(static_cast<float>(static_cast<int>(i % 23) - 11) / 7.0F);
        x[i] = widen(gate[i]);
        u[i] = widen(up[i]);
    }
    const leaf::Tensor cx{x.data(), leaf::DType::F32, shape, {}}, cu{u.data(), leaf::DType::F32, shape, {}};
    leaf::Tensor cy{expected.data(), leaf::DType::F32, shape, {}};
    leaf::cpu::swiglu(cx, cu, cy);
    Buffer dg(count * sizeof(T)), du(count * sizeof(T));
    check(cudaMemcpyAsync(dg.data, gate.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(du.data, up.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
    leaf::Tensor tg{dg.data, dtype, shape, {leaf::Backend::CUDA, 0}};
    const leaf::Tensor tu{du.data, dtype, shape, {leaf::Backend::CUDA, 0}};
    leaf::cuda::swiglu(tg, tu, tg, stream);
    check(cudaMemcpyAsync(output.data(), dg.data, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < count; ++i) {
        const auto value = widen(output[i]);
        if (!std::isfinite(value) || std::abs(value - expected[i]) > 2e-5F + 0.008F * std::abs(expected[i])) return false;
    }
    return true;
}

bool rope_test(cudaStream_t stream, leaf::DType dtype) {
    for (const std::int64_t dim : {2, 4, 128, 130}) {
        const std::int64_t shape[]{2, 3, dim};
        const auto count = static_cast<std::size_t>(6 * dim);
        std::vector<float> x(count), expected(count);
        for (std::size_t i = 0; i < count; ++i) x[i] = static_cast<float>(static_cast<int>(i % 37) - 18) / 9;
        const leaf::Tensor cx{x.data(), leaf::DType::F32, shape, {}};
        leaf::Tensor cy{expected.data(), leaf::DType::F32, shape, {}};
        leaf::cpu::rope(cx, 1234, 1000000.0F, cy);
        Buffer dx(count * sizeof(float));
        check(cudaMemcpyAsync(dx.data, x.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
        leaf::Tensor tx{dx.data, leaf::DType::F32, shape, {leaf::Backend::CUDA, 0}};
        leaf::cuda::rope(tx, 1234, 1000000.0F, tx, stream);
        std::vector<float> actual(count);
        check(cudaMemcpyAsync(actual.data(), dx.data, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 2e-4F + 2e-5F * std::abs(expected[i])) {
                std::cerr << "RoPE FP32 mismatch dim=" << dim << " i=" << i << " actual=" << actual[i] << " expected=" << expected[i] << '\n';
                return false;
            }
        }
        if (dtype == leaf::DType::BF16) {
            std::vector<__nv_bfloat16> bx(count), by(count);
            for (std::size_t i = 0; i < count; ++i) bx[i] = narrow<__nv_bfloat16>(x[i]);
            Buffer dbx(count * sizeof(__nv_bfloat16));
            check(cudaMemcpyAsync(dbx.data, bx.data(), count*sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            leaf::Tensor btx{dbx.data, dtype, shape, {leaf::Backend::CUDA, 0}};
            leaf::cuda::rope(btx, 1234, 1000000.0F, btx, stream);
            check(cudaMemcpyAsync(by.data(), dbx.data, count*sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            for (std::size_t i = 0; i < count; ++i) {
                if (std::abs(widen(by[i]) - expected[i]) > 0.01F + 0.008F*std::abs(expected[i])) {
                    std::cerr << "RoPE BF16 mismatch dim=" << dim << " i=" << i << " actual=" << widen(by[i]) << " expected=" << expected[i] << '\n';
                    return false;
                }
            }
        }
    }
    return true;
}

template<class T>
bool attention_test(cudaStream_t stream, leaf::DType dtype) {
    constexpr std::int64_t qshape[]{2,4,3}, kvshape[]{5,2,3};
    constexpr std::size_t nq=24, nkv=30;
    std::vector<T> hq(nq), hk(nkv), hv(nkv), ho(nq);
    std::vector<float> q(nq), k(nkv), v(nkv), expected(nq);
    for (std::size_t i=0;i<nq;++i) hq[i]=narrow<T>(static_cast<float>(static_cast<int>(i%13)-6)/5);
    for (std::size_t i=0;i<nkv;++i) {
        hk[i]=narrow<T>(static_cast<float>(static_cast<int>(i%17)-8)/7);
        hv[i]=narrow<T>(static_cast<float>(static_cast<int>(i%19)-9)/6);
    }
    for (std::size_t i=0;i<nq;++i) q[i]=widen(hq[i]);
    for (std::size_t i=0;i<nkv;++i) { k[i]=widen(hk[i]); v[i]=widen(hv[i]); }
    const leaf::Tensor cq{q.data(),leaf::DType::F32,qshape,{}}, ck{k.data(),leaf::DType::F32,kvshape,{}},
                       cv{v.data(),leaf::DType::F32,kvshape,{}};
    leaf::Tensor co{expected.data(),leaf::DType::F32,qshape,{}};
    Buffer dq(nq*sizeof(T)), dk(nkv*sizeof(T)), dv(nkv*sizeof(T)), dout(nq*sizeof(T));
    check(cudaMemcpyAsync(dq.data,hq.data(),nq*sizeof(T),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dk.data,hk.data(),nkv*sizeof(T),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dv.data,hv.data(),nkv*sizeof(T),cudaMemcpyHostToDevice,stream));
    leaf::Tensor tq{dq.data,dtype,qshape,{leaf::Backend::CUDA,0}}, tk{dk.data,dtype,kvshape,{leaf::Backend::CUDA,0}},
                   tv{dv.data,dtype,kvshape,{leaf::Backend::CUDA,0}}, tout{dout.data,dtype,qshape,{leaf::Backend::CUDA,0}};
    for (bool causal : {true,false}) {
        leaf::cpu::attention_naive(cq,ck,cv,0.73F,causal,co);
        leaf::cuda::attention_naive(tq,tk,tv,0.73F,causal,tout,stream);
        check(cudaMemcpyAsync(ho.data(),dout.data,nq*sizeof(T),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (std::size_t i=0;i<nq;++i) {
            const auto actual=widen(ho[i]);
            const auto tolerance=dtype==leaf::DType::BF16 ? 0.012F+0.01F*std::abs(expected[i]) : 2e-5F;
            if (!std::isfinite(actual)||std::abs(actual-expected[i])>tolerance) {
                std::cerr<<"Attention mismatch causal="<<causal<<" dtype="<<static_cast<int>(dtype)<<" i="<<i<<" actual="<<actual<<" expected="<<expected[i]<<'\n';
                return false;
            }
        }
    }
    return true;
}

template<class T>
bool add_test(cudaStream_t stream,leaf::DType dtype){
 constexpr std::size_t count=1031;const std::int64_t shape[]{1,static_cast<std::int64_t>(count)};
 std::vector<T> ha(count),hb(count),hout(count);std::vector<float>a(count),b(count),expected(count);
 for(std::size_t i=0;i<count;++i){ha[i]=narrow<T>(static_cast<float>(static_cast<int>(i%31)-15)/9);hb[i]=narrow<T>(static_cast<float>(static_cast<int>(i%17)-8)/7);a[i]=widen(ha[i]);b[i]=widen(hb[i]);}
 const leaf::Tensor ca{a.data(),leaf::DType::F32,shape,{}},cb{b.data(),leaf::DType::F32,shape,{}};leaf::Tensor co{expected.data(),leaf::DType::F32,shape,{}};
 leaf::cpu::add(ca,cb,co);Buffer da(count*sizeof(T)),db(count*sizeof(T));
 check(cudaMemcpyAsync(da.data,ha.data(),count*sizeof(T),cudaMemcpyHostToDevice,stream));check(cudaMemcpyAsync(db.data,hb.data(),count*sizeof(T),cudaMemcpyHostToDevice,stream));
 leaf::Tensor ta{da.data,dtype,shape,{leaf::Backend::CUDA,0}};const leaf::Tensor tb{db.data,dtype,shape,{leaf::Backend::CUDA,0}};
 leaf::cuda::add(ta,tb,ta,stream);check(cudaMemcpyAsync(hout.data(),da.data,count*sizeof(T),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
 for(std::size_t i=0;i<count;++i)if(!std::isfinite(widen(hout[i]))||std::abs(widen(hout[i])-expected[i])>2e-5F+0.008F*std::abs(expected[i]))return false;
 return true;
}

template<class T>
bool norm(cudaStream_t stream, leaf::DType dtype) {
    for (const std::int64_t width : {1, 3, 128, 1024, 1025}) {
        const std::int64_t shape[]{2, 2, width}, ws[]{width};
        const auto count = static_cast<std::size_t>(4 * width);
        std::vector<T> hx(count), hw(width), hy(count);
        std::vector<float> x(count), w(width), expected(count);
        for (std::size_t i = 0; i < count; ++i) {
            hx[i] = narrow<T>(static_cast<float>(static_cast<int>(i % 41) - 20) / 7);
            x[i] = widen(hx[i]);
        }
        for (std::int64_t i = 0; i < width; ++i) {
            hw[i] = narrow<T>(0.7F + static_cast<float>(i % 11) / 13);
            w[i] = widen(hw[i]);
        }
        const leaf::Tensor cx{x.data(), leaf::DType::F32, shape, {}}, cw{w.data(), leaf::DType::F32, ws, {}};
        leaf::Tensor cy{expected.data(), leaf::DType::F32, shape, {}};
        leaf::cpu::rms_norm(cx, cw, 1e-6F, cy);
        Buffer dx(count * sizeof(T)), dw(width * sizeof(T));
        check(cudaMemcpyAsync(dx.data, hx.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dw.data, hw.data(), width * sizeof(T), cudaMemcpyHostToDevice, stream));
        leaf::Tensor tx{dx.data, dtype, shape, {leaf::Backend::CUDA, 0}};
        const leaf::Tensor tw{dw.data, dtype, ws, {leaf::Backend::CUDA, 0}};
        leaf::cuda::rms_norm(tx, tw, 1e-6F, tx, stream);
        check(cudaMemcpyAsync(hy.data(), dx.data, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < count; ++i) {
            const float value = widen(hy[i]);
            if (!std::isfinite(value) || std::abs(value - expected[i]) > 2e-5F + 0.008F * std::abs(expected[i])) return false;
        }
    }
    return true;
}
} // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        bool passed;
        {
            leaf::cuda::BlasContext context(stream);
            using leaf::DType;
            passed = run<float>(context, DType::F32, DType::F32) &&
                run<__half>(context, DType::F16, DType::F16) &&
                run<__nv_bfloat16>(context, DType::BF16, DType::BF16) &&
                run<__nv_bfloat16, float>(context, DType::BF16, DType::F32) &&
                swiglu<float>(stream, DType::F32) && swiglu<__nv_bfloat16>(stream, DType::BF16) &&
                rope_test(stream, DType::F32) && rope_test(stream, DType::BF16) &&
                attention_test<float>(stream,DType::F32) && attention_test<__nv_bfloat16>(stream,DType::BF16) &&
                add_test<float>(stream,DType::F32) && add_test<__nv_bfloat16>(stream,DType::BF16) &&
                norm<float>(stream, DType::F32) && norm<__nv_bfloat16>(stream, DType::BF16);
        }
        check(cudaStreamDestroy(stream));
        if (!passed) { std::cerr << "CUDA operator mismatch\n"; return 1; }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
