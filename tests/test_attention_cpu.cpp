#include "ops.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>

namespace {
bool close(float a, float b) { return std::abs(a-b) < 1e-5F; }
bool rejects(const leaf::Tensor& q, const leaf::Tensor& k, const leaf::Tensor& v,
             float scale, leaf::Tensor& out, std::string_view fragment) {
    try { leaf::cpu::attention_naive(q,k,v,scale,true,out); }
    catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()).find(fragment) != std::string_view::npos) return true;
        std::cerr << e.what() << '\n';
    }
    return false;
}
}

int main() {
    using namespace leaf;
    const std::int64_t qs[]{2,4,2}, kvs[]{3,2,2};
    std::array<float,16> q{};
    // Two KV heads, three positions, two dimensions.
    std::array<float,12> k{};
    std::array<float,12> v{1,10, 2,20, 3,30, 4,40, 100,1000, 200,2000};
    std::array<float,16> out{};
    const Tensor qt{q.data(),DType::F32,qs,{}}, kt{k.data(),DType::F32,kvs,{}}, vt{v.data(),DType::F32,kvs,{}};
    Tensor ot{out.data(),DType::F32,qs,{}};
    cpu::attention_naive(qt,kt,vt,1.0F,true,ot);
    for (std::size_t h=0;h<4;++h) {
        const auto kvh=h/2;
        const auto base=h*2;
        const auto p0=kvh*2;
        const auto p1=4+kvh*2;
        const auto p2=8+kvh*2;
        if (!close(out[base], (v[p0]+v[p1])/2) || !close(out[base+1],(v[p0+1]+v[p1+1])/2)) return 1;
        const auto second=8+base;
        if (!close(out[second],(v[p0]+v[p1]+v[p2])/3) || !close(out[second+1],(v[p0+1]+v[p1+1]+v[p2+1])/3)) return 1;
    }
    cpu::attention_naive(qt,kt,vt,1.0F,false,ot);
    for (std::size_t h=0;h<4;++h) {
        const auto kvh=h/2, base=h*2;
        const auto expected=(v[kvh*2]+v[4+kvh*2]+v[8+kvh*2])/3;
        if (!close(out[base],expected)) return 1;
    }
    // Numerically stable softmax when logits are large and unequal.
    q.fill(10000.0F); k.fill(10000.0F);
    cpu::attention_naive(qt,kt,vt,0.01F,false,ot);
    for (auto x:out) if (!std::isfinite(x)) return 1;
    if (!rejects(qt,kt,vt,0.0F,ot,"scale")) return 1;
    const std::int64_t badq[]{2,3,2};
    const Tensor wrong{q.data(),DType::F32,badq,{}};
    if (!rejects(wrong,kt,vt,1.0F,ot,"GQA")) return 1;
    const std::int64_t longq[]{4,4,2};
    const Tensor too_long{q.data(),DType::F32,longq,{}};
    if (!rejects(too_long,kt,vt,1.0F,ot,"shapes")) return 1;
    Tensor alias{q.data(),DType::F32,qs,{}};
    if (!rejects(qt,kt,vt,1.0F,alias,"overlaps")) return 1;
}
