#include "ops.h"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>

int main() {
    const std::int64_t shape[]{2, 2, 3}, ws[]{3};
    std::array<float, 12> x{1,2,3,0,0,0,-1,-2,-3,4,0,0}, y{};
    float w[]{1,2,-1};
    const leaf::Tensor input{x.data(), leaf::DType::F32, shape, {}};
    const leaf::Tensor weight{w, leaf::DType::F32, ws, {}};
    leaf::Tensor output{y.data(), leaf::DType::F32, shape, {}};
    leaf::cpu::rms_norm(input, weight, 1e-6F, output);
    for (std::size_t row = 0; row < 4; ++row) {
        double squares = 0;
        for (std::size_t j = 0; j < 3; ++j) squares += x[row*3+j]*x[row*3+j];
        for (std::size_t j = 0; j < 3; ++j) {
            const auto expected = x[row*3+j] / std::sqrt(squares/3+1e-6) * w[j];
            if (std::abs(y[row*3+j] - expected) > 1e-6) return 1;
        }
    }
    const std::int64_t rope_shape[]{2, 2, 4};
    std::array<float, 16> source{}, rotated{}, inplace_data{};
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<float>(i + 1);
    const leaf::Tensor rope_input{source.data(), leaf::DType::F32, rope_shape, {}};
    leaf::Tensor rope_output{rotated.data(), leaf::DType::F32, rope_shape, {}};
    leaf::cpu::rope(rope_input, 0, 10000.0F, rope_output);
    for (std::size_t h = 0; h < 4; ++h) {
        const auto base = h * 4;
        const auto token_position = static_cast<double>(h / 2);
        for (std::size_t i = 0; i < 2; ++i) {
            const auto angle = token_position * std::pow(10000.0, -static_cast<double>(i) / 2);
            const auto c = std::cos(angle), s = std::sin(angle);
            const auto error_a=std::abs(rotated[base+i] - (source[base+i]*c-source[base+i+2]*s));
            const auto error_b=std::abs(rotated[base+i+2] - (source[base+i]*s+source[base+i+2]*c));
            if (error_a > 4e-6 || error_b > 4e-6) { std::cerr<<"rope h="<<h<<" i="<<i<<" e="<<error_a<<","<<error_b<<'\n'; return 1; }
        }
    }
    leaf::cpu::rope(rope_input, 7, 10000.0F, rope_output);
    for (std::size_t h = 0; h < 4; ++h) {
        const auto base = h * 4;
        const auto token_position = static_cast<double>(7+h/2);
        for (std::size_t i = 0; i < 2; ++i) {
            const auto angle = token_position * std::pow(10000.0, -static_cast<double>(i) / 2);
            const auto c = std::cos(angle), s = std::sin(angle);
            const auto error_a=std::abs(rotated[base+i] - (source[base+i]*c-source[base+i+2]*s));
            const auto error_b=std::abs(rotated[base+i+2] - (source[base+i]*s+source[base+i+2]*c));
            if (error_a > 4e-6 || error_b > 4e-6) { std::cerr<<"rope h="<<h<<" i="<<i<<" e="<<error_a<<","<<error_b<<'\n'; return 1; }
        }
    }
    inplace_data = source;
    leaf::Tensor inplace_rope{inplace_data.data(), leaf::DType::F32, rope_shape, {}};
    leaf::cpu::rope(inplace_rope, 7, 10000.0F, inplace_rope);
    if (inplace_data != rotated) return 1;
    try { leaf::cpu::rope(rope_input, -1, 10000.0F, rope_output); return 1; }
    catch (const std::invalid_argument&) {}
    const std::int64_t odd_shape[]{1, 3};
    const leaf::Tensor odd{source.data(), leaf::DType::F32, odd_shape, {}};
    try { leaf::cpu::rope(odd, 0, 10000.0F, rope_output); return 1; }
    catch (const std::invalid_argument&) {}

    leaf::Tensor inplace{x.data(), leaf::DType::F32, shape, {}};
    leaf::cpu::rms_norm(input, weight, 1e-6F, inplace);
    if (x != y) return 1;
    for (const float eps : {0.0F, -1.0F, std::numeric_limits<float>::infinity()}) {
        try { leaf::cpu::rms_norm(input, weight, eps, output); return 1; }
        catch (const std::invalid_argument&) {}
    }
}
