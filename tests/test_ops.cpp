#include "ops.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

int main() {
    using namespace leaf;
    constexpr std::int64_t input_shape[]{2, 3}, weight_shape[]{4, 3}, output_shape[]{2, 4};
    std::array<float, 8> input{1, 2, 3, -1, 0, 4};
    std::array<float, 12> weight{1, 0, 0, 0, 1, 0, 0, 0, 1, -2, 3, 1};
    std::array<float, 8> actual{};
    const Tensor x{input.data(), DType::F32, input_shape, {}};
    const Tensor w{weight.data(), DType::F32, weight_shape, {}};
    Tensor y{actual.data(), DType::F32, output_shape, {}};
    cpu::matmul(x, w, y);
    constexpr std::array<float, 8> expected{1, 2, 3, 7, -1, 0, 4, 6};
    if (actual != expected) {
        std::cerr << "Unexpected row-major matmul output\n";
        return 1;
    }

    const auto rejects = [&](Tensor in, Tensor out, std::string_view message) {
        try {
            cpu::matmul(in, w, out);
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find(message) != std::string_view::npos) return true;
        }
        std::cerr << "Expected validation error containing " << message << '\n';
        return false;
    };
    Tensor bad_input = x;
    bad_input.device = {Backend::CUDA, 0};
    if (!rejects(bad_input, y, "CPU FP32")) return 1;
    bad_input = x;
    bad_input.dtype = DType::BF16;
    if (!rejects(bad_input, y, "CPU FP32")) return 1;
    bad_input = x;
    bad_input.data = nullptr;
    if (!rejects(bad_input, y, "nonnull")) return 1;
    const std::int64_t empty_shape[]{0, 3};
    bad_input = x;
    bad_input.shape = empty_shape;
    if (!rejects(bad_input, y, "nonempty matrices")) return 1;
    Tensor bad_output = y;
    bad_output.shape = input_shape;
    if (!rejects(x, bad_output, "shape mismatch")) return 1;
    bad_output = y;
    std::array<float, 12> shared{};
    Tensor shared_input = x;
    shared_input.data = shared.data();
    bad_output.data = shared.data() + 1;
    if (!rejects(shared_input, bad_output, "overlaps")) return 1;
    constexpr std::int64_t huge[]{std::numeric_limits<std::int64_t>::max(), 3};
    bad_input = x;
    bad_input.shape = huge;
    try {
        cpu::matmul(bad_input, w, y);
        return 1;
    } catch (const std::overflow_error&) {}
    constexpr std::int64_t point_shape[]{2, 3}, bad_shape[]{3, 2};
    std::array<float, 6> gate{-100, -10, -1, 0, 1, 10}, up{1, 2, -3, 4, 5, 6}, result{};
    const Tensor gt{gate.data(), DType::F32, point_shape, {}}, ut{up.data(), DType::F32, point_shape, {}};
    Tensor yt{result.data(), DType::F32, point_shape, {}};
    cpu::swiglu(gt, ut, yt);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const double x = gate[i];
        const double sigmoid = x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
        const double expected_point = x * sigmoid * up[i];
        if (!std::isfinite(result[i]) || std::abs(result[i] - expected_point) > 1e-7 + 1e-7 * std::abs(expected_point)) return 1;
    }
    auto in_place = gt;
    cpu::swiglu(in_place, ut, in_place);
    if (in_place.data != gt.data || static_cast<const float*>(in_place.data)[2] != result[2]) return 1;
    const Tensor bad{up.data(), DType::F32, bad_shape, {}};
    try { cpu::swiglu(gt, bad, yt); return 1; }
    catch (const std::invalid_argument&) {}
    std::array<float, 7> aliased{};
    const Tensor overlap_input{aliased.data(), DType::F32, point_shape, {}};
    Tensor overlap{aliased.data() + 1, DType::F32, point_shape, {}};
    try { cpu::swiglu(overlap_input, ut, overlap); return 1; }
    catch (const std::invalid_argument&) {}
    std::array<float,6> residual{1,-2,3,-4,5,-6}, added{};
    const Tensor rt{residual.data(),DType::F32,point_shape,{}}, gt2{gate.data(),DType::F32,point_shape,{}};
    Tensor at{added.data(),DType::F32,point_shape,{}};
    cpu::add(rt,gt2,at);
    for(std::size_t i=0;i<added.size();++i)if(added[i]!=residual[i]+gate[i])return 1;
    cpu::add(rt,gt2,at);
    Tensor residual_inplace{residual.data(),DType::F32,point_shape,{}};
    cpu::add(residual_inplace,gt2,residual_inplace);
    for(std::size_t i=0;i<added.size();++i)if(residual[i]!=added[i])return 1;
    std::array<float,7> add_overlap_data{};
    const Tensor add_a{add_overlap_data.data(),DType::F32,point_shape,{}};
    Tensor add_out{add_overlap_data.data()+1,DType::F32,point_shape,{}};
    try{cpu::add(add_a,gt2,add_out);return 1;}catch(const std::invalid_argument&){}
    return actual == expected ? 0 : 1;
}
