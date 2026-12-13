#include "ops.h"
#include "rms_norm_detail.h"
#include "pointwise_detail.h"

#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace leaf::cpu {
namespace {
std::size_t matrix_bytes(const Tensor& matrix) {
    if (matrix.device != Device{} || matrix.dtype != DType::F32 || matrix.quant != nullptr) {
        throw std::invalid_argument("matmul requires unquantized CPU FP32 tensors");
    }
    if (matrix.shape.size() != 2 || matrix.shape[0] <= 0 || matrix.shape[1] <= 0) {
        throw std::invalid_argument("matmul requires nonempty matrices");
    }
    if (!matrix.data || reinterpret_cast<std::uintptr_t>(matrix.data) % alignof(float) != 0) {
        throw std::invalid_argument("matmul requires nonnull, aligned storage");
    }
    return tensor_byte_size(matrix.dtype, matrix.shape);
}

bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    const auto start_a = reinterpret_cast<std::uintptr_t>(a);
    const auto start_b = reinterpret_cast<std::uintptr_t>(b);
    return start_a <= start_b ? start_b - start_a < a_bytes : start_a - start_b < b_bytes;
}
} // namespace

void matmul(const Tensor& input, const Tensor& weight, Tensor& output) {
    const auto input_bytes = matrix_bytes(input);
    const auto weight_bytes = matrix_bytes(weight);
    const auto output_bytes = matrix_bytes(output);
    if (input.shape[1] != weight.shape[1] || output.shape[0] != input.shape[0] ||
        output.shape[1] != weight.shape[0]) {
        throw std::invalid_argument("matmul shape mismatch");
    }
    if (overlaps(output.data, output_bytes, input.data, input_bytes) ||
        overlaps(output.data, output_bytes, weight.data, weight_bytes)) {
        throw std::invalid_argument("matmul output overlaps an input");
    }

    const auto rows = static_cast<std::size_t>(input.shape[0]);
    const auto inner = static_cast<std::size_t>(input.shape[1]);
    const auto columns = static_cast<std::size_t>(weight.shape[0]);
    const auto* x = static_cast<const float*>(input.data);
    const auto* w = static_cast<const float*>(weight.data);
    auto* y = static_cast<float*>(output.data);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            double sum = 0;
            for (std::size_t k = 0; k < inner; ++k) {
                sum += static_cast<double>(x[row * inner + k]) * w[column * inner + k];
            }
            y[row * columns + column] = static_cast<float>(sum);
        }
    }
}

void rms_norm(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output) {
    if (input.dtype != DType::F32) throw std::invalid_argument("CPU RMSNorm requires FP32");
    const auto [rows, width] = detail::check_rms_norm(input, weight, output, epsilon, Device{});
    const auto* x = static_cast<const float*>(input.data);
    const auto* w = static_cast<const float*>(weight.data);
    auto* y = static_cast<float*>(output.data);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto base = row * width;
        double squares = 0;
        for (std::size_t i = 0; i < width; ++i) {
            const double value = x[base + i];
            squares += value * value;
        }
        const auto scale = 1.0 / std::sqrt(squares / static_cast<double>(width) + epsilon);
        for (std::size_t i = 0; i < width; ++i) {
            y[base + i] = static_cast<float>(x[base + i] * scale * w[i]);
        }
    }
}

void swiglu(const Tensor& gate, const Tensor& up, Tensor& output) {
    if (gate.dtype != DType::F32) throw std::invalid_argument("CPU SwiGLU requires FP32");
    const auto count = detail::check_pointwise(gate, up, output, Device{});
    const auto* a = static_cast<const float*>(gate.data);
    const auto* b = static_cast<const float*>(up.data);
    auto* y = static_cast<float*>(output.data);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = a[i];
        const double sigmoid = value >= 0 ? 1.0 / (1.0 + std::exp(-static_cast<double>(value)))
            : std::exp(static_cast<double>(value)) / (1.0 + std::exp(static_cast<double>(value)));
        y[i] = static_cast<float>(static_cast<double>(value) * sigmoid * b[i]);
    }
}

void rope(const Tensor& input, Pos position, float theta, Tensor& output) {
    if (input.dtype != DType::F32 || !std::isfinite(theta) || theta <= 0 || position < 0 ||
        input.shape.size() != 3 || input.shape[0] <= 0 ||
        position > std::numeric_limits<Pos>::max() - (input.shape[0] - 1) ||
        input.shape.back() <= 0 || input.shape.back() % 2 != 0 ||
        !std::ranges::equal(input.shape, output.shape)) {
        throw std::invalid_argument("invalid CPU RoPE shape, position, or theta");
    }
    const auto bytes = tensor_byte_size(input.dtype, input.shape);
    if (!bytes) throw std::invalid_argument("empty CPU RoPE tensor");
    for (const Tensor* t : {&input, static_cast<const Tensor*>(&output)}) {
        if (t->device != Device{} || t->dtype != DType::F32 || t->quant || !t->data ||
            reinterpret_cast<std::uintptr_t>(t->data) % alignof(float) != 0) {
            throw std::invalid_argument("invalid CPU RoPE tensor descriptor");
        }
    }
    if (input.data != output.data) {
        const auto src = reinterpret_cast<std::uintptr_t>(input.data);
        const auto dst = reinterpret_cast<std::uintptr_t>(output.data);
        const auto delta = src < dst ? dst - src : src - dst;
        if (delta < bytes) throw std::invalid_argument("partial CPU RoPE output overlap");
    }
    const auto half = static_cast<std::size_t>(input.shape.back() / 2);
    const auto heads = bytes / (sizeof(float) * static_cast<std::size_t>(input.shape.back()));
    const auto* x = static_cast<const float*>(input.data);
    auto* y = static_cast<float*>(output.data);
    for (std::size_t head = 0; head < heads; ++head) {
        const auto base = head * half * 2;
        for (std::size_t i = 0; i < half; ++i) {
            const auto token_position = position + static_cast<Pos>(head / static_cast<std::size_t>(input.shape[1]));
            const auto inv_freq = std::pow(static_cast<double>(theta), -static_cast<double>(i) / half);
            const auto angle = static_cast<double>(token_position) * inv_freq;
            const auto c = static_cast<float>(std::cos(angle));
            const auto s = static_cast<float>(std::sin(angle));
            const float a = x[base + i], b = x[base + i + half];
            y[base + i] = a * c - b * s;
            y[base + i + half] = a * s + b * c;
        }
    }
}

void attention_naive(const Tensor& q, const Tensor& k, const Tensor& v,
                     float scale, bool causal, Tensor& output) {
    const auto valid = [](const Tensor& tensor) {
        if (tensor.device != Device{} || tensor.dtype != DType::F32 || tensor.quant ||
            tensor.shape.size() != 3 || !tensor.data ||
            reinterpret_cast<std::uintptr_t>(tensor.data) % alignof(float) != 0 ||
            tensor.shape[0] <= 0 || tensor.shape[1] <= 0 || tensor.shape[2] <= 0) {
            throw std::invalid_argument("attention requires nonempty CPU FP32 rank-3 tensors");
        }
        return tensor_byte_size(tensor.dtype, tensor.shape);
    };
    const auto q_bytes = valid(q), k_bytes = valid(k), v_bytes = valid(v);
    (void)valid(output);
    if (!std::isfinite(scale) || scale <= 0 || q.shape[2] != k.shape[2] ||
        !std::ranges::equal(k.shape, v.shape) || q.shape[1] % k.shape[1] != 0 ||
        !std::ranges::equal(output.shape, q.shape) || q.shape[0] > k.shape[0]) {
        throw std::invalid_argument("invalid attention shapes, scale, or GQA ratio");
    }
    for (const auto& [ptr, bytes] : {std::pair{q.data, q_bytes}, std::pair{k.data, k_bytes},
                                    std::pair{v.data, v_bytes}}) {
        const auto a = reinterpret_cast<std::uintptr_t>(ptr);
        const auto b = reinterpret_cast<std::uintptr_t>(output.data);
        const auto distance = a < b ? b - a : a - b;
        if (distance < bytes) throw std::invalid_argument("attention output overlaps an input");
    }
    const auto q_len = static_cast<std::size_t>(q.shape[0]);
    const auto q_heads = static_cast<std::size_t>(q.shape[1]);
    const auto kv_len = static_cast<std::size_t>(k.shape[0]);
    const auto kv_heads = static_cast<std::size_t>(k.shape[1]);
    const auto dim = static_cast<std::size_t>(q.shape[2]);
    const auto group = q_heads / kv_heads;
    const auto* queries = static_cast<const float*>(q.data);
    const auto* keys = static_cast<const float*>(k.data);
    const auto* values = static_cast<const float*>(v.data);
    auto* result = static_cast<float*>(output.data);
    std::vector<double> scores(kv_len);
    for (std::size_t qi = 0; qi < q_len; ++qi) {
        for (std::size_t head = 0; head < q_heads; ++head) {
            const auto kv_head = head / group;
            const auto q_base = (qi * q_heads + head) * dim;
            const auto last_key = causal ? kv_len - q_len + qi : kv_len - 1;
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t pos = 0; pos <= last_key; ++pos) {
                const auto k_base = (pos * kv_heads + kv_head) * dim;
                double dot = 0;
                for (std::size_t i = 0; i < dim; ++i) dot += static_cast<double>(queries[q_base+i]) * keys[k_base+i];
                scores[pos] = dot * scale;
                maximum = std::max(maximum, scores[pos]);
            }
            double denominator = 0;
            for (std::size_t pos = 0; pos <= last_key; ++pos) {
                scores[pos] = std::exp(scores[pos] - maximum);
                denominator += scores[pos];
            }
            for (std::size_t i = 0; i < dim; ++i) {
                double sum = 0;
                for (std::size_t pos = 0; pos <= last_key; ++pos) {
                    const auto v_base = (pos * kv_heads + kv_head) * dim;
                    sum += (scores[pos] / denominator) * values[v_base+i];
                }
                result[q_base+i] = static_cast<float>(sum);
            }
        }
    }
}

void add(const Tensor& a, const Tensor& b, Tensor& output) {
    if (a.dtype != DType::F32) throw std::invalid_argument("CPU add requires FP32");
    const auto count=detail::check_pointwise(a,b,output,Device{});
    const auto* x=static_cast<const float*>(a.data);
    const auto* y=static_cast<const float*>(b.data);
    auto* z=static_cast<float*>(output.data);
    for(std::size_t i=0;i<count;++i)z[i]=x[i]+y[i];
}

} // namespace leaf::cpu
