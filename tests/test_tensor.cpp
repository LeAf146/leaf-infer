#include "tensor.h"

#include <iostream>
#include <type_traits>

int main() {
    using namespace leaf;
    static_assert(std::is_aggregate_v<Tensor>);
    static_assert(std::is_trivially_copyable_v<Tensor>);
    static_assert(Device{} == Device{Backend::CPU, -1});
    static_assert(Device{Backend::CUDA, 0} != Device{Backend::CUDA, 1});

    float values[2]{1.0F, 2.0F};
    const std::int64_t dims[]{2};
    const Tensor host{values, DType::F32, dims, {}};
    const Tensor copy = host;
    if (copy.data != values || copy.shape.data() != dims || copy.quant != nullptr ||
        copy.rank != -1 || copy.device != Device{} ||
        tensor_byte_size(copy.dtype, copy.shape) != sizeof(values)) {
        std::cerr << "Invalid borrowed host tensor descriptor\n";
        return 1;
    }

    const QuantMeta quant{DType::F16, DType::F32, 2, &host};
    // Synthetic descriptor only: no CUDA allocation or quantized computation.
    const Tensor shard{nullptr, DType::F32, dims, {Backend::CUDA, 1}, &quant, 0};
    const Tensor shard_copy = shard;
    if (shard_copy.quant != &quant || shard_copy.quant->scales != &host ||
        shard_copy.quant->zero_points != nullptr || shard_copy.device.index != 1 ||
        shard_copy.rank != 0) {
        std::cerr << "Invalid quantization metadata or device/rank identity\n";
        return 1;
    }
    return 0;
}
