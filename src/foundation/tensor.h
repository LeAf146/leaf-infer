#pragma once

#include "device.h"
#include "dtype.h"

namespace leaf {

using TokenId = std::int32_t;
using SeqId = std::uint64_t;
using BlockId = std::uint64_t;
using Pos = std::int64_t;

struct Tensor;

struct QuantMeta {
    DType storage_dtype;
    DType compute_dtype;
    std::int32_t group_size;
    const Tensor* scales;
    const Tensor* zero_points = nullptr;
};

// Borrows storage, dimensions and metadata. A read-only backing store must
// never be written through data. Device operations extend the borrow until completion.
struct Tensor {
    void* data;
    DType dtype;
    std::span<const std::int64_t> shape;
    Device device;
    const QuantMeta* quant = nullptr;
    int rank = -1;
};

} // namespace leaf
