#pragma once

#include "model_weights.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <span>

namespace leaf {

struct DeviceWeight {
    void* data = nullptr;
    DType dtype = DType::BF16;
    std::vector<std::int64_t> shape;
    [[nodiscard]] Tensor tensor(int device) const noexcept {
        return {data, dtype, shape, {Backend::CUDA, device}, nullptr, -1};
    }
};

struct DeviceLayerWeights {
    DeviceWeight input_norm, q_proj, k_proj, v_proj, q_norm, k_norm;
    DeviceWeight o_proj, post_attention_norm, gate_proj, up_proj, down_proj;
    // Optional extent of one device allocation, borrowed from its uploader.
    // Empty for independently supplied weights, even if their addresses abut.
    std::span<const std::byte> storage{};
};

struct DeviceModelWeights {
    DeviceWeight embedding, final_norm;
    std::vector<DeviceLayerWeights> layers;
    [[nodiscard]] const DeviceWeight& lm_head() const noexcept { return embedding; }
};

// Uploads all bound unique weights into one read-only-by-contract allocation.
// The upload stream is synchronized before construction returns. The owner must
// outlive all kernels that borrow its tensor views.
class CudaModelWeights {
public:
    CudaModelWeights(const ModelWeights& host, int device, cudaStream_t stream);
    ~CudaModelWeights();
    CudaModelWeights(const CudaModelWeights&) = delete;
    CudaModelWeights& operator=(const CudaModelWeights&) = delete;
    CudaModelWeights(CudaModelWeights&& other) noexcept;
    CudaModelWeights& operator=(CudaModelWeights&& other) noexcept;

    [[nodiscard]] const DeviceModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] int device() const noexcept { return device_; }

private:
    void* allocation_ = nullptr;
    std::size_t bytes_ = 0;
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    DeviceModelWeights weights_;
    void reset() noexcept;
};

} // namespace leaf
