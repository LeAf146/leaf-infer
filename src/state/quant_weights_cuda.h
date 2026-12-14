#pragma once

#include "model_weights_cuda.h"

#include <memory>

namespace leaf {

// The seven projections are logical BF16 tensors with separate physical
// storage and scale descriptors. They cannot enter the floating uploader.
struct DeviceQuantLayer {
    DeviceWeight input_norm, q_norm, k_norm, post_attention_norm;
    Tensor q_proj{}, k_proj{}, v_proj{}, o_proj{}, gate_proj{}, up_proj{}, down_proj{};
};

struct DeviceQuantModel {
    enum class Format { W8, W4, W4LS3 };
    DeviceWeight embedding, final_norm;
    std::vector<DeviceQuantLayer> layers;
    // W4 and W4-LS3 use the same tensor layout. Keep the validated archive
    // format on the view so an executor can distinguish them at construction.
    Format format = Format::W8;
    [[nodiscard]] const DeviceWeight& lm_head() const noexcept { return embedding; }
};

// Owns one device allocation and all host shape, scale and QuantMeta objects.
// The mapped input is needed only until construction returns. All views and
// queued consumers must finish before destruction of this owner.
class CudaQuantWeights {
public:
    using Format = DeviceQuantModel::Format;
    CudaQuantWeights(const W8ModelWeights& host, int device, cudaStream_t stream);
    CudaQuantWeights(const W4ModelWeights& host, int device, cudaStream_t stream);
    ~CudaQuantWeights();
    CudaQuantWeights(const CudaQuantWeights&) = delete;
    CudaQuantWeights& operator=(const CudaQuantWeights&) = delete;

    [[nodiscard]] const DeviceQuantModel& weights() const noexcept;
    [[nodiscard]] std::size_t bytes() const noexcept;
    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] Format format() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
