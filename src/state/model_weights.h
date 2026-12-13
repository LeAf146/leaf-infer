#pragma once

#include "config.h"
#include "mapped_file.h"
#include "safetensors.h"
#include "quant_format.h"

namespace leaf {

class WeightError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

template<class Projection>
struct LayerWeightsT {
    const safetensors::TensorView& input_norm;
    Projection q_proj, k_proj, v_proj;
    const safetensors::TensorView& q_norm;
    const safetensors::TensorView& k_norm;
    Projection o_proj;
    const safetensors::TensorView& post_attention_norm;
    Projection gate_proj, up_proj, down_proj;
};

using LayerWeights = LayerWeightsT<const safetensors::TensorView&>;
using W8LayerWeights = LayerWeightsT<quant::W8Matrix>;
using W4LayerWeights = LayerWeightsT<quant::W4Matrix>;

template<class Layer>
struct ModelWeightsT {
    const safetensors::TensorView& embedding;
    const safetensors::TensorView& final_norm;
    std::vector<Layer> layers;

    [[nodiscard]] const safetensors::TensorView& lm_head() const noexcept { return embedding; }
};

using ModelWeights = ModelWeightsT<LayerWeights>;
using W8ModelWeights = ModelWeightsT<W8LayerWeights>;
// The two W4 encoders share a byte layout. Preserve the validated archive
// marker when the owner of the memory mapping goes away after upload.
struct W4ModelWeights : ModelWeightsT<W4LayerWeights> {
    bool ls3 = false;
};

// Returned bindings borrow the archive and its underlying bytes.
[[nodiscard]] W8ModelWeights bind_qwen3_w8(const Qwen3Config& config, const safetensors::Archive& archive);
[[nodiscard]] W4ModelWeights bind_qwen3_w4(const Qwen3Config& config, const safetensors::Archive& archive);
[[nodiscard]] ModelWeights bind_qwen3_weights(const Qwen3Config& config,
                                              const safetensors::Archive& archive);

class MappedModelWeights {
public:
    MappedModelWeights(const std::filesystem::path& checkpoint, const Qwen3Config& config);
    MappedModelWeights(const MappedModelWeights&) = delete;
    MappedModelWeights& operator=(const MappedModelWeights&) = delete;

    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }

private:
    MappedFile mapping_;
    safetensors::Archive archive_;
    ModelWeights weights_;
};

class MappedW8ModelWeights {
public:
    MappedW8ModelWeights(const std::filesystem::path& checkpoint, const Qwen3Config& config);
    MappedW8ModelWeights(const MappedW8ModelWeights&) = delete;
    MappedW8ModelWeights& operator=(const MappedW8ModelWeights&) = delete;

    [[nodiscard]] const W8ModelWeights& weights() const noexcept { return weights_; }
private:
    MappedFile mapping_;
    safetensors::Archive archive_;
    W8ModelWeights weights_;
};

class MappedW4ModelWeights {
public:
    MappedW4ModelWeights(const std::filesystem::path& checkpoint, const Qwen3Config& config);
    MappedW4ModelWeights(const MappedW4ModelWeights&) = delete;
    MappedW4ModelWeights& operator=(const MappedW4ModelWeights&) = delete;

    [[nodiscard]] const W4ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool uses_ls3() const noexcept { return weights_.ls3; }
private:
    MappedFile mapping_;
    safetensors::Archive archive_;
    W4ModelWeights weights_;
};

} // namespace leaf
