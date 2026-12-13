#include "model_weights.h"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <type_traits>

namespace leaf {
namespace {
const safetensors::TensorView* require(const safetensors::Archive& archive, const std::string& name,
                                       DType dtype, std::initializer_list<std::int64_t> shape) {
    const auto it = archive.tensors.find(name);
    if (it == archive.tensors.end()) throw WeightError("missing weight: " + name);
    const auto& view = it->second;
    if (view.dtype != dtype || !std::ranges::equal(view.shape, shape)) {
        throw WeightError("unexpected dtype or shape: " + name);
    }
    if (view.bytes.size() != tensor_byte_size(dtype, view.shape)) {
        throw WeightError("incorrect byte count: " + name);
    }
    return &view;
}

template<class Model>
Model bind(const Qwen3Config& config, const safetensors::Archive& archive) {
    constexpr bool w8 = std::is_same_v<Model, W8ModelWeights>;
    constexpr bool w4 = std::is_same_v<Model, W4ModelWeights>;
    if constexpr (w8 || w4) {
        if constexpr (w8) quant::check_w8_metadata(archive);
        else quant::check_w4_metadata(archive);
        if (config.weight_dtype != DType::BF16 || config.num_hidden_layers <= 0 ||
            config.hidden_size <= 0 || config.intermediate_size <= 0 || config.head_dim <= 0 ||
            config.vocab_size <= 0 || config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
            config.num_attention_heads % config.num_key_value_heads != 0)
            throw WeightError("invalid quantized Qwen3 configuration");
        // Per layer: four BF16 norms and seven (codes, scales) pairs. No
        // explicit zero points, separate LM head or unclaimed tensor names.
        if (archive.tensors.size() < 2 || (archive.tensors.size() - 2) % 18 != 0 ||
            (archive.tensors.size() - 2) / 18 != static_cast<std::size_t>(config.num_hidden_layers))
            throw WeightError("incorrect quantized Qwen3 tensor count");
    }
    const std::int64_t hidden = config.hidden_size;
    const std::int64_t intermediate = config.intermediate_size;
    const std::int64_t head_dim = config.head_dim;
    const auto query_width = config.num_attention_heads * head_dim;
    const auto kv_width = config.num_key_value_heads * head_dim;
    const auto dtype = config.weight_dtype;
    const auto* embedding = require(archive, "model.embed_tokens.weight", dtype, {config.vocab_size, hidden});
    if (archive.tensors.contains("lm_head.weight")) {
        const auto* head = require(archive, "lm_head.weight", dtype, {config.vocab_size, hidden});
        if (!std::ranges::equal(embedding->bytes, head->bytes)) {
            throw WeightError("lm_head.weight differs from tied embedding");
        }
    }
    const auto* norm = require(archive, "model.norm.weight", dtype, {hidden});
    Model weights = [&] {
        if constexpr (w4)
            return W4ModelWeights{{*embedding, *norm, {}}, archive.metadata.at("leaf_quant") == quant::w4_ls3_format};
        else
            return Model{*embedding, *norm, {}};
    }();
    if (config.num_hidden_layers <= 0 ||
        static_cast<std::size_t>(config.num_hidden_layers) > archive.tensors.size() / 11) {
        throw WeightError("insufficient weights for the configured layer count");
    }
    weights.layers.reserve(static_cast<std::size_t>(config.num_hidden_layers));
    for (std::int32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + '.';
        const auto get = [&](const char* name, std::initializer_list<std::int64_t> shape) -> const auto& {
            return *require(archive, prefix + name, dtype, shape);
        };
        const auto projection = [&](const char* name, std::int64_t rows, std::int64_t cols) -> decltype(auto) {
            if constexpr (w8 || w4) {
                const auto key = prefix + name;
                constexpr auto group = w4 ? quant::w4_group_size : quant::group_size;
                const auto* codes = require(archive, key, w4 ? DType::U8 : DType::I8,
                                            {rows, w4 ? 1 + (cols - 1) / 2 : cols});
                const auto* scales = require(archive, key + ".scale", DType::F32, {rows, 1 + (cols - 1) / group});
                const auto matrix = [&] {
                    if constexpr (w4) return quant::W4Matrix{*codes, *scales, cols};
                    else return quant::W8Matrix{*codes, *scales};
                }();
                try { quant::validate(matrix); }
                catch (const safetensors::ParseError& e) { throw WeightError(key + ": " + e.what()); }
                return matrix;
            } else {
                return get(name, {rows, cols});
            }
        };
        weights.layers.push_back({
            get("input_layernorm.weight", {hidden}),
            projection("self_attn.q_proj.weight", query_width, hidden),
            projection("self_attn.k_proj.weight", kv_width, hidden),
            projection("self_attn.v_proj.weight", kv_width, hidden),
            get("self_attn.q_norm.weight", {head_dim}),
            get("self_attn.k_norm.weight", {head_dim}),
            projection("self_attn.o_proj.weight", hidden, query_width),
            get("post_attention_layernorm.weight", {hidden}),
            projection("mlp.gate_proj.weight", intermediate, hidden),
            projection("mlp.up_proj.weight", intermediate, hidden),
            projection("mlp.down_proj.weight", hidden, intermediate),
        });
    }
    return weights;
}
} // namespace

ModelWeights bind_qwen3_weights(const Qwen3Config& config, const safetensors::Archive& archive) {
    return bind<ModelWeights>(config, archive);
}

W8ModelWeights bind_qwen3_w8(const Qwen3Config& config, const safetensors::Archive& archive) {
    return bind<W8ModelWeights>(config, archive);
}

W4ModelWeights bind_qwen3_w4(const Qwen3Config& config, const safetensors::Archive& archive) {
    return bind<W4ModelWeights>(config, archive);
}

MappedModelWeights::MappedModelWeights(const std::filesystem::path& checkpoint, const Qwen3Config& config)
    : mapping_(checkpoint), archive_(safetensors::parse(mapping_.bytes())),
      weights_(bind_qwen3_weights(config, archive_)) {}

MappedW8ModelWeights::MappedW8ModelWeights(const std::filesystem::path& checkpoint, const Qwen3Config& config)
    : mapping_(checkpoint), archive_(safetensors::parse_w8(mapping_.bytes())),
      weights_(bind_qwen3_w8(config, archive_)) {}

MappedW4ModelWeights::MappedW4ModelWeights(const std::filesystem::path& checkpoint, const Qwen3Config& config)
    : mapping_(checkpoint), archive_(safetensors::parse_w4(mapping_.bytes())),
      weights_(bind_qwen3_w4(config, archive_)) {}

} // namespace leaf
