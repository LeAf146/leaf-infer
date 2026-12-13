#pragma once

#include "tensor.h"

#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace leaf {

struct Qwen3Config {
    static constexpr Pos context_limit = 2048;

    std::int32_t hidden_size;
    std::int32_t intermediate_size;
    std::int32_t num_hidden_layers;
    std::int32_t num_attention_heads;
    std::int32_t num_key_value_heads;
    std::int32_t head_dim;
    std::int32_t vocab_size;
    Pos max_position_embeddings;
    float rms_norm_eps;
    float rope_theta;
    DType weight_dtype;
    std::vector<TokenId> eos_tokens;

    [[nodiscard]] bool is_eos(TokenId token) const noexcept;
};

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Parses the supported Qwen3-0.6B profile. Sampling settings are intentionally ignored.
[[nodiscard]] Qwen3Config parse_qwen3_config(std::string_view model, std::string_view generation);
[[nodiscard]] Qwen3Config load_qwen3_config(const std::filesystem::path& model_dir);

} // namespace leaf
