#include "config.h"

#include "json.h"
#include "mapped_file.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace leaf {
namespace {
using json::Value;
constexpr auto limits = json::Limits{.max_bytes = 64 * 1024, .max_nodes = 4096, .max_depth = 8};

[[noreturn]] void invalid(std::string_view key, std::string_view reason) {
    throw ConfigError(std::string(key) + ": " + std::string(reason));
}

const Value& required(const Value::Object& object, std::string_view key) {
    if (const auto it = object.find(key); it != object.end()) return it->second;
    invalid(key, "required field is missing");
}

template<class T>
const T& as(const Value& value, std::string_view key) {
    if (const auto* result = std::get_if<T>(&value.data)) return *result;
    invalid(key, "unexpected JSON type");
}

std::int32_t positive_int(const Value::Object& object, std::string_view key) {
    const auto n = as<std::uint64_t>(required(object, key), key);
    if (n == 0 || !std::in_range<std::int32_t>(n)) invalid(key, "expected positive int32");
    return static_cast<std::int32_t>(n);
}

double number(const Value::Object& object, std::string_view key) {
    const auto& value = required(object, key);
    if (const auto* n = std::get_if<double>(&value.data)) return *n;
    if (const auto* n = std::get_if<std::uint64_t>(&value.data)) return static_cast<double>(*n);
    if (const auto* n = std::get_if<std::int64_t>(&value.data)) return static_cast<double>(*n);
    invalid(key, "expected number");
}

float positive_float(const Value::Object& object, std::string_view key) {
    const auto n = number(object, key);
    if (!std::isfinite(n) || n <= 0 || n > std::numeric_limits<float>::max()) {
        invalid(key, "expected a positive finite FP32 number");
    }
    const auto result = static_cast<float>(n);
    if (result == 0) invalid(key, "value underflows FP32");
    return result;
}

TokenId token_id(const Value& value, std::int32_t vocab, std::string_view key) {
    const auto n = as<std::uint64_t>(value, key);
    if (n >= static_cast<std::uint64_t>(vocab)) invalid(key, "token ID is outside vocabulary");
    return static_cast<TokenId>(n);
}

Value document(std::string_view text, std::string_view name) {
    try {
        return json::parse(text, limits);
    } catch (const json::ParseError& error) {
        invalid(name, error.what());
    }
}

std::string_view chars(std::span<const std::byte> bytes) {
    if (bytes.empty()) return {};
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}
} // namespace

bool Qwen3Config::is_eos(TokenId token) const noexcept {
    return std::ranges::find(eos_tokens, token) != eos_tokens.end();
}

Qwen3Config parse_qwen3_config(std::string_view model, std::string_view generation) {
    const auto model_value = document(model, "config.json");
    const auto& m = as<Value::Object>(model_value, "config.json");
    if (as<std::string>(required(m, "model_type"), "model_type") != "qwen3") invalid("model_type", "expected qwen3");
    const auto& architectures = as<Value::Array>(required(m, "architectures"), "architectures");
    if (architectures.size() != 1 || as<std::string>(architectures.front(), "architectures") != "Qwen3ForCausalLM") {
        invalid("architectures", "expected Qwen3ForCausalLM");
    }
    if (as<std::string>(required(m, "torch_dtype"), "torch_dtype") != "bfloat16") invalid("torch_dtype", "expected bfloat16");
    if (as<std::string>(required(m, "hidden_act"), "hidden_act") != "silu") invalid("hidden_act", "expected silu");
    for (const auto flag : {"attention_bias", "use_sliding_window"}) {
        if (as<bool>(required(m, flag), flag)) invalid(flag, "unsupported when enabled");
    }
    for (const auto flag : {"tie_word_embeddings", "use_cache"}) {
        if (!as<bool>(required(m, flag), flag)) invalid(flag, "must be enabled");
    }
    if (number(m, "attention_dropout") != 0) invalid("attention_dropout", "expected zero");
    (void)as<std::nullptr_t>(required(m, "rope_scaling"), "rope_scaling");
    (void)as<std::nullptr_t>(required(m, "sliding_window"), "sliding_window");

    Qwen3Config result{
        positive_int(m, "hidden_size"), positive_int(m, "intermediate_size"),
        positive_int(m, "num_hidden_layers"), positive_int(m, "num_attention_heads"),
        positive_int(m, "num_key_value_heads"), positive_int(m, "head_dim"),
        positive_int(m, "vocab_size"), positive_int(m, "max_position_embeddings"),
        positive_float(m, "rms_norm_eps"), positive_float(m, "rope_theta"), DType::BF16, {}};
    if (result.num_attention_heads % result.num_key_value_heads != 0) {
        invalid("num_key_value_heads", "must divide num_attention_heads");
    }
    // Qwen3 has an explicit head dimension; hidden_size != num_attention_heads * head_dim.
    if (result.hidden_size != 1024 || result.intermediate_size != 3072 || result.num_hidden_layers != 28 ||
        result.num_attention_heads != 16 || result.num_key_value_heads != 8 || result.head_dim != 128 ||
        result.vocab_size != 151936) invalid("config.json", "unsupported model dimensions; expected Qwen3-0.6B");
    if (result.max_position_embeddings < Qwen3Config::context_limit) {
        invalid("max_position_embeddings", "less than the engine context limit");
    }
    const auto model_eos = token_id(required(m, "eos_token_id"), result.vocab_size, "config.json eos_token_id");

    const auto gen_value = document(generation, "generation_config.json");
    const auto& g = as<Value::Object>(gen_value, "generation_config.json");
    const auto& eos = as<Value::Array>(required(g, "eos_token_id"), "generation_config.json eos_token_id");
    if (eos.size() != 2) invalid("generation_config.json eos_token_id", "expected two stop tokens");
    for (const auto& value : eos) {
        result.eos_tokens.push_back(token_id(value, result.vocab_size, "generation_config.json eos_token_id"));
    }
    if (result.eos_tokens[0] == result.eos_tokens[1] || !result.is_eos(model_eos)) {
        invalid("generation_config.json eos_token_id", "expected distinct tokens including the model EOS");
    }
    return result;
}

Qwen3Config load_qwen3_config(const std::filesystem::path& model_dir) {
    const MappedFile model(model_dir / "config.json");
    const MappedFile generation(model_dir / "generation_config.json");
    return parse_qwen3_config(chars(model.bytes()), chars(generation.bytes()));
}

} // namespace leaf
