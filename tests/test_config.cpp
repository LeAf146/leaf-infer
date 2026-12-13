#include "config.h"

#include <iostream>
#include <string>

namespace {
constexpr std::string_view model = R"({
    "architectures":["Qwen3ForCausalLM"], "model_type":"qwen3", "torch_dtype":"bfloat16",
    "hidden_act":"silu", "attention_bias":false, "attention_dropout":0.0,
    "use_sliding_window":false, "sliding_window":null, "rope_scaling":null,
    "tie_word_embeddings":true, "use_cache":true, "hidden_size":1024,
    "intermediate_size":3072, "num_hidden_layers":28, "num_attention_heads":16,
    "num_key_value_heads":8, "head_dim":128, "vocab_size":151936,
    "max_position_embeddings":40960, "rms_norm_eps":1e-6, "rope_theta":1000000,
    "bos_token_id":151643, "eos_token_id":151645
})";
constexpr std::string_view generation = R"({"eos_token_id":[151645,151643],"do_sample":true})";

std::string change(std::string_view text, std::string_view from, std::string_view to) {
    return std::string(text).replace(text.find(from), from.size(), to);
}

bool rejects(std::string_view config, std::string_view gen, std::string_view expected) {
    try {
        (void)leaf::parse_qwen3_config(config, gen);
        std::cerr << "unexpectedly accepted " << expected << '\n';
    } catch (const leaf::ConfigError& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos) return true;
        std::cerr << "expected " << expected << "; got " << error.what() << '\n';
    }
    return false;
}

bool valid(const leaf::Qwen3Config& c) {
    return c.hidden_size == 1024 && c.intermediate_size == 3072 && c.num_hidden_layers == 28 &&
        c.num_attention_heads == 16 && c.num_key_value_heads == 8 && c.head_dim == 128 &&
        c.vocab_size == 151936 && c.weight_dtype == leaf::DType::BF16 &&
        c.max_position_embeddings == 40960 && c.context_limit == 2048 &&
        c.rope_theta == 1000000.0F && c.rms_norm_eps == 1e-6F &&
        c.is_eos(151643) && c.is_eos(151645) && !c.is_eos(151644);
}
} // namespace

int main(int argc, char** argv) {
    if (!valid(leaf::parse_qwen3_config(model, generation))) {
        std::cerr << "unexpected Qwen3 configuration\n";
        return 1;
    }
    struct Mutation { std::string_view from, to, expected; };
    for (const auto& m : {
             Mutation{"\"qwen3\"", "\"other\"", "model_type"},
             Mutation{"\"bfloat16\"", "\"float16\"", "torch_dtype"},
             Mutation{"\"attention_bias\":false", "\"attention_bias\":true", "attention_bias"},
             Mutation{"\"tie_word_embeddings\":true", "\"tie_word_embeddings\":false", "tie_word_embeddings"},
             Mutation{"\"rope_scaling\":null", "\"rope_scaling\":{}", "rope_scaling"},
             Mutation{"\"num_key_value_heads\":8", "\"num_key_value_heads\":7", "must divide"},
             Mutation{"\"head_dim\":128", "\"head_dim\":-1", "head_dim"},
             Mutation{"\"head_dim\":128", "\"head_dim\":64", "unsupported model dimensions"},
             Mutation{"40960", "2047", "max_position_embeddings"},
             Mutation{"1e-6", "1e-99", "underflows FP32"},
             Mutation{"1000000", "1e100", "rope_theta"},
         }) {
        if (!rejects(change(model, m.from, m.to), generation, m.expected)) return 1;
    }
    if (!rejects("[]", generation, "config.json") ||
        !rejects(std::string(65537, ' '), generation, "input too large") ||
        !rejects(model, "{", "generation_config.json") ||
        !rejects(model, R"({"eos_token_id":[151645]})", "two stop tokens") ||
        !rejects(model, R"({"eos_token_id":[151645,151645]})", "distinct") ||
        !rejects(model, R"({"eos_token_id":[151643,151644]})", "including the model EOS") ||
        !rejects(model, R"({"eos_token_id":[151645,151936]})", "outside vocabulary")) return 1;
    if (argc == 2 && !valid(leaf::load_qwen3_config(argv[1]))) {
        std::cerr << "unexpected local Qwen3 configuration\n";
        return 1;
    }
}
