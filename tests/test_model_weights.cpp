#include "model_weights.h"

#include <array>
#include <iostream>
#include <string_view>

namespace {
using namespace leaf;

bool rejects(const Qwen3Config& config, const safetensors::Archive& archive, std::string_view reason) {
    try {
        (void)bind_qwen3_weights(config, archive);
    } catch (const WeightError& error) {
        if (std::string_view(error.what()).find(reason) != std::string_view::npos) return true;
        std::cerr << "Unexpected diagnostic: " << error.what() << '\n';
    }
    return false;
}
} // namespace

int main(int argc, char** argv) {
    const Qwen3Config config{4, 6, 1, 2, 1, 4, 8, 2048, 1e-6F, 1e6F, DType::BF16, {}};
    safetensors::Archive archive;
    const std::array<std::byte, 64> payload{};
    const auto add = [&](std::string name, std::vector<std::int64_t> shape) {
        auto bytes = std::span<const std::byte>(payload).first(tensor_byte_size(DType::BF16, shape));
        archive.tensors.emplace(std::move(name), safetensors::TensorView{DType::BF16, std::move(shape), bytes});
    };
    add("model.embed_tokens.weight", {8, 4});
    add("model.norm.weight", {4});
    add("model.layers.0.input_layernorm.weight", {4});
    add("model.layers.0.self_attn.q_proj.weight", {8, 4});
    add("model.layers.0.self_attn.k_proj.weight", {4, 4});
    add("model.layers.0.self_attn.v_proj.weight", {4, 4});
    add("model.layers.0.self_attn.q_norm.weight", {4});
    add("model.layers.0.self_attn.k_norm.weight", {4});
    add("model.layers.0.self_attn.o_proj.weight", {4, 8});
    add("model.layers.0.post_attention_layernorm.weight", {4});
    add("model.layers.0.mlp.gate_proj.weight", {6, 4});
    add("model.layers.0.mlp.up_proj.weight", {6, 4});
    add("model.layers.0.mlp.down_proj.weight", {4, 6});
    const auto weights = bind_qwen3_weights(config, archive);
    if (&weights.lm_head() != &weights.embedding || weights.layers.size() != 1 ||
        &weights.layers[0].q_proj != &archive.tensors.at("model.layers.0.self_attn.q_proj.weight")) return 1;
    add("lm_head.weight", {8, 4});
    (void)bind_qwen3_weights(config, archive);
    auto different = payload;
    different.back() = std::byte{1};
    archive.tensors.at("lm_head.weight").bytes = different;
    if (!rejects(config, archive, "differs from tied embedding")) return 1;
    archive.tensors.erase("lm_head.weight");
    auto& q = archive.tensors.at("model.layers.0.self_attn.q_proj.weight");
    q.shape = {4, 8};
    if (!rejects(config, archive, "unexpected dtype or shape")) return 1;
    q.shape = {8, 4};
    q.dtype = DType::F16;
    if (!rejects(config, archive, "unexpected dtype or shape")) return 1;
    q.dtype = DType::BF16;
    q.bytes = q.bytes.first(63);
    if (!rejects(config, archive, "incorrect byte count")) return 1;
    archive.tensors.erase("model.layers.0.self_attn.q_proj.weight");
    if (!rejects(config, archive, "missing weight")) return 1;
    if (argc == 2) {
        const std::filesystem::path dir(argv[1]);
        const MappedModelWeights mapped(dir / "model.safetensors", load_qwen3_config(dir));
        const auto& model = mapped.weights();
        if (model.layers.size() != 28 || &model.lm_head() != &model.embedding) return 1;
        std::cout << "Bound 28 Qwen3 layers and tied embedding\n";
    }
}
