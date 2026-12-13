#include "model_weights.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

namespace {
using namespace leaf;
using safetensors::TensorView;
using safetensors::ParseError;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class Error, class Fn>
void rejects(Fn fn) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::runtime_error("unexpectedly accepted invalid quantized input");
}

void container() {
    const auto make = [](std::string meta, std::string dtype = "I8") {
        const auto header = R"({"x":{"dtype":")" + dtype +
            R"(","shape":[1,2],"data_offsets":[0,2]},"__metadata__":)" + meta + "}";
        std::vector<std::byte> file(header.size() + 10);
        const std::uint64_t length = header.size();
        std::memcpy(file.data(), &length, sizeof(length));
        std::memcpy(file.data() + 8, header.data(), header.size());
        return file;
    };
    auto bytes = make(R"({"leaf_quant":"w8a16-sym-k128-f32-v1"})");
    const auto archive = safetensors::parse_w8(bytes);
    const auto& x = archive.tensors.at("x");
    check(x.dtype == DType::I8 && x.bytes.size() == 2 && x.bytes.data() == bytes.data() + bytes.size() - 2,
          "wrong code type or payload address");
    rejects<ParseError>([&] { (void)safetensors::parse(bytes); });
    rejects<ParseError>([&] { (void)safetensors::parse_w4(bytes); });
    const auto w4 = make(R"({"leaf_quant":"w4a16-sym-k32-lo-f32-v1"})", "U8");
    check(safetensors::parse_w4(w4).tensors.at("x").dtype == DType::U8, "wrong packed storage type");
    rejects<ParseError>([&] { (void)safetensors::parse(w4); });
    rejects<ParseError>([&] { (void)safetensors::parse_w8(w4); });
    const auto fitted = make(R"({"leaf_quant":"w4a16-sym-k32-lo-f32-ls3-v1"})", "U8");
    (void)safetensors::parse_w4(fitted);
    rejects<ParseError>([&] { (void)safetensors::parse_w8(fitted); });
    rejects<ParseError>([&] { (void)safetensors::parse(fitted); });
    rejects<ParseError>([&] {
        (void)safetensors::parse_w4(make(R"({"leaf_quant":"w4a16-sym-k32-lo-f32-ls2-v1"})", "U8"));
    });
    for (const auto* meta : {"{}", R"({"leaf_quant":"w8a16-sym-k128-f32-v1"})",
                            R"({"leaf_quant":"w4a16-sym-k32-hi-f32-v1"})",
                            R"({"leaf_quant":"w4a16-sym-k32-lo-f32-v1","zero_points":"yes"})"})
        rejects<ParseError>([&] { (void)safetensors::parse_w4(make(meta, "U8")); });
    bytes.pop_back();
    rejects<ParseError>([&] { (void)safetensors::parse_w8(bytes); });
    for (const auto* meta : {"{}", R"({"leaf_quant":"w8a16-sym-k64-f32-v1"})",
                            R"({"leaf_quant":"w8a16-sym-k128-f32-v2"})",
                            R"({"leaf_quant":"w8a16-sym-k128-f32-v1","zero_points":"yes"})"})
        rejects<ParseError>([&] { (void)safetensors::parse_w8(make(meta)); });
}

void tail_and_values() {
    std::array<std::byte, 258> values{};
    values[0] = std::byte{0x81}; values[127] = std::byte{0x7f}; values[128] = std::byte{0xff};
    values[129] = std::byte{2}; values[257] = std::byte{3};
    alignas(float) std::array<std::byte, 17> raw{};
    const std::array<float, 4> table{0.5F, 2.F, 0.25F, 4.F};
    std::memcpy(raw.data() + 1, table.data(), 16);
    TensorView codes{DType::I8, {2, 129}, values};
    TensorView scales{DType::F32, {2, 2}, std::span(raw).subspan(1)};
    const quant::W8Matrix matrix{codes, scales};
    const auto decoded = quant::dequantize(matrix);
    std::vector<float> expected(258);
    expected[0] = -63.5F; expected[127] = 63.5F; expected[128] = -2.F;
    expected[129] = 0.5F; expected[257] = 12.F;
    check(decoded == expected, "signed code, row stride or tail scale mismatch");
    const auto reject = [&] { rejects<ParseError>([&] { quant::validate(matrix); }); };
    values.back() = std::byte{0x80}; reject(); values.back() = std::byte{3};
    codes.dtype = DType::BF16; reject(); codes.dtype = DType::I8;
    codes.shape = {0, 129}; reject(); codes.shape = {2, 129};
    codes.bytes = codes.bytes.first(257); reject(); codes.bytes = values;
    scales.dtype = DType::F16; reject(); scales.dtype = DType::F32;
    scales.shape = {1, 4}; reject(); scales.shape = {2, 2};
    scales.bytes = scales.bytes.first(15); reject(); scales.bytes = std::span(raw).subspan(1);
    for (float s : {0.F, -0.F, -1.F, std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()}) {
        std::memcpy(raw.data() + 13, &s, sizeof(s));
        reject();
    }
}

void packed_tail() {
    // Two odd rows, each spanning a full K32 group and a single-column tail.
    std::array<std::byte, 34> packed{};
    packed[0] = std::byte{0x79}; packed[15] = std::byte{0xf0}; packed[16] = std::byte{0x03};
    packed[17] = std::byte{0x1e}; packed[33] = std::byte{0x09};
    alignas(float) std::array<std::byte, 17> raw{};
    const std::array<float, 4> table{0.5F, 2.F, 0.25F, 4.F};
    std::memcpy(raw.data() + 1, table.data(), sizeof(table));
    TensorView codes{DType::U8, {2, 17}, packed};
    TensorView scales{DType::F32, {2, 2}, std::span(raw).subspan(1)};
    quant::W4Matrix matrix{codes, scales, 33};
    std::vector<float> expected(66);
    expected[0] = -3.5F; expected[1] = 3.5F; expected[31] = -0.5F; expected[32] = 6.F;
    expected[33] = -0.5F; expected[34] = 0.25F; expected[65] = -28.F;
    check(quant::dequantize(matrix) == expected, "W4 nibble order, sign, tail or row stride");
    const auto reject = [&] { rejects<ParseError>([&] { (void)quant::dequantize(matrix); }); };
    for (const auto bad : {0x08, 0x80, 0x88}) {
        packed[17] = static_cast<std::byte>(bad); reject();
    }
    packed[17] = std::byte{0x1e};
    packed[16] = std::byte{0x13}; reject(); packed[16] = std::byte{0x03};
    packed[33] = std::byte{0xf9}; reject(); packed[33] = std::byte{0x09};
    matrix.columns = 0; reject(); matrix.columns = 32; reject(); matrix.columns = 33;
    codes.dtype = DType::I8; reject(); codes.dtype = DType::U8;
    codes.bytes = codes.bytes.first(33); reject(); codes.bytes = packed;
    scales.shape = {1, 4}; reject(); scales.shape = {2, 2};
    for (float bad : {0.F, -1.F, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()}) {
        std::memcpy(raw.data() + 13, &bad, sizeof(bad));
        reject();
    }
}

void binding() {
    const Qwen3Config c{4, 6, 1, 2, 1, 4, 8, 2048, 1e-6F, 1e6F, DType::BF16, {}};
    safetensors::Archive archive;
    archive.metadata.emplace("leaf_quant", quant::w8_format);
    const std::array<std::byte, 64> bytes{};
    const std::array<float, 8> ones{1, 1, 1, 1, 1, 1, 1, 1};
    const auto add = [&](std::string name, DType type, std::vector<std::int64_t> shape) {
        const auto size = tensor_byte_size(type, shape);
        std::span<const std::byte> payload = bytes;
        if (type == DType::F32) payload = std::as_bytes(std::span(ones));
        archive.tensors.emplace(name, TensorView{type, std::move(shape), payload.first(size)});
    };
    add("model.embed_tokens.weight", DType::BF16, {8, 4});
    add("model.norm.weight", DType::BF16, {4});
    const std::string prefix = "model.layers.0.";
    for (const auto* norm : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"})
        add(prefix + norm + ".weight", DType::BF16, {4});
    const auto proj = [&](const char* name, int n, int k) {
        const auto key = prefix + name + "_proj.weight";
        add(key, DType::I8, {n, k});
        add(key + ".scale", DType::F32, {n, 1});
    };
    proj("self_attn.q", 8, 4); proj("self_attn.k", 4, 4); proj("self_attn.v", 4, 4); proj("self_attn.o", 4, 8);
    proj("mlp.gate", 6, 4); proj("mlp.up", 6, 4); proj("mlp.down", 4, 6);
    const auto w = bind_qwen3_w8(c, archive);
    const auto key = prefix + "self_attn.q_proj.weight";
    check(w.layers.size() == 1 && &w.lm_head() == &w.embedding &&
          &w.layers[0].q_proj.codes == &archive.tensors.at(key) &&
          &w.layers[0].q_proj.scales == &archive.tensors.at(key + ".scale"), "W8 binding lost archive views");
    rejects<WeightError>([&] { (void)bind_qwen3_weights(c, archive); });
    rejects<ParseError>([&] { (void)bind_qwen3_w4(c, archive); });
    auto w4 = archive;
    w4.metadata.at("leaf_quant") = quant::w4_format;
    for (auto& [name, t] : w4.tensors) {
        if (t.dtype != DType::I8) continue;
        t.dtype = DType::U8;
        t.shape[1] = (t.shape[1] + 1) / 2;
        t.bytes = t.bytes.first(tensor_byte_size(t.dtype, t.shape));
    }
    const auto bound = bind_qwen3_w4(c, w4);
    check(bound.layers.front().q_proj.columns == 4 && bound.layers.front().down_proj.columns == 6 &&
          &bound.layers[0].q_proj.codes == &w4.tensors.at(key) && &bound.lm_head() == &bound.embedding,
          "W4 logical dimensions or archive binding");
    rejects<ParseError>([&] { (void)bind_qwen3_w8(c, w4); });
    rejects<WeightError>([&] { (void)bind_qwen3_weights(c, w4); });
    w4.tensors.at(key).shape = {4, 4};
    rejects<WeightError>([&] { (void)bind_qwen3_w4(c, w4); });
    w4.tensors.at(key).shape = {8, 2};
    w4.tensors.erase(key + ".scale");
    rejects<WeightError>([&] { (void)bind_qwen3_w4(c, w4); });
    const auto reject = [&] { rejects<WeightError>([&] { (void)bind_qwen3_w8(c, archive); }); };
    add(key + ".zero_points", DType::I8, {8, 1}); reject();
    archive.tensors.erase(key + ".zero_points");
    auto& scale = archive.tensors.at(key + ".scale");
    scale.shape = {1, 8}; reject(); scale.shape = {8, 1};
    archive.tensors.at(key).shape = {4, 8}; reject(); archive.tensors.at(key).shape = {8, 4};
    archive.tensors.erase(key + ".scale");
    add(key + ".unexpected", DType::F32, {8, 1}); reject();
}

// Optional full-checkpoint pass. The original BF16 file, not the encoded
// matrix or converter, supplies the reference values and group maxima.
template<bool W4>
void checkpoint(const std::filesystem::path& dir, const std::filesystem::path& file) {
    constexpr std::size_t group_size = W4 ? 32 : 128;
    constexpr float limit = W4 ? 7.F : 127.F;
    const auto c = load_qwen3_config(dir);
    const MappedModelWeights original(dir / "model.safetensors", c);
    const std::conditional_t<W4, MappedW4ModelWeights, MappedW8ModelWeights> packed(file, c);
    bool ls3 = false;
    if constexpr (W4) ls3 = packed.uses_ls3();
    rejects<ParseError>([&] {
        std::conditional_t<W4, MappedW8ModelWeights, MappedW4ModelWeights> wrong(file, c);
    });
    rejects<ParseError>([&] { MappedModelWeights wrong(file, c); });
    const auto& a = original.weights();
    const auto& b = packed.weights();
    const auto unchanged = [](const TensorView& x, const TensorView& y) {
        check(x.dtype == y.dtype && x.shape == y.shape && std::ranges::equal(x.bytes, y.bytes),
              "floating weights changed");
    };
    unchanged(a.embedding, b.embedding);
    unchanged(a.final_norm, b.final_norm);
    check(&b.lm_head() == &b.embedding && b.layers.size() == a.layers.size(), "invalid model layout");
    std::size_t matrices = 0, count = 0;
    double squared = 0, total = 0;
    const auto compare = [&](const TensorView& bf, const auto& q) {
        const auto decoded = quant::dequantize(q);
        const auto k = static_cast<std::size_t>(bf.shape[1]);
        if constexpr (W4) check(q.columns == bf.shape[1], "wrong W4 logical width");
        else check(q.codes.shape == bf.shape, "wrong W8 shape");
        check(decoded.size() * 2 == bf.bytes.size(), "wrong decoded size");
        ++matrices;
        count += decoded.size();
        const auto bf16 = [&](std::size_t i) {
            std::uint16_t bits;
            std::memcpy(&bits, bf.bytes.data() + i * 2, sizeof(bits));
            return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
        };
        for (std::size_t row = 0; row < decoded.size(); row += k) {
            for (std::size_t col = 0; col < k; col += group_size) {
                const auto end = std::min(k, col + group_size);
                float maximum = 0;
                for (auto j = col; j < end; ++j) maximum = std::max(maximum, std::abs(bf16(row + j)));
                float scale = maximum == 0 ? 1.0F : maximum / limit;
                const auto encode = [&](float x) {
                    return std::clamp(std::nearbyint(x / scale), -limit, limit);
                };
                if (ls3 && maximum > 0) {
                    for (int iter = 0; iter < 3; ++iter) {
                        float dot = 0, norm = 0;
                        for (auto j = col; j < end; ++j) {
                            const float w = bf16(row + j), code = encode(w);
                            dot += w * code;
                            norm += code * code;
                        }
                        check(norm > 0, "empty LS3 group");
                        scale = dot / norm;
                    }
                }
                const auto group = (row / k) * ((k + group_size - 1) / group_size) + col / group_size;
                check(std::memcmp(q.scales.bytes.data() + group * sizeof(float), &scale, sizeof(float)) == 0,
                      "scale differs from the original BF16 group");
                for (auto j = col; j < end; ++j) {
                    const auto expected = bf16(row + j);
                    const double error = static_cast<double>(decoded[row + j]) - expected;
                    // A fitted scale may clip outliers. Every W4 value, including
                    // saturated codes, must still reproduce the independent reference.
                    if (!ls3 || std::abs(expected) <= limit * scale)
                        check(std::isfinite(error) && std::abs(error) <= 0.50002 * scale, "error exceeds half step");
                    if constexpr (W4) {
                        const auto code = static_cast<int>(encode(expected));
                        check(std::isfinite(error) && decoded[row + j] == code * scale, "W4 value mismatch");
                        const auto index = (row / k) * ((k + 1) / 2) + j / 2;
                        const auto byte = std::to_integer<unsigned>(q.codes.bytes[index]);
                        check(((byte >> (4 * (j % 2))) & 15U) == (static_cast<unsigned>(code) & 15U),
                              "packed code differs from independent nearest-even reference");
                    }
                    squared += error * error;
                    total += static_cast<double>(expected) * expected;
                }
            }
        }
    };
    for (std::size_t i = 0; i < b.layers.size(); ++i) {
        const auto& x = a.layers[i];
        const auto& y = b.layers[i];
        unchanged(x.input_norm, y.input_norm); unchanged(x.post_attention_norm, y.post_attention_norm);
        unchanged(x.q_norm, y.q_norm); unchanged(x.k_norm, y.k_norm);
        compare(x.q_proj, y.q_proj); compare(x.k_proj, y.k_proj); compare(x.v_proj, y.v_proj);
        compare(x.o_proj, y.o_proj); compare(x.gate_proj, y.gate_proj); compare(x.up_proj, y.up_proj);
        compare(x.down_proj, y.down_proj);
    }
    std::cout << (ls3 ? "W4-LS3" : W4 ? "W4" : "W8") << " matrices=" << matrices << " values=" << count
              << " rmse=" << std::sqrt(squared / count)
              << " relative_l2=" << std::sqrt(squared / total) << '\n';
}
} // namespace

int main(int argc, char** argv) {
    const bool w4 = argc == 4 && std::string_view(argv[3]) == "--w4";
    if (argc != 1 && argc != 3 && !w4) return 2;
    try {
        container();
        tail_and_values();
        binding();
        packed_tail();
        if (w4) checkpoint<true>(argv[1], argv[2]);
        else if (argc == 3) checkpoint<false>(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
