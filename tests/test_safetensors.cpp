#include "mapped_file.h"
#include "safetensors.h"

#include <iostream>
#include <string_view>

namespace st = leaf::safetensors;
namespace {
std::vector<std::byte> container(std::string_view header, std::size_t payload = 0) {
    const auto length = static_cast<std::uint64_t>(header.size());
    std::vector<std::byte> out;
    for (unsigned i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>((length >> (i * 8)) & 255));
    for (const auto c : header) out.push_back(static_cast<std::byte>(c));
    out.resize(out.size() + payload, std::byte{0x2a});
    return out;
}

bool rejects(std::span<const std::byte> bytes, std::string_view expected) {
    try {
        (void)st::parse(bytes);
        std::cerr << "unexpectedly accepted archive for case: " << expected << '\n';
    } catch (const st::ParseError& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos) return true;
        std::cerr << "expected: " << expected << "; got: " << error.what() << '\n';
    }
    return false;
}
} // namespace

int main(int argc, char** argv) {
    constexpr std::string_view header = R"({"b":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"a":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]},"z":{"dtype":"F16","shape":[0],"data_offsets":[4,4]},"__metadata__":{"format":"pt"}}  )";
    const auto bytes = container(header, 6);
    const auto archive = st::parse(bytes);
    const auto& a = archive.tensors.at("a");
    if (archive.tensors.size() != 3 || a.dtype != leaf::DType::BF16 ||
        a.shape != std::vector<std::int64_t>{1} || a.bytes.size() != 2 ||
        a.bytes.data() != bytes.data() + 8 + header.size() + 4 || a.bytes[0] != std::byte{0x2a} ||
        !archive.tensors.at("z").bytes.empty() || !archive.tensors.at("b").shape.empty() ||
        archive.metadata.at("format") != "pt" || !st::parse(container("{}")).tensors.empty()) {
        std::cerr << "unexpected parsed archive\n";
        return 1;
    }
    auto oversized = container("{}");
    oversized[4] = std::byte{1};
    if (!rejects({}, "truncated header length") || !rejects(oversized, "header too large") ||
        !rejects(std::span(bytes).first(8 + header.size() - 1), "truncated header") ||
        !rejects(std::span(bytes).first(bytes.size() - 1), "invalid tensor byte range")) return 1;
    struct Invalid { std::string_view header; std::size_t payload; std::string_view expected; };
    for (const auto& test : {
             Invalid{"[]", 0, "header must start"},
             Invalid{"{}\n", 0, "invalid header padding"},
             Invalid{R"({"a":1,"a":2})", 0, "duplicate object key"},
             Invalid{R"({"__metadata__":{"key":1}})", 0, "metadata values must be strings"},
             Invalid{R"({"x":{"dtype":"U8","shape":[],"data_offsets":[0,1]}})", 1, "unsupported tensor dtype"},
             Invalid{R"({"x":{"dtype":"BF16","shape":[-1],"data_offsets":[0,0]}})", 0, "nonnegative integer"},
             Invalid{R"({"x":{"dtype":"BF16","shape":[18446744073709551615],"data_offsets":[0,0]}})", 0, "exceeds int64_t"},
             Invalid{R"({"x":{"dtype":"F32","shape":[9223372036854775807,5],"data_offsets":[0,0]}})", 0, "overflows"},
             Invalid{R"({"x":{"dtype":"F32","shape":[9223372036854775807],"data_offsets":[0,0]}})", 0, "overflows"},
             Invalid{R"({"x":{"dtype":"F32","shape":[],"data_offsets":[4,0]}})", 4, "invalid tensor byte range"},
             Invalid{R"({"x":{"dtype":"F32","shape":[],"data_offsets":[0,2]}})", 2, "does not match dtype and shape"},
             Invalid{R"({"x":{"dtype":"BF16","shape":[],"data_offsets":[2,4]}})", 4, "leave a hole"},
             Invalid{R"({"x":{"dtype":"BF16","shape":[],"data_offsets":[0,2]},"y":{"dtype":"BF16","shape":[],"data_offsets":[0,2]}})", 2, "overlap"},
             Invalid{"{}", 1, "unindexed bytes"},
         }) {
        if (!rejects(container(test.header, test.payload), test.expected)) return 1;
    }
    if (argc == 2) {
        const leaf::MappedFile checkpoint(argv[1]);
        const auto model = st::parse(checkpoint.bytes());
        const auto& embedding = model.tensors.at("model.embed_tokens.weight");
        if (embedding.dtype != leaf::DType::BF16 || embedding.shape != std::vector<std::int64_t>{151936, 1024}) {
            std::cerr << "unexpected Qwen3 embedding metadata\n";
            return 1;
        }
        std::cout << "Validated " << model.tensors.size() << " Qwen3 tensors\n";
    }
}
