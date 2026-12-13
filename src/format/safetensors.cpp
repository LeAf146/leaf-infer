#include "safetensors.h"

#include "json.h"
#include "quant_format.h"

#include <algorithm>
#include <string_view>
#include <utility>

namespace leaf::safetensors {
namespace {
constexpr std::size_t prefix_size = 8;
constexpr auto header_limits = json::Limits{.max_bytes = 32U * 1024 * 1024, .max_depth = 8};

[[noreturn]] void fail(const char* reason) { throw ParseError(reason); }

template<class T>
const T& as(const json::Value& value, const char* reason) {
    if (const auto* result = std::get_if<T>(&value.data)) return *result;
    fail(reason);
}

const json::Value& field(const json::Value::Object& object, std::string_view name) {
    if (const auto it = object.find(name); it != object.end()) return it->second;
    throw ParseError("missing tensor field: " + std::string(name));
}

enum class Format { Floating, W8, W4 };

DType dtype_from_name(std::string_view name, Format format) {
    if (format == Format::W8 && name == "I8") return DType::I8;
    if (format == Format::W4 && name == "U8") return DType::U8;
    if (name == "F32") return DType::F32;
    if (name == "F16") return DType::F16;
    if (name == "BF16") return DType::BF16;
    fail("unsupported tensor dtype");
}

json::Value parse_header(std::span<const std::byte> file) {
    if (file.empty() || file.front() != std::byte{'{'}) fail("header must start with '{'");
    const std::string_view text(reinterpret_cast<const char*>(file.data()), file.size());
    // The container permits trailing ASCII spaces after the closing brace.
    if (text[text.find_last_not_of(' ')] != '}') fail("invalid header padding or closing brace");
    try {
        return json::parse(text, header_limits);
    } catch (const json::ParseError& error) {
        throw ParseError(error.what());
    }
}

struct Entry {
    const std::string* name;
    DType dtype;
    std::vector<std::int64_t> shape;
    std::size_t begin;
    std::size_t end;
};

Entry parse_entry(const std::string& name, const json::Value& value, std::size_t payload_size, Format format) {
    const auto& object = as<json::Value::Object>(value, "tensor entry must be an object");
    if (object.size() != 3) fail("tensor entry must contain dtype, shape and data_offsets");
    const auto dtype = dtype_from_name(as<std::string>(field(object, "dtype"), "dtype must be a string"), format);
    const auto& dims = as<json::Value::Array>(field(object, "shape"), "shape must be an array");
    std::vector<std::int64_t> shape;
    shape.reserve(dims.size());
    for (const auto& dim : dims) {
        const auto n = as<std::uint64_t>(dim, "dimension must be a nonnegative integer");
        if (!std::in_range<std::int64_t>(n)) fail("dimension exceeds int64_t");
        shape.push_back(static_cast<std::int64_t>(n));
    }
    const auto& offsets = as<json::Value::Array>(field(object, "data_offsets"), "data_offsets must be an array");
    if (offsets.size() != 2) fail("data_offsets must contain two elements");
    const auto begin = as<std::uint64_t>(offsets[0], "offset must be a nonnegative integer");
    const auto end = as<std::uint64_t>(offsets[1], "offset must be a nonnegative integer");
    if (begin > end || end > payload_size) fail("invalid tensor byte range");
    std::size_t required;
    try {
        required = tensor_byte_size(dtype, shape);
    } catch (const std::overflow_error&) {
        fail("tensor byte size overflows size_t");
    }
    if (required != end - begin) fail("tensor range does not match dtype and shape");
    return {&name, dtype, std::move(shape), static_cast<std::size_t>(begin), static_cast<std::size_t>(end)};
}

Archive parse_archive(std::span<const std::byte> file, Format format) {
    if (file.size() < prefix_size) fail("truncated header length");
    std::uint64_t header_size = 0;
    for (std::size_t i = 0; i < prefix_size; ++i) {
        header_size |= std::to_integer<std::uint64_t>(file[i]) << (8 * i);
    }
    if (header_size > header_limits.max_bytes) fail("header too large");
    const auto body = file.subspan(prefix_size);
    if (header_size > body.size()) fail("truncated header");
    const auto size = static_cast<std::size_t>(header_size);
    const auto parsed = parse_header(body.first(size));
    const auto& object = as<json::Value::Object>(parsed, "header must be an object");
    const auto payload = body.subspan(size);
    Archive archive;
    std::vector<Entry> entries;
    entries.reserve(object.size());
    for (const auto& [name, value] : object) {
        if (name == "__metadata__") {
            for (const auto& [key, val] : as<json::Value::Object>(value, "metadata must be an object")) {
                archive.metadata.emplace(key, as<std::string>(val, "metadata values must be strings"));
            }
        } else {
            try {
                entries.push_back(parse_entry(name, value, payload.size(), format));
            } catch (const ParseError& error) {
                throw ParseError("tensor '" + name + "': " + error.what());
            }
        }
    }
    // Sort zero-length intervals before nonempty intervals at the same offset.
    std::ranges::sort(entries, [](const Entry& a, const Entry& b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    std::size_t cursor = 0;
    for (const auto& entry : entries) {
        if (entry.begin != cursor) fail("tensor ranges overlap or leave a hole");
        cursor = entry.end;
    }
    if (cursor != payload.size()) fail("unindexed bytes at end of payload");
    for (auto& entry : entries) {
        archive.tensors.emplace(*entry.name, TensorView{entry.dtype, std::move(entry.shape),
            payload.subspan(entry.begin, entry.end - entry.begin)});
    }
    if (format == Format::W8) quant::check_w8_metadata(archive);
    else if (format == Format::W4) quant::check_w4_metadata(archive);
    else if (archive.metadata.contains("leaf_quant")) fail("quantized weights require explicit loading");
    return archive;
}
} // namespace

Archive parse(std::span<const std::byte> file) {
    return parse_archive(file, Format::Floating);
}

Archive parse_w8(std::span<const std::byte> file) {
    return parse_archive(file, Format::W8);
}

Archive parse_w4(std::span<const std::byte> file) {
    return parse_archive(file, Format::W4);
}

} // namespace leaf::safetensors
