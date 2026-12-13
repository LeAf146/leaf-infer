#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace leaf::json {

struct Value {
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value, std::less<>>;
    using Data = std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t,
                              double, std::string, Array, Object>;
    Data data = nullptr;
};

struct Limits {
    std::size_t max_bytes = 32U * 1024 * 1024;
    std::size_t max_nodes = 1'000'000;
    std::size_t max_depth = 128; // Number of open containers, capped at 128.
};

class ParseError : public std::runtime_error {
public:
    ParseError(std::size_t offset, const char* reason);
    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
private:
    std::size_t offset_;
};

[[nodiscard]] Value parse(std::string_view input, Limits limits = {});

} // namespace leaf::json
