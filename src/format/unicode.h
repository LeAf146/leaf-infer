#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace leaf::unicode {

class Utf8Error : public std::runtime_error {
public:
    explicit Utf8Error(std::size_t offset);
    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
private:
    std::size_t offset_;
};

// Reads one scalar; advances offset only on success. EOF is an error here.
[[nodiscard]] char32_t read_utf8(std::string_view input, std::size_t& offset);
void append_utf8(std::string& output, char32_t scalar);
[[nodiscard]] std::string normalize_nfc(std::string_view input);
[[nodiscard]] bool is_letter(char32_t scalar) noexcept;
[[nodiscard]] bool is_number(char32_t scalar) noexcept;
[[nodiscard]] bool is_white_space(char32_t scalar) noexcept;

} // namespace leaf::unicode
