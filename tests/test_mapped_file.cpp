#include "mapped_file.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

namespace {
template<class Error>
bool rejects(const std::filesystem::path& path) {
    try {
        const leaf::MappedFile file(path);
    } catch (const Error&) {
        return true;
    }
    return false;
}
}

int main(int argc, char** argv) {
    using leaf::MappedFile;
    static_assert(!std::is_copy_constructible_v<MappedFile>);
    static_assert(std::is_nothrow_move_constructible_v<MappedFile>);
    static_assert(std::is_nothrow_move_assignable_v<MappedFile>);
    if (argc != 2) return 1;
    const std::filesystem::path fixtures(argv[1]);
    const std::array expected{std::byte{'K'}, std::byte{'V'}, std::byte{'\n'}};
    MappedFile file(fixtures / "payload");
    const auto bytes = file.bytes();
    if (bytes.size() != expected.size() || bytes[0] != expected[0] ||
        bytes[1] != expected[1] || bytes[2] != expected[2]) {
        std::cerr << "unexpected mapped bytes\n";
        return 1;
    }
    MappedFile moved(std::move(file));
    MappedFile dest(fixtures / "payload");
    dest = std::move(moved);
    if (!file.bytes().empty() || !moved.bytes().empty() ||
        dest.bytes().data() != bytes.data() || dest.bytes().size() != expected.size()) {
        std::cerr << "mapping ownership was not transferred\n";
        return 1;
    }
    MappedFile empty(fixtures / "empty");
    if (!empty.bytes().empty() || !rejects<std::system_error>(fixtures / "missing") ||
        !rejects<std::invalid_argument>(fixtures)) {
        std::cerr << "unexpected result for empty, missing, or non-regular file\n";
        return 1;
    }
    return 0;
}
