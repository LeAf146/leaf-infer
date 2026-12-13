#include "dtype.h"

#include <iostream>

namespace {
template<class Error, class F>
bool throws(F f) {
    try { f(); } catch (const Error&) { return true; } catch (...) {}
    return false;
}
}

int main() {
    using namespace leaf;
    constexpr auto max = std::numeric_limits<std::int64_t>::max();
    constexpr std::int64_t normal[]{2, 3, 4};
    constexpr std::int64_t empty[]{max, max, 0};
    constexpr std::int64_t invalid[]{0, -1};
    constexpr std::int64_t huge[]{max, max, 5};
    constexpr std::int64_t byte_overflow[]{max};
    static_assert(dtype_size(DType::I32) == 4);
    static_assert(tensor_byte_size(DType::I32, normal) == 96);
    static_assert(dtype_size(DType::F16) == 2);
    static_assert(tensor_byte_size(DType::F32, {}) == 4);
    static_assert(tensor_byte_size(DType::BF16, normal) == 48);
    static_assert(element_count(empty) == 0);
    if (!throws<std::invalid_argument>([&] { (void)element_count(invalid); }) ||
        !throws<std::invalid_argument>([&] { (void)tensor_byte_size(static_cast<DType>(255), empty); }) ||
        !throws<std::overflow_error>([&] { (void)element_count(huge); }) ||
        !throws<std::overflow_error>([&] { (void)tensor_byte_size(DType::F32, byte_overflow); })) {
        std::cerr << "Expected dtype/shape validation error was not raised\n";
        return 1;
    }
    return 0;
}
