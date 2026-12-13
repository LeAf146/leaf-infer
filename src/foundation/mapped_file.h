#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace leaf {

// The mapped file must not be truncated or modified during any active borrow.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;

private:
    void reset() noexcept;
    void* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace leaf
