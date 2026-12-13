#include "mapped_file.h"

#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace leaf {
namespace {
struct FileDescriptor {
    int value;
    ~FileDescriptor() { if (value >= 0) ::close(value); }
};

[[noreturn]] void file_error(const char* operation, const std::filesystem::path& path) {
    const int error = errno;
    throw std::system_error(error, std::generic_category(), operation + (": " + path.string()));
}
} // namespace

MappedFile::MappedFile(const std::filesystem::path& path) {
    const FileDescriptor fd{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    if (fd.value < 0) file_error("open", path);
    struct stat info{};
    if (::fstat(fd.value, &info) < 0) file_error("fstat", path);
    if (!S_ISREG(info.st_mode)) throw std::invalid_argument("not a regular file: " + path.string());
    if (!std::in_range<std::ptrdiff_t>(info.st_size) || info.st_size < 0) {
        throw std::overflow_error("file too large to map: " + path.string());
    }
    if (info.st_size == 0) return;
    const auto size = static_cast<std::size_t>(info.st_size);
    void* data = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd.value, 0);
    if (data == MAP_FAILED) file_error("mmap", path);
    data_ = data;
    size_ = size;
}

MappedFile::~MappedFile() { reset(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

std::span<const std::byte> MappedFile::bytes() const noexcept {
    if (size_ == 0) return {};
    return {static_cast<const std::byte*>(data_), size_};
}

void MappedFile::reset() noexcept {
    if (size_ != 0) ::munmap(data_, size_);
    data_ = nullptr;
    size_ = 0;
}

} // namespace leaf
