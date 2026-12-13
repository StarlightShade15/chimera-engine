#include "chimera/data/mmap.hpp"

#include <filesystem>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace chimera::data {

#ifdef _WIN32

MemoryMappedFile::MemoryMappedFile(const std::string& path) {
    const auto wide = std::filesystem::path(path).wstring();
    const HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open file: " + path);
    }
    file_ = file;

    LARGE_INTEGER size{};
    if (GetFileSizeEx(file, &size) == 0) {
        release();
        throw std::runtime_error("cannot stat file: " + path);
    }
    size_ = static_cast<std::size_t>(size.QuadPart);
    if (size_ == 0) return; // an empty file has no view but is valid

    const HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) {
        release();
        throw std::runtime_error("cannot map file: " + path);
    }
    mapping_ = mapping;

    const auto view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        release();
        throw std::runtime_error("cannot map a view of: " + path);
    }
    view_ = static_cast<const std::uint8_t*>(view);
}

MemoryMappedFile::~MemoryMappedFile() { release(); }

void MemoryMappedFile::release() noexcept {
    if (view_ != nullptr) UnmapViewOfFile(view_);
    if (mapping_ != nullptr) CloseHandle(static_cast<HANDLE>(mapping_));
    if (file_ != nullptr) CloseHandle(static_cast<HANDLE>(file_));
    view_ = nullptr;
    mapping_ = nullptr;
    file_ = nullptr;
    size_ = 0;
}

#else

MemoryMappedFile::MemoryMappedFile(const std::string& path) {
    descriptor_ = ::open(path.c_str(), O_RDONLY);
    if (descriptor_ < 0) throw std::runtime_error("cannot open file: " + path);

    struct stat information {};
    if (::fstat(descriptor_, &information) != 0) {
        release();
        throw std::runtime_error("cannot stat file: " + path);
    }
    size_ = static_cast<std::size_t>(information.st_size);
    if (size_ == 0) return;

    void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, descriptor_, 0);
    if (view == MAP_FAILED) {
        release();
        throw std::runtime_error("cannot map file: " + path);
    }
    view_ = static_cast<const std::uint8_t*>(view);
}

MemoryMappedFile::~MemoryMappedFile() { release(); }

void MemoryMappedFile::release() noexcept {
    if (view_ != nullptr) ::munmap(const_cast<std::uint8_t*>(view_), size_);
    if (descriptor_ >= 0) ::close(descriptor_);
    view_ = nullptr;
    descriptor_ = -1;
    size_ = 0;
}

#endif

MemoryMappedFile::MemoryMappedFile(MemoryMappedFile&& other) noexcept {
    *this = std::move(other);
}

MemoryMappedFile& MemoryMappedFile::operator=(MemoryMappedFile&& other) noexcept {
    if (this == &other) return *this;
    release();
    file_ = std::exchange(other.file_, nullptr);
    mapping_ = std::exchange(other.mapping_, nullptr);
    view_ = std::exchange(other.view_, nullptr);
    size_ = std::exchange(other.size_, 0);
#ifndef _WIN32
    descriptor_ = std::exchange(other.descriptor_, -1);
#endif
    return *this;
}

} // namespace chimera::data
