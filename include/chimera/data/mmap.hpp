#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace chimera::data {

// Read-only memory mapping. Windows uses CreateFileMappingW/MapViewOfFile; POSIX uses
// mmap. The mapping is released in the destructor. Move-only.
class MemoryMappedFile {
public:
    explicit MemoryMappedFile(const std::string& path);
    ~MemoryMappedFile();

    MemoryMappedFile(const MemoryMappedFile&) = delete;
    MemoryMappedFile& operator=(const MemoryMappedFile&) = delete;
    MemoryMappedFile(MemoryMappedFile&& other) noexcept;
    MemoryMappedFile& operator=(MemoryMappedFile&& other) noexcept;

    [[nodiscard]] const std::uint8_t* data() const noexcept { return view_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept;

    void* file_ = nullptr;
    void* mapping_ = nullptr;
    const std::uint8_t* view_ = nullptr;
    std::size_t size_ = 0;
#ifndef _WIN32
    int descriptor_ = -1;
#endif
};

} // namespace chimera::data
