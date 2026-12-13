#include "cuda_common.cuh"
#include "chimera/backend/cuda_backend.hpp"

#include <map>
#include <mutex>
#include <unordered_map>

namespace chimera::cuda {
namespace {

// Block sizes are tracked host-side. A device pointer must never be
// dereferenced on the host, so the allocator cannot store a size header
// inside the device block.
std::mutex g_mutex;
std::multimap<std::size_t, void*> g_free;            // free blocks, by size
std::unordered_map<void*, std::size_t> g_sizes;      // live blocks, by pointer
std::size_t g_live = 0;
std::size_t g_reserved = 0;
bool g_device_ready = false;

void ensure_device() {
    int count = 0;
    CHIMERA_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) throw std::runtime_error("no CUDA device available");
    if (!g_device_ready) {
        CHIMERA_CUDA_CHECK(cudaSetDevice(0));
        g_device_ready = true;
    }
}

}  // namespace

bool available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

int device_count() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

DeviceInfo describe(int index) {
    cudaDeviceProp prop{};
    CHIMERA_CUDA_CHECK(cudaGetDeviceProperties(&prop, index));
    DeviceInfo info;
    info.index = index;
    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.total_memory = prop.totalGlobalMem;
    info.multiprocessors = prop.multiProcessorCount;
    // CUDA 13 removed the clockRate field from cudaDeviceProp; the attribute query
    // is the stable spelling and works on CUDA 12 as well.
    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, index) == cudaSuccess) {
        info.clock_mhz = static_cast<unsigned>(clock_khz / 1000);
    } else {
        info.clock_mhz = 0;
    }
    info.supports_bf16 = prop.major >= 8;
    info.supports_tensor_cores = prop.major >= 7;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        info.free_memory = free_bytes;
    }
    return info;
}

void* allocate(std::size_t bytes) {
    ensure_device();
    if (bytes == 0) bytes = 1;
    std::lock_guard<std::mutex> lock(g_mutex);

    auto reusable = g_free.lower_bound(bytes);
    if (reusable != g_free.end()) {
        void* pointer = reusable->second;
        const std::size_t block = reusable->first;
        g_free.erase(reusable);
        g_sizes.emplace(pointer, block);
        g_live += block;
        return pointer;
    }

    void* pointer = nullptr;
    CHIMERA_CUDA_CHECK(cudaMalloc(&pointer, bytes));
    g_sizes.emplace(pointer, bytes);
    g_live += bytes;
    g_reserved += bytes;
    return pointer;
}

void release(void* pointer) noexcept {
    if (pointer == nullptr) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto entry = g_sizes.find(pointer);
    if (entry == g_sizes.end()) return;  // unknown or already released
    const std::size_t block = entry->second;
    g_sizes.erase(entry);
    if (g_live >= block) g_live -= block;
    g_free.emplace(block, pointer);
}

void trim() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto& entry : g_free) {
        cudaFree(entry.second);
        if (g_reserved >= entry.first) g_reserved -= entry.first;
    }
    g_free.clear();
}

std::size_t bytes_live() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_live;
}

std::size_t bytes_reserved() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_reserved;
}

void* host_allocate(std::size_t bytes) {
    void* pointer = nullptr;
    CHIMERA_CUDA_CHECK(
        cudaHostAlloc(&pointer, bytes == 0 ? 1 : bytes, cudaHostAllocDefault));
    return pointer;
}

void host_release(void* pointer) noexcept {
    if (pointer != nullptr) cudaFreeHost(pointer);
}

void copy_to_device(void* destination, const void* source, std::size_t bytes) {
    CHIMERA_CUDA_CHECK(
        cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice));
}

void copy_to_host(void* destination, const void* source, std::size_t bytes) {
    CHIMERA_CUDA_CHECK(
        cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost));
}

}  // namespace chimera::cuda
