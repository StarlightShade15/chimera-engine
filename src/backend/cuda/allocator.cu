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
struct Block {
    int device;
    std::size_t bytes;
};
std::map<int, std::multimap<std::size_t, void*>> g_free;
std::unordered_map<void*, Block> g_sizes;
std::size_t g_live = 0;
std::size_t g_reserved = 0;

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
    int previous = 0;
    CHIMERA_CUDA_CHECK(cudaGetDevice(&previous));
    CHIMERA_CUDA_CHECK(cudaSetDevice(index));
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        info.free_memory = free_bytes;
    }
    CHIMERA_CUDA_CHECK(cudaSetDevice(previous));
    return info;
}

void* allocate(std::size_t bytes) {
    int id = 0;
    CHIMERA_CUDA_CHECK(cudaGetDevice(&id));
    if (bytes == 0) bytes = 1;
    std::lock_guard<std::mutex> lock(g_mutex);

    auto& pool = g_free[id];
    auto reusable = pool.lower_bound(bytes);
    if (reusable != pool.end()) {
        void* pointer = reusable->second;
        const std::size_t block = reusable->first;
        pool.erase(reusable);
        g_sizes.emplace(pointer, Block{id, block});
        g_live += block;
        return pointer;
    }

    void* pointer = nullptr;
    CHIMERA_CUDA_CHECK(cudaMalloc(&pointer, bytes));
    g_sizes.emplace(pointer, Block{id, bytes});
    g_live += bytes;
    g_reserved += bytes;
    return pointer;
}

void release(void* pointer) noexcept {
    if (pointer == nullptr) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto entry = g_sizes.find(pointer);
    if (entry == g_sizes.end()) return;  // unknown or already released
    const auto block = entry->second;
    g_sizes.erase(entry);
    g_live -= block.bytes;
    g_free.at(block.device).emplace(block.bytes, pointer);
}

void trim() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    int prior = 0;
    if (cudaGetDevice(&prior) != cudaSuccess) return;
    for (auto& [id, pool] : g_free) {
        if (cudaSetDevice(id) != cudaSuccess) continue;
        for (auto it = pool.begin(); it != pool.end();) {
            if (cudaFree(it->second) != cudaSuccess) {
                ++it;
                continue;
            }
            g_reserved -= it->first;
            it = pool.erase(it);
        }
    }
    cudaSetDevice(prior);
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
        cudaHostAlloc(&pointer, bytes == 0 ? 1 : bytes, cudaHostAllocPortable));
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
