#include "cuda_common.cuh"
#include "chimera/backend/cuda_backend.hpp"

#include <map>
#include <mutex>

namespace chimera::cuda {
namespace {

// Header keeps the block size so release() can return it to the right bucket.
constexpr std::size_t kHeader = 64;

std::mutex g_mutex;
std::multimap<std::size_t, void*> g_free;  // usable bytes -> user pointer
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
    info.clock_mhz = prop.clockRate / 1000;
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
    auto it = g_free.lower_bound(bytes);
    if (it != g_free.end()) {
        void* pointer = it->second;
        g_free.erase(it);
        g_live += bytes;
        return pointer;
    }
    void* base = nullptr;
    CHIMERA_CUDA_CHECK(cudaMalloc(&base, bytes + kHeader));
    *reinterpret_cast<std::size_t*>(base) = bytes;
    g_live += bytes;
    g_reserved += bytes + kHeader;
    return static_cast<char*>(base) + kHeader;
}

void release(void* pointer) noexcept {
    if (pointer == nullptr) return;
    void* base = static_cast<char*>(pointer) - kHeader;
    const std::size_t bytes = *reinterpret_cast<std::size_t*>(base);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_live >= bytes) g_live -= bytes;
    g_free.emplace(bytes, pointer);
}

void trim() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto& entry : g_free) {
        void* base = static_cast<char*>(entry.second) - kHeader;
        cudaFree(base);
        g_reserved -= entry.first + kHeader;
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
