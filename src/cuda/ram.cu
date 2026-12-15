#include "mflashkv/ram.hpp"

#include <cuda_runtime.h>
#include <cerrno>
#include <cstring>
#include <limits>
#include <new>
#include <mutex>
#include <vector>

namespace mflashkv::cuda {

namespace {
using RamStream = cudaStream_t;
constexpr uint32_t kMaxLaunchBlocks = 0x7fffffffU;

int select_gpu(int gpu) {
    if (gpu < 0)
        return -EINVAL;
    const cudaError_t e = cudaSetDevice(gpu);
    if (e == cudaSuccess)
        return 0;
    (void)cudaGetLastError();
    return e == cudaErrorInvalidDevice ? -ENODEV : -EIO;
}

int launch_status() {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess)
        return 0;
    (void)cudaGetLastError();
    return e == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
}

int map_host(int gpu, size_t bytes, void** host, void** device) {
    int can_map = 0;
    cudaError_t e = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, gpu);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -ENOTSUP;
    }
    if (!can_map)
        return -ENOTSUP;

    e = cudaHostAlloc(host, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return e == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
    }
    e = cudaHostGetDevicePointer(device, *host, 0);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFreeHost(*host);
        return -ENOTSUP;
    }
    return 0;
}

int release_host(void* host) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -EIO;
    }
    e = cudaFreeHost(host);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -EIO;
    }
    return 0;
}
} // namespace

#include "../ram/ram_store.inc"

} // namespace mflashkv::cuda
