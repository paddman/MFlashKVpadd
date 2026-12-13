#include "mflashkv/ram.hpp"

#include <cuda_runtime.h>
#include <cerrno>
#include <cstring>
#include <limits>
#include <new>

namespace mflashkv::cuda {

struct RamStore {
    int gpu = -1;
    uint64_t bytes = 0;
    void* host = nullptr;
    void* device = nullptr;
};

namespace {
__global__ void copy_blocks(uint8_t* ram, uint64_t capacity_blocks, const uint64_t* ids,
                            uint8_t* pages, uint32_t count, bool to_ram) {
    const uint32_t block = blockIdx.x;
    if (block >= count)
        return;
    const uint64_t id = ids[block];
    if (id >= capacity_blocks)
        return;

    uint8_t* ram_page = ram + id * kRamBlockBytes;
    uint8_t* gpu_page = pages + uint64_t(block) * kRamBlockBytes;
    for (uint32_t byte = threadIdx.x; byte < kRamBlockBytes; byte += blockDim.x) {
        if (to_ram)
            ram_page[byte] = gpu_page[byte];
        else
            gpu_page[byte] = ram_page[byte];
    }
}

int select_gpu(int gpu) {
    if (gpu < 0)
        return -EINVAL;
    const cudaError_t e = cudaSetDevice(gpu);
    if (e == cudaSuccess)
        return 0;
    (void)cudaGetLastError();
    return e == cudaErrorInvalidDevice ? -ENODEV : -EIO;
}

int launch_copy(RamStore* store, const uint64_t* ids, void* pages,
                uint32_t count, cudaStream_t stream, bool to_ram) {
    if (!store || !ids || !pages)
        return -EINVAL;
    if (!count)
        return 0;
    // CUDA grid.x is signed 31-bit on supported devices.
    if (count > 0x7fffffffU)
        return -E2BIG;
    if (int rc = select_gpu(store->gpu))
        return rc;

    copy_blocks<<<count, 256, 0, stream>>>(
        static_cast<uint8_t*>(store->device), store->bytes / kRamBlockBytes,
        ids, static_cast<uint8_t*>(pages), count, to_ram);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess)
        return 0;
    (void)cudaGetLastError();
    return e == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
}
} // namespace

int create_ram_store(int gpu, uint64_t bytes, RamStore** out) {
    if (!out || *out || !bytes || (bytes % kRamBlockBytes) ||
        bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        return -EINVAL;
    if (int rc = select_gpu(gpu))
        return rc;

    int can_map = 0;
    cudaError_t e = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, gpu);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -ENOTSUP;
    }
    if (!can_map)
        return -ENOTSUP;

    RamStore* store = new (std::nothrow) RamStore;
    if (!store)
        return -ENOMEM;
    store->gpu = gpu;
    store->bytes = bytes;

    e = cudaHostAlloc(&store->host, static_cast<size_t>(bytes),
                      cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        delete store;
        return e == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
    }
    e = cudaHostGetDevicePointer(&store->device, store->host, 0);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFreeHost(store->host);
        delete store;
        return -ENOTSUP;
    }

    // Fresh KV pages start deterministically zeroed.
    std::memset(store->host, 0, static_cast<size_t>(bytes));
    *out = store;
    return 0;
}

int destroy_ram_store(RamStore** holder) {
    if (!holder)
        return -EINVAL;
    RamStore* store = *holder;
    if (!store)
        return 0;
    if (int rc = select_gpu(store->gpu))
        return rc;
    // Synchronize before releasing pinned pages that may still be referenced by kernels.
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -EIO;
    }
    e = cudaFreeHost(store->host);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -EIO;
    }
    delete store;
    *holder = nullptr;
    return 0;
}

uint64_t ram_store_capacity_bytes(const RamStore* store) {
    return store ? store->bytes : 0;
}

uint64_t ram_store_capacity_blocks(const RamStore* store) {
    return store ? store->bytes / kRamBlockBytes : 0;
}

int ram_write_blocks(RamStore* store, const uint64_t* ids, const void* pages,
                     uint32_t count, cudaStream_t stream) {
    return launch_copy(store, ids, const_cast<void*>(pages), count, stream, true);
}

int ram_read_blocks(RamStore* store, const uint64_t* ids, void* pages,
                    uint32_t count, cudaStream_t stream) {
    return launch_copy(store, ids, pages, count, stream, false);
}

} // namespace mflashkv::cuda
