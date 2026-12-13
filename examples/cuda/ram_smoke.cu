#include "mflashkv/ram.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } \
} while (0)
#define API_CHECK(call) do { \
    int e = (call); \
    if (e) { std::fprintf(stderr, "%s:%d: MFlashKV error %d\n", __FILE__, __LINE__, e); return 1; } \
} while (0)

int main(int argc, char** argv) {
    const int gpu = argc > 1 ? std::atoi(argv[1]) : 0;
    const uint32_t count = argc > 2 ? static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 1024;
    if (!count || count > 1'000'000) {
        std::fprintf(stderr, "Usage: ram_smoke [GPU=0] [BLOCKS=1024]\n");
        return 2;
    }

    mflashkv::cuda::RamStore* store = nullptr;
    API_CHECK(mflashkv::cuda::create_ram_store(gpu,
        uint64_t(count) * mflashkv::cuda::kRamBlockBytes, &store));

    std::vector<uint64_t> ids(count);
    API_CHECK(mflashkv::cuda::ram_alloc_blocks(store, count, ids.data()));

    uint64_t* device_ids = nullptr;
    uint8_t *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaSetDevice(gpu));
    CUDA_CHECK(cudaMalloc(&device_ids, sizeof(uint64_t) * count));
    CUDA_CHECK(cudaMalloc(&input, uint64_t(count) * mflashkv::cuda::kRamBlockBytes));
    CUDA_CHECK(cudaMalloc(&output, uint64_t(count) * mflashkv::cuda::kRamBlockBytes));
    CUDA_CHECK(cudaMemcpy(device_ids, ids.data(), sizeof(uint64_t) * count, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(input, 0x5a, uint64_t(count) * mflashkv::cuda::kRamBlockBytes));
    CUDA_CHECK(cudaMemset(output, 0, uint64_t(count) * mflashkv::cuda::kRamBlockBytes));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    API_CHECK(mflashkv::cuda::ram_write_blocks(store, device_ids, input, count, stream));
    API_CHECK(mflashkv::cuda::ram_read_blocks(store, device_ids, output, count, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> result(mflashkv::cuda::kRamBlockBytes);
    CUDA_CHECK(cudaMemcpy(result.data(), output, result.size(), cudaMemcpyDeviceToHost));
    for (uint8_t byte : result) {
        if (byte != 0x5a) {
            std::fprintf(stderr, "RAM readback mismatch\n");
            return 1;
        }
    }

    std::printf("PASS: GPU %d, %u blocks, %.2f MiB System RAM, free blocks before release=%llu\n",
        gpu, count, double(uint64_t(count) * mflashkv::cuda::kRamBlockBytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(mflashkv::cuda::ram_store_free_blocks(store)));

    API_CHECK(mflashkv::cuda::ram_free_blocks(store, count, ids.data()));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(device_ids));
    API_CHECK(mflashkv::cuda::destroy_ram_store(&store));
    return 0;
}
