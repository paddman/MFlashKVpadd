#pragma once

// Host operations used for staging serialized llama.cpp sequences.
#ifdef MFLASHKV_USE_HIP
#include "mflashkv/hip_ram.hpp"
#else
#include "mflashkv/ram.hpp"
#include <cuda_runtime.h>
#endif

namespace mf_gpu {
#ifdef MFLASHKV_USE_HIP
namespace ram = mflashkv::hip;
inline constexpr auto get_device = hipGetDevice;
inline constexpr auto set_device = hipSetDevice;
inline constexpr auto release = hipFree;
inline constexpr auto copy = hipMemcpy;
inline constexpr auto to_device = hipMemcpyHostToDevice;
inline constexpr auto to_host = hipMemcpyDeviceToHost;
inline constexpr auto fill = hipMemset;
inline constexpr auto sync_device = hipDeviceSynchronize;
inline constexpr auto sync_stream = hipStreamSynchronize;
#else
namespace ram = mflashkv::cuda;
inline constexpr auto get_device = cudaGetDevice;
inline constexpr auto set_device = cudaSetDevice;
inline constexpr auto release = cudaFree;
inline constexpr auto copy = cudaMemcpy;
inline constexpr auto to_device = cudaMemcpyHostToDevice;
inline constexpr auto to_host = cudaMemcpyDeviceToHost;
inline constexpr auto fill = cudaMemset;
inline constexpr auto sync_device = cudaDeviceSynchronize;
inline constexpr auto sync_stream = cudaStreamSynchronize;
#endif

template <typename T>
int allocate(T** ptr, size_t bytes) {
#ifdef MFLASHKV_USE_HIP
    return hipMalloc(reinterpret_cast<void**>(ptr), bytes);
#else
    return cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
#endif
}
} // namespace mf_gpu
