#include "mflashkv/hip_ram.hpp"

#include <hip/hip_runtime.h>
#include <cerrno>
#include <cstring>
#include <limits>
#include <new>
#include <mutex>
#include <vector>

namespace mflashkv::hip {

namespace {
using RamStream = hipStream_t;
// The number of work items in the X dimension must fit in a uint32_t.
constexpr uint32_t kMaxLaunchBlocks = UINT32_MAX / 256;

int select_gpu(int gpu) {
    if (gpu < 0)
        return -EINVAL;
    const hipError_t status = hipSetDevice(gpu);
    if (status == hipSuccess)
        return 0;
    return status == hipErrorNoDevice || status == hipErrorInvalidDevice ? -ENODEV : -EIO;
}

int launch_status() {
    const hipError_t status = hipGetLastError();
    if (status == hipSuccess)
        return 0;
    return status == hipErrorOutOfMemory ? -ENOMEM : -EIO;
}

int map_host(int gpu, size_t bytes, void** host, void** device) {
    int can_map = 0;
    if (hipDeviceGetAttribute(&can_map, hipDeviceAttributeCanMapHostMemory, gpu) != hipSuccess ||
        !can_map)
        return -ENOTSUP;

    const hipError_t status = hipHostMalloc(host, bytes, hipHostMallocMapped | hipHostMallocPortable);
    if (status != hipSuccess)
        return status == hipErrorOutOfMemory ? -ENOMEM : -EIO;
    if (hipHostGetDevicePointer(device, *host, 0) != hipSuccess) {
        (void)hipHostFree(*host);
        return -ENOTSUP;
    }
    return 0;
}

int release_host(void* host) {
    if (hipDeviceSynchronize() != hipSuccess)
        return -EIO;
    return hipHostFree(host) == hipSuccess ? 0 : -EIO;
}
} // namespace

#include "../ram/ram_store.inc"

} // namespace mflashkv::hip
