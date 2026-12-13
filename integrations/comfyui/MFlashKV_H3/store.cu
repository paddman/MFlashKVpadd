// Build this translation unit against the pinned MFlashKV RAM backend.
// Host access is confined to the store owner. No new public backend ABI.
#include <algorithm>
#include "ram.cu"
using namespace mflashkv::cuda;

extern "C" int mf_open(int gpu, uint64_t bytes, RamStore** out, void** address) {
    int rc = create_ram_store(gpu, bytes, out);
    if (rc != 0) return rc;
    RamStore* store = *out;
    constexpr uint32_t batch = 4096;
    uint64_t ids[batch];
    for (uint64_t i = 0; i < ram_store_capacity_blocks(store); i += batch) {
        uint32_t count = std::min<uint64_t>(batch, ram_store_capacity_blocks(store) - i);
        rc = ram_alloc_blocks(store, count, ids);
        if (rc != 0) break;
        for (uint32_t j = 0; j < count; ++j) {
            if (ids[j] != i+j) { rc = -EIO; break; }
        }
        if (rc != 0) break;
    }
    if (rc != 0) {
        int cleanup = destroy_ram_store(out);
        return cleanup ? cleanup : rc;
    }
    *address = store->host;
    return 0;
}

extern "C" int mf_read(RamStore* store, const uint64_t* ids, void* out, uint32_t count, cudaStream_t stream) {
    return ram_read_blocks(store, ids, out, count, stream);
}

extern "C" int mf_close(RamStore* store) {
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) return -EIO;
    int rc = destroy_ram_store(&store);
    cudaSetDevice(prev);
    return rc;
}
