#pragma once

#include <hip/hip_runtime_api.h>
#include <cstdint>

namespace mflashkv::hip {

inline constexpr uint32_t kRamBlockBytes = 4096;

struct RamStore;

// Allocate page-locked, HIP-mapped System RAM. The allocation is owned by the
// store and remains pinned until destroy_ram_store succeeds. One store belongs
// to the HIP device selected at creation.
[[nodiscard]] int create_ram_store(int gpu, uint64_t bytes, RamStore** out);
[[nodiscard]] int destroy_ram_store(RamStore** store);
[[nodiscard]] uint64_t ram_store_capacity_bytes(const RamStore* store);
[[nodiscard]] uint64_t ram_store_capacity_blocks(const RamStore* store);
[[nodiscard]] uint64_t ram_store_free_blocks(const RamStore* store);

// Host-side thread-safe block allocator. Allocation is all-or-nothing.
[[nodiscard]] int ram_alloc_blocks(RamStore* store, uint32_t count, uint64_t* host_block_ids);
[[nodiscard]] int ram_free_blocks(RamStore* store, uint32_t count, const uint64_t* host_block_ids);

// Device-side block_ids contains count uint64_t block indices. Device-side
// pages contains count contiguous 4 KiB pages. Invalid block indices are
// ignored; all valid transfers are ordered on the supplied HIP stream.
// Keep both device buffers alive until stream completion. A single submission
// accepts up to UINT32_MAX / 256 blocks. Split larger batches across launches.
[[nodiscard]] int ram_write_blocks(RamStore* store, const uint64_t* device_block_ids,
                                   const void* device_pages, uint32_t count, hipStream_t stream);
[[nodiscard]] int ram_read_blocks(RamStore* store, const uint64_t* device_block_ids,
                                  void* device_pages, uint32_t count, hipStream_t stream);

} // namespace mflashkv::hip
