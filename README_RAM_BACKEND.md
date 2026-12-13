
## CUDA System RAM KV backend (A30 / SM80+)

The RAM backend stores 4 KiB KV blocks in page-locked, CUDA-mapped **System RAM**.
It does not require an NVMe controller, target kernel module, DOCA or RDMA. The
GPU accesses the mapped host allocation over PCIe. This is a capacity-oriented
backend: mapped host RAM has substantially higher latency and lower bandwidth
than A30 HBM, so it is not a replacement for the GPU's local HBM.

Build the standalone RAM library:

```sh
make -j cuda-ram ARCH=sm_80
```

The result is `build/cuda-ram/sm_80/d2048/libmflashkv_ram.a`. Include
`mflashkv/ram.hpp` and link the library with CUDA Runtime. Create a store with
a byte capacity divisible by 4096, then reserve IDs with `ram_alloc_blocks`, and use `ram_write_blocks` and
`ram_read_blocks` with device-resident block-ID and page arrays on a CUDA
stream. Release IDs with `ram_free_blocks` only after all GPU work using those
IDs has completed. Block IDs outside the store capacity are ignored by the kernel.
Destroying the store synchronizes the selected GPU before unpinning RAM.

Example capacity: `512ULL * 1024 * 1024 * 1024` requests 512 GiB of pinned
host memory. The allocation can fail if the OS cannot pin that much RAM or
the process is limited by `RLIMIT_MEMLOCK` / container memlock settings.
Do not allocate all installed RAM: leave headroom for Linux, model weights,
runtime allocations and other services.

On Linux, verify the GPU can map host memory and that the process has sufficient
locked-memory allowance before requesting a large pool. This first backend is
single-GPU-per-store; create a separate store per GPU if independent pools are
needed. It does not yet provide a multi-GPU shared allocator, eviction policy,
persistent KV index, or automatic NUMA placement.
