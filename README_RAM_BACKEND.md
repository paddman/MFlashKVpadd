# System RAM KV backend

## AMD Instinct MI210 on Linux

The experimental HIP backend uses mapped, page-locked System RAM for 4 KiB
blocks. Install a ROCm development toolkit with `hipcc` and a driver that
exposes the GPU to this process. From the repository root run

```sh
rocminfo | grep -E 'Name:.*gfx'
make -j4 hip-ram ARCH=gfx90a
make hip-ram-test GPU=0
# With a second visible MI210, verify it independently.
make hip-ram-test GPU=1
```

Each test creates a fresh 4 MiB store, verifies zeroed pages, writes a distinct
pattern, reads all pages in reverse ID order on a nonblocking stream and checks
allocator accounting. Set `BLOCKS=16384` to test 64 MiB. The smoke test accepts
1 through 65,536 blocks. It needs one equally sized GPU buffer and a host copy.
It fails when the device, mapping or data verification fails.

Include [mflashkv/hip_ram.hpp](include/mflashkv/hip_ram.hpp), link
`build/hip-ram/gfx90a/libmflashkv_hip_ram.a` using `hipcc`, and use
`mflashkv::hip` with a `hipStream_t` from the selected GPU. See
[ram_smoke.cpp](examples/hip/ram_smoke.cpp) for the complete call sequence.
Override `HIPCC` for a custom compiler path. For another supported GPU,
pass its `ARCH=gfx...` to both build and test. Hardware validation is pending.

Each store belongs to one GPU. Use separate stores on a two-card host.
The allocator returns IDs in host memory. Copy the IDs to the GPU before
submitting transfers. Synchronize the stream before freeing IDs or buffers.
The HIP API selects the store's device on the calling thread. Destroying
the store synchronizes that device before releasing the mapping.
Check `free -h`, `ulimit -l` and container limits before scaling the pool.
PCIe bandwidth and latency limit throughput relative to local GPU memory.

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

## Optional A30 validation

Run the commands from the repository root. Use a Linux host with CUDA, its
development headers, a compatible C++17 compiler and a working NVIDIA driver.
Set `CUDA` to the toolkit root if it differs from `/usr/local/cuda`.
The default `cuda-ram` target stays independent of NVML and llama.cpp.

```sh
make -j4 -f examples/cuda/ram-tools.mk tools ARCH=sm_80
bin=build/cuda-ram/sm_80/d2048
"$bin/ram_smoke" 0 1024
"$bin/ram_scale" 64
numactl --hardware
nvidia-smi topo -m
numactl --cpunodebind=0 --membind=0 "$bin/ram_validate" 0 0 > gpu0-node0.csv
```

### Benchmark

The `validate` target uses NVML and GNU ld's `--wrap=cudaHostAlloc` to
report the mapped pool's NUMA placement. Pass the CUDA device ordinal and a
NUMA node **label**. Apply the binding with numactl. Choose nodes from the
host topology and check stderr for the mapping, RSS and verification status.
Repeat per GPU and NUMA node. NVML device selection uses the CUDA PCI bus ID.

The benchmark checks all 16,384 pages in a 64 MiB pool with sequential and
shuffled IDs. CSV rows cover reads and writes of 4 KiB, 64 KiB and 1 MiB.
Random mode shuffles the requests, keeping each request contiguous.
One stream runs at queue depth one, with 100 warmups followed by at least
2,048 operations and 1.2 seconds per case. Latencies include synchronization.
GB/s uses decimal bytes. CPU utilization is process time relative to one
logical CPU. NVML GPU utilization is device-wide and sampled every 100 ms.
Other workloads affect these results.

### Capacity test

Build just `scale` to omit NVML. The default is 64 MiB on CUDA device 0.
Use multiples of 64 MiB up to 524288 MiB (512 GiB). Each mapped store holds
up to 8 GiB. The test fills all stores, checks every 32-bit word with a
chunk-specific pattern, then releases the stores. Its fixed block ranges
exercise raw transfers. Use the benchmark for allocator checks.

Start small. Before increasing capacity, check `free -h`, `ulimit -l`,
cgroup limits, guest and host memory, swap and competing workloads.
Requests above 1024 MiB require `--large` and zero swap usage. The tool
reserves at least 2 GiB or 25% of the requested size, whichever is larger.
These checks use host MemAvailable and cannot predict cgroup pressure.
A request above the soft memlock limit is refused unless the operator has
independently verified the mapping behavior and explicitly passes both
`--large` and `--verified-memlock`. Neither flag changes system limits.

For a GGUF state round trip and an optional llama-server prompt cache,
see [llama.cpp integration](integrations/llama.cpp/README.md).
