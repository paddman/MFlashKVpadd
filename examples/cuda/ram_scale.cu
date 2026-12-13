#include "mflashkv/ram.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <cstdlib>
using namespace mflashkv::cuda;
using namespace std;
#define OK(x)                                                                                           \
    do {                                                                                                \
        int e = (x);                                                                                    \
        if (e) {                                                                                        \
            fprintf(stderr, "fail %s rc=%d\n", #x, e);                                                  \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)
using U = unsigned;
__global__ void fill(uint64_t* d, U* x, U seed) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 16384)
        d[i] = i + uint64_t(seed % 128) * 16384;
    x[i] = i ^ (seed * 2654435761u);
}
__global__ void check(U* x, U seed, U* bad) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (x[i] != (i ^ (seed * 2654435761u)))
        atomicAdd(bad, 1u);
}
#include <sys/resource.h>
#include <algorithm>
#include <cstring>

constexpr uint64_t MiB = 1ULL << 20, GiB = 1024 * MiB;
constexpr U chunk = 64 * MiB, blocks = chunk / kRamBlockBytes, chunksPerStore = 128;

// Recheck while growing the pool. This is a host-level check, not a cgroup budget.
static void guard(uint64_t remaining, uint64_t reserve, bool require_idle_swap) {
    ifstream f("/proc/meminfo");
    string key, rest;
    uint64_t avail = 0, total = 0, freeSwap = 0, value;
    while (f >> key >> value) {
        if (key == "MemAvailable:")
            avail = value * 1024;
        if (key == "SwapFree:")
            freeSwap = value;
        if (key == "SwapTotal:")
            total = value;
        getline(f, rest);
    }
    if (avail < remaining + reserve || (require_idle_swap && freeSwap != total)) {
        fprintf(stderr,
                "Refusing allocation: available=%llu MiB, remaining=%llu MiB, reserve=%llu MiB, swap "
                "used=%llu KiB\n",
                (unsigned long long)(avail / MiB), (unsigned long long)(remaining / MiB),
                (unsigned long long)(reserve / MiB), (unsigned long long)(total - freeSwap));
        exit(2);
    }
}
int main(int argc, char** argv) {
    char* end = nullptr;
    long size = argc > 1 ? strtol(argv[1], &end, 10) : 64;
    bool large = argc >= 3 && strcmp(argv[2], "--large") == 0;
    bool overrideLimit = argc == 4 && strcmp(argv[3], "--verified-memlock") == 0;
    if (argc > 4 || (argc >= 3 && !large) || (argc == 4 && !overrideLimit) || (end && *end) ||
        size < 64 || size > 524288 || size % 64 || (size > 1024 && !large)) {
        fprintf(stderr, "Usage: ram_scale [MiB [--large [--verified-memlock]]], multiple of 64, max "
                        "524288, --large required above 1024 MiB\n");
        return 2;
    }
    const uint64_t bytes = size * MiB;
    const uint64_t reserve = max<uint64_t>(2 * GiB, bytes / 4);
    struct rlimit limit{};
    OK(getrlimit(RLIMIT_MEMLOCK, &limit));
    printf("request=%ld MiB, soft memlock=%llu bytes, reserve=%llu MiB\n", size,
           (unsigned long long)limit.rlim_cur, (unsigned long long)(reserve / MiB));
    if (limit.rlim_cur < bytes && !overrideLimit) {
        fprintf(
            stderr,
            "Request exceeds RLIMIT_MEMLOCK. Check CUDA mapping behavior and system limits first.\n");
        return 2;
    }
    guard(bytes, reserve, bytes > GiB);
    uint64_t* d = nullptr;
    U *x = nullptr, *bad = nullptr, err = 0;
    OK(cudaSetDevice(0));
    OK(cudaMalloc(&d, blocks * sizeof(*d)));
    OK(cudaMalloc(&x, chunk));
    OK(cudaMalloc(&bad, sizeof(U)));
    OK(cudaMemset(bad, 0, sizeof(U)));
    const U chunks = bytes / chunk;
    vector<RamStore*> stores((chunks + chunksPerStore - 1) / chunksPerStore, nullptr);
    // Write all stores before reading any of them. Each word depends on its global chunk index.
    for (int pass = 0; pass < 2; pass++) {
        for (U i = 0; i < chunks; i++) {
            auto& s = stores[i / chunksPerStore];
            if (i % chunksPerStore == 0) {
                guard(pass ? 0 : bytes - uint64_t(i) * chunk, reserve, bytes > GiB);
                if (!pass)
                    OK(create_ram_store(0, uint64_t(min(chunksPerStore, chunks - i)) * chunk, &s));
            }
            fill<<<chunk / 1024, 256>>>(d, x, i);
            OK(cudaGetLastError());
            if (!pass) {
                OK(ram_write_blocks(s, d, x, blocks, 0));
            } else {
                OK(cudaMemset(x, 0, chunk));
                OK(ram_read_blocks(s, d, x, blocks, 0));
                check<<<chunk / 1024, 256>>>(x, i, bad);
                OK(cudaGetLastError());
            }
            OK(cudaDeviceSynchronize());
            if (pass) {
                OK(cudaMemcpy(&err, bad, sizeof(U), cudaMemcpyDeviceToHost));
                OK(err);
            }
            if (i % chunksPerStore == chunksPerStore - 1 || i + 1 == chunks) {
                printf("%s %u MiB\n", pass ? "verified" : "wrote", (i + 1) * 64);
                fflush(stdout);
                guard(0, reserve, bytes > GiB);
            }
        }
    }
    for (auto& s : stores)
        OK(destroy_ram_store(&s));
    OK(cudaFree(bad));
    OK(cudaFree(x));
    OK(cudaFree(d));
    puts("PASS all words checked, pools released");
}
