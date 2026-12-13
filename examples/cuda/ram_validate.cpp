#include "mflashkv/ram.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <thread>
#include <atomic>
#include <fstream>
#include <string>
#include <unistd.h>
using namespace mflashkv::cuda;
using namespace std;
using clk = chrono::steady_clock;
#define CHECK(x)                                                                                        \
    do {                                                                                                \
        int rc = (x);                                                                                   \
        if (rc) {                                                                                       \
            fprintf(stderr, "FAIL line %d %s code %d\n", __LINE__, #x, rc);                             \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)
#include <nvml.h>

#include <charconv>
#include <limits>
static int number(const char* arg, int min_value, int max_value) {
    int v = 0;
    const auto* end = arg + std::char_traits<char>::length(arg);
    const auto parsed = std::from_chars(arg, end, v);
    if (parsed.ec != std::errc{} || parsed.ptr != end || v < min_value || v > max_value) {
        fprintf(stderr, "Expected integer in [%d, %d]\n", min_value, max_value);
        exit(2);
    }
    return v;
}
void* pool;
extern "C" cudaError_t __real_cudaHostAlloc(void**, size_t, unsigned);
extern "C" cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned f) {
    auto e = __real_cudaHostAlloc(p, n, f);
    if (!e)
        pool = *p;
    return e;
}
void memory() {
    string l, last;
    ifstream a("/proc/self/numa_maps"), b("/proc/self/status");
    if (!pool) {
        fprintf(stderr, "Missing mapped allocation address\n");
        exit(1);
    }
    while (getline(a, l)) {
        if (strtoull(l.c_str(), nullptr, 16) > (uintptr_t)pool)
            break;
        last = l;
    }
    fprintf(stderr, "pool=%p maps=%s\n", pool, last.c_str());
    while (getline(b, l))
        if (!l.find("VmRSS") || !l.find("VmPin") || !l.find("VmLck"))
            fprintf(stderr, "%s\n", l.c_str());
}
int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: ram_validate CUDA_DEVICE NUMA_NODE_LABEL\n");
        return 2;
    }
    int gpu = number(argv[1], 0, 65535), node = number(argv[2], 0, 65535);
    CHECK(cudaSetDevice(gpu));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, gpu));
    fprintf(stderr, "gpu%d node%d %s sm%d%d mapped=%d\n", gpu, node, prop.name, prop.major, prop.minor,
            prop.canMapHostMemory);
    constexpr int N = 16384, B = 4096, S = N * B;
    RamStore* s = nullptr;
    CHECK(create_ram_store(gpu, S, &s));
    vector<uint64_t> ids(N);
    CHECK(ram_alloc_blocks(s, N, ids.data()));
    CHECK(ram_store_free_blocks(s) != 0);
    for (int i = 0; i < N; i++)
        CHECK(ids[i] != unsigned(i));
    uint64_t* d;
    unsigned *x, *y;
    CHECK(cudaMalloc(&d, N * 8));
    CHECK(cudaMalloc(&x, S));
    CHECK(cudaMalloc(&y, S));
    vector<unsigned> h(S / 4), z(S / 4);
    mt19937 rng(123);
    for (auto& v : h)
        v = rng();
    CHECK(cudaMemcpy(x, h.data(), S, cudaMemcpyHostToDevice));
    cudaStream_t st;
    CHECK(cudaStreamCreate(&st));
    auto verify = [&]() {
        CHECK(cudaMemcpy(d, ids.data(), N * 8, cudaMemcpyHostToDevice));
        CHECK(ram_write_blocks(s, d, x, N, st));
        CHECK(ram_read_blocks(s, d, y, N, st));
        CHECK(cudaStreamSynchronize(st));
        CHECK(cudaMemcpy(z.data(), y, S, cudaMemcpyDeviceToHost));
        CHECK(h != z);
    };
    verify();
    memory();
    puts("gpu,node,KiB,pattern,op,count,p50_us,p95_us,p99_us,GB_s,cpu_pct,gpu_pct,samples");
    CHECK(nvmlInit_v2());
    nvmlDevice_t dev;
    char bus[32];
    CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), gpu));
    CHECK(nvmlDeviceGetHandleByPciBusId_v2(bus, &dev));
    for (int n : {1, 16, 256})
        for (int random = 0; random <= 1; random++) {
            vector<int> order(N / n);
            iota(order.begin(), order.end(), 0);
            if (random)
                shuffle(order.begin(), order.end(), rng);
            int k = 0;
            for (int i : order)
                for (int j = 0; j < n; j++)
                    ids[k++] = i * n + j;
            CHECK(cudaMemcpy(d, ids.data(), N * 8, cudaMemcpyHostToDevice));
            for (int wr : {1, 0}) {
                int i = 0;
                auto op = [&]() {
                    if (wr) {
                        CHECK(ram_write_blocks(s, d + i, x + i * 1024, n, st));
                    } else {
                        CHECK(ram_read_blocks(s, d + i, y + i * 1024, n, st));
                    }
                    CHECK(cudaStreamSynchronize(st));
                    i = (i + n) % N;
                };
                for (int j = 0; j < 100; j++)
                    op();
                vector<double> t;
                t.reserve(500000);
                atomic<bool> stop(false);
                double util = 0;
                int samples = 0;
                thread monitor([&]() {
                    while (!stop) {
                        usleep(100000);
                        nvmlUtilization_t v{};
                        CHECK(nvmlDeviceGetUtilizationRates(dev, &v));
                        util += v.gpu;
                        samples++;
                    }
                });
                i = 0;
                auto start = clk::now();
                auto c = clock();
                double sec;
                do {
                    auto a = clk::now();
                    op();
                    auto b = clk::now();
                    t.push_back(chrono::duration<double, micro>(b - a).count());
                    sec = chrono::duration<double>(b - start).count();
                } while (sec < 1.2 || t.size() < 2048);
                double cpu = 100. * (clock() - c) / CLOCKS_PER_SEC / sec;
                stop = true;
                monitor.join();
                sort(t.begin(), t.end());
                printf("%d,%d,%d,%s,%s,%zu,%.3f,%.3f,%.3f,%.5f,%.2f,%.2f,%d\n", gpu, node, n * 4,
                       random ? "rand" : "seq", wr ? "write" : "read", t.size(), t[t.size() / 2],
                       t[t.size() * 95 / 100], t[t.size() * 99 / 100],
                       double(n) * B * t.size() / sec / 1e9, cpu, util / samples, samples);
                fflush(stdout);
            }
        }
    shuffle(ids.begin(), ids.end(), rng);
    CHECK(cudaMemset(y, 0, S));
    verify();
    CHECK(nvmlShutdown());
    for (int i = 0; i < N; i += 256)
        CHECK(ram_free_blocks(s, 256, ids.data() + i));
    CHECK(ram_store_free_blocks(s) != N);
    CHECK(cudaStreamDestroy(st));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    CHECK(cudaFree(d));
    CHECK(destroy_ram_store(&s));
    CHECK(s != nullptr);
    fprintf(stderr, "PASS 16384 blocks sequential + shuffled verified, released all and destroyed\n");
}
