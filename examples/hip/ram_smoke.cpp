#include "mflashkv/hip_ram.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mflashkv::hip;

namespace {
void check(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

void check(int status, const char* operation) {
    if (status)
        throw std::runtime_error(std::string(operation) + ": " + std::strerror(-status));
}

struct Resources {
    RamStore* store = nullptr;
    hipStream_t stream = nullptr;
    uint64_t* ids = nullptr;
    uint32_t* pages = nullptr;

    ~Resources() {
        if (stream)
            (void)hipStreamSynchronize(stream);
        if (pages)
            (void)hipFree(pages);
        if (ids)
            (void)hipFree(ids);
        if (stream)
            (void)hipStreamDestroy(stream);
        if (store)
            (void)destroy_ram_store(&store);
    }
};

void verify(int gpu, uint32_t count) {
    Resources r;
    const size_t bytes = size_t(count) * kRamBlockBytes;
    const size_t id_bytes = count * sizeof(uint64_t);
    check(hipSetDevice(gpu), "select GPU");
    check(create_ram_store(gpu, bytes, &r.store), "map System RAM");
    std::vector<uint64_t> ids(count);
    check(ram_alloc_blocks(r.store, count, ids.data()), "reserve blocks");
    uint64_t extra = 0;
    if (ram_store_capacity_bytes(r.store) != bytes || ram_store_capacity_blocks(r.store) != count ||
        ram_store_free_blocks(r.store) != 0 || ram_alloc_blocks(r.store, 1, &extra) != -ENOSPC)
        throw std::runtime_error("unexpected pool capacity");

    check(hipStreamCreateWithFlags(&r.stream, hipStreamNonBlocking), "create stream");
    check(hipMalloc(reinterpret_cast<void**>(&r.ids), id_bytes), "allocate IDs");
    check(hipMalloc(reinterpret_cast<void**>(&r.pages), bytes), "allocate GPU pages");
    check(hipMemcpy(r.ids, ids.data(), id_bytes, hipMemcpyHostToDevice), "upload IDs");
    std::vector<uint32_t> words(bytes / sizeof(uint32_t));
    auto read = [&] {
        check(hipMemsetAsync(r.pages, 0xff, bytes, r.stream), "clear GPU pages");
        check(ram_read_blocks(r.store, r.ids, r.pages, count, r.stream), "read blocks");
        check(hipStreamSynchronize(r.stream), "finish read");
        check(hipMemcpy(words.data(), r.pages, bytes, hipMemcpyDeviceToHost), "download pages");
    };
    read();
    if (std::any_of(words.begin(), words.end(), [](uint32_t word) { return word != 0; }))
        throw std::runtime_error("new store contains nonzero data");

    // Change the ID order between write and read to detect a kernel that ignores IDs.
    for (size_t i = 0; i < words.size(); ++i)
        words[i] = static_cast<uint32_t>(i) ^ 0xa5a55a5aU;
    check(hipMemcpy(r.pages, words.data(), bytes, hipMemcpyHostToDevice), "upload pattern");
    check(ram_write_blocks(r.store, r.ids, r.pages, count, r.stream), "write blocks");
    check(hipStreamSynchronize(r.stream), "finish write");
    std::reverse(ids.begin(), ids.end());
    check(hipMemcpy(r.ids, ids.data(), id_bytes, hipMemcpyHostToDevice), "reverse IDs");
    read();
    constexpr size_t stride = kRamBlockBytes / sizeof(uint32_t);
    for (size_t i = 0; i < words.size(); ++i) {
        const size_t source = (count - 1 - i / stride) * stride + i % stride;
        if (words[i] != (static_cast<uint32_t>(source) ^ 0xa5a55a5aU))
            throw std::runtime_error("readback mismatch at word " + std::to_string(i));
    }

    const uint64_t duplicate[] = {ids.front(), ids.front()};
    if (ram_free_blocks(r.store, 2, duplicate) != -EINVAL || ram_store_free_blocks(r.store) != 0)
        throw std::runtime_error("duplicate release changed the pool");
    for (uint32_t i = 0; i < count; i += 256)
        check(ram_free_blocks(r.store, std::min(256U, count - i), ids.data() + i), "free blocks");
    if (ram_store_free_blocks(r.store) != count)
        throw std::runtime_error("leaked blocks");
    check(destroy_ram_store(&r.store), "release System RAM");
}

bool parse(const char* arg, int& value) {
    const char* end = arg + std::strlen(arg);
    const auto result = std::from_chars(arg, end, value);
    return result.ec == std::errc{} && result.ptr == end && value >= 0;
}
} // namespace

int main(int argc, char** argv) {
    int gpu = 0, count = 1024;
    if (argc > 3 || (argc > 1 && !parse(argv[1], gpu)) || (argc > 2 && !parse(argv[2], count)) ||
        count < 1 || count > 65536) {
        std::fprintf(stderr, "Usage: ram_smoke [GPU=0] [BLOCKS=1024, range 1..65536]\n");
        return 2;
    }
    try {
        verify(gpu, count);
        std::printf("PASS: HIP GPU %d, %d blocks, %.2f MiB mapped System RAM\n", gpu, count,
                    double(count) * kRamBlockBytes / (1024 * 1024));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: HIP GPU %d: %s\n", gpu, error.what());
        return 1;
    }
}
