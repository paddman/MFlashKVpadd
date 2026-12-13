#include <algorithm>
#include "ggml-cpu.h"
#include "llama.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// fill the batch with tokens at consecutive positions starting from pos_0, output logits only for the
// last one
static void batch_set_tokens(llama_batch_ext* batch, const llama_token* tokens, int32_t n_tokens,
                             llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}
#include "mflashkv/ram.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>
using namespace mflashkv::cuda;
using namespace std;
#define TEST(c)                                                                                         \
    do {                                                                                                \
        if (!(c)) {                                                                                     \
            fprintf(stderr, "FAIL %d %s\n", __LINE__, #c);                                              \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)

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
void exchange(llama_context* ctx) {
    size_t bytes = llama_state_seq_get_size(ctx, 0);
    printf("seq bytes=%zu\n", bytes);
    TEST(bytes > 0 && bytes < (1ULL << 30));
    unsigned count = (bytes + 4095) / 4096;
    size_t len = count * 4096ULL;
    vector<uint8_t> in(len), out(len, 0xff);
    TEST(llama_state_seq_get_data(ctx, in.data(), bytes, 0) == bytes);
    RamStore* s = nullptr;
    TEST(!create_ram_store(0, len, &s));
    vector<uint64_t> ids(count);
    TEST(!ram_alloc_blocks(s, count, ids.data()));
    uint64_t* d;
    uint8_t* x;
    TEST(!cudaSetDevice(0));
    TEST(!cudaMalloc(&d, count * 8));
    TEST(!cudaMalloc(&x, len));
    TEST(!cudaMemcpy(d, ids.data(), count * 8, cudaMemcpyHostToDevice));
    TEST(!cudaMemcpy(x, in.data(), len, cudaMemcpyHostToDevice));
    TEST(!ram_write_blocks(s, d, x, count, 0));
    TEST(!cudaDeviceSynchronize());
    llama_memory_clear(llama_get_memory(ctx), true);
    TEST(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) < 0);
    TEST(!cudaSetDevice(0));
    TEST(!cudaMemset(x, 0, len));
    TEST(!ram_read_blocks(s, d, x, count, 0));
    TEST(!cudaDeviceSynchronize());
    TEST(!cudaMemcpy(out.data(), x, len, cudaMemcpyDeviceToHost));
    TEST(in == out);
    TEST(!cudaFree(x));
    TEST(!cudaFree(d));
    for (unsigned i = 0; i < count; i += 256)
        TEST(!ram_free_blocks(s, min(256U, count - i), ids.data() + i));
    TEST(ram_store_free_blocks(s) == count);
    TEST(!destroy_ram_store(&s));
    TEST(llama_state_seq_set_data(ctx, out.data(), bytes, 0) == bytes);
    printf("MFlashKV roundtrip OK %u blocks\n", count);
}
int main(int argc, char** argv) {
    if (argc < 3 || argc > 5 || (argc == 5 && std::strcmp(argv[4], "--cpu-moe") != 0)) {
        fprintf(stderr, "Usage: ram_llama MODEL.gguf GPU_LAYERS [THREADS [--cpu-moe]]\n");
        return 2;
    }
    int layers = number(argv[2], 0, 10000);
    int threads = argc > 3 ? number(argv[3], 1, 4096) : 32;
    setbuf(stdout, nullptr);
    llama_backend_init();
    auto m = llama_model_default_params();
    m.n_gpu_layers = layers;
    m.split_mode = LLAMA_SPLIT_MODE_LAYER;
    llama_model_tensor_buft_override overrides[] = {
        {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}};
    if (argc == 5)
        m.tensor_buft_overrides = overrides;
    auto model = llama_model_load_from_file(argv[1], m);
    TEST(model);
    printf("model params=%llu\n", (unsigned long long)llama_model_n_params(model));
    auto v = llama_model_get_vocab(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_threads = threads;
    cp.n_threads_batch = cp.n_threads;
    auto ctx = llama_init_from_model(model, cp);
    TEST(ctx);
    string p = "Question: What is the capital city of France? Answer: The capital city of France is";

    vector<llama_token> t(128);
    int n = llama_tokenize(v, p.data(), p.size(), t.data(), 128, true, true);
    TEST(n > 0);
    auto batch = llama_batch_ext_init(ctx);
    auto sm = llama_sampler_init_greedy();
    TEST(batch && sm);
    auto run = [&](llama_token* data, int len, int pos) {
        batch_set_tokens(batch, data, len, pos);
        TEST(!llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch));
        return llama_sampler_sample(sm, ctx, -1);
    };
    llama_token first = run(t.data(), n, 0);
    auto baseline = run(&first, 1, n);
    auto piece = [&](llama_token tok) {
        char buf[512];
        int size = llama_token_to_piece(v, tok, buf, sizeof(buf), 0, true);
        TEST(size >= 0);
        fwrite(buf, 1, size, stdout);
    };
    printf("baseline: ");
    piece(first);
    piece(baseline);
    puts("");
    llama_memory_clear(llama_get_memory(ctx), true);
    TEST(first == run(t.data(), n, 0));
    exchange(ctx);
    auto next = run(&first, 1, n);
    TEST(next == baseline);
    printf("matched continuation tokens %d %d\n", first, next);
    auto start = chrono::steady_clock::now();
    int steps = 0;
    constexpr int limit = 16;
    TEST(limit >= 3 && limit + n < 512);
    for (int i = 0; i < limit; i++) {
        auto cur = i ? next : first;
        if (llama_vocab_is_eog(v, cur))
            break;
        char a[512];
        int l = llama_token_to_piece(v, cur, a, 512, 0, true);
        TEST(l >= 0);
        fwrite(a, 1, l, stdout);
        if (i > 0 && i < limit - 1) {
            next = run(&cur, 1, n + i);
            steps++;
        }
    }
    double dt = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    printf("\nPASS %d decode steps %.3f s %.2f t/s\n", steps, dt, dt > 0 ? steps / dt : 0);
    llama_sampler_free(sm);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
