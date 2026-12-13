# llama.cpp on A30

The standalone program saves and restores a single sequence through the
MFlashKV CUDA RAM backend. The optional server patch moves **saved prompt
snapshots** to mapped host RAM. Active attention still uses llama.cpp's own
KV cache. A larger store does not change the model context window or fit
more model weights on a GPU.

## Build from the MFlashKV repository root

Use Linux, CUDA, CMake, Git and a compatible C++17 compiler. This example is
pinned to the tested llama.cpp API. Use a clean checkout. The patch and
the llama.cpp example code are covered by [the upstream license](LICENSE.llama.cpp).

```sh
make -j4 cuda-ram ARCH=sm_80
root="$PWD"
llama="$(dirname "$root")/llama-a30"
git init "$llama"
git -C "$llama" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git e68935ee8bf472222daf5508688dc2f6d059138f
git -C "$llama" checkout --detach FETCH_HEAD

# Optional. Omit these two lines to build an unmodified llama.cpp.
git -C "$llama" apply --check "$root/integrations/llama.cpp/prompt-cache.patch"
git -C "$llama" apply "$root/integrations/llama.cpp/prompt-cache.patch"

cmake -S "$llama" -B "$llama/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DMFLASHKV_ROOT="$root"
cmake --build "$llama/build" --target llama-server -j8
make -f examples/cuda/ram-tools.mk llama LLAMA_SRC="$llama" ARCH=sm_80
```

If the toolkit is outside the compiler search path, set CUDA and add its
bin directory to PATH. For a nondefault RAM library path, set
`-DMFLASHKV_LIBRARY=/absolute/path/to/libmflashkv_ram.a` in CMake.

## Standalone check

Set MODEL to a compatible local GGUF path, using the first shard of a split model.
The arguments are MODEL, GPU layer count, optional CPU threads (default 32)
and an optional `--cpu-moe` to keep matching expert tensors on the CPU.
Choose offload settings that leave room for computation and staging.
Both modes require CUDA device 0 for the RAM transfers.

```sh
bin=build/cuda-ram/sm_80/d2048
"$bin/ram_llama" "$MODEL" 0 16
# For a mixture-of-experts model such as DeepSeek V4, after sizing host RAM
# and GPU offload, use this form. GPU_LAYERS is a count you choose.
"$bin/ram_llama" "$MODEL" "$GPU_LAYERS" 16 --cpu-moe
```

The test uses a 512-token context. It verifies serialized bytes, clears and
restores the sequence, checks the first continuation against greedy decoding
without a restore, and releases the pool. It rejects states of 1 GiB or more.
It needs GPU staging space for the padded state and two host-side copies.

## Optional server cache

```sh
"$llama/build/bin/llama-server" -m "$MODEL" --host 127.0.0.1 --port 8080 \
  -ngl 0 -c 4096 -np 1 --cache-ram 512
```

The patch uses CUDA device 0, 4 MiB transfer batches and a separate store
for each eligible target snapshot up to 1 GiB. The server cache budget
still applies. Draft state remains in ordinary memory. Failed writes keep
the ordinary RAM copy. A failed read discards that cached entry.
Check stderr for `MFlashKV write` and `MFlashKV read` when switching and
reusing prompts. Cache reuse depends on the scheduler and matching prefixes.
Do not expect this staging path to improve throughput on every workload.
