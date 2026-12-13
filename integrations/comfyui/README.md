# MiniMax H3 video on an A30 with limited free VRAM

This experimental ComfyUI V3 extension targets the dense MiniMax H3 FL2VA
INT8 model. It uses MFlashKV RAM stores for checkpoint bytes and the packed
query, key and value workspace. No changes to the core library ABI, ComfyUI
source, GPU drivers or other model servers are required.

## Build and install

Use Linux, an SM80 CUDA toolkit, a CUDA-enabled ComfyUI installation with
DynamicVRAM, and matching CUDA runtime libraries. The code relies on ComfyUI
internals at revision 4ff9e84. Check compatibility before upgrading ComfyUI.
Run the following from the MFlashKV repository root with COMFYUI pointing
to the target installation.

```sh
make -C integrations/comfyui/MFlashKV_H3 ARCH=sm_80
PYTHONPATH="$COMFYUI" "$COMFYUI/.venv/bin/python" integrations/comfyui/check_block.py
install -d "$COMFYUI/custom_nodes/MFlashKV_H3"
install -m 644 integrations/comfyui/MFlashKV_H3/{__init__.py,libmf_h3.so} "$COMFYUI/custom_nodes/MFlashKV_H3/"
```

The GPU check needs no model files. It compares a streamed block against
the native H3 implementation with a non-aligned token count, several head
groups and both scalar and per-token modulation. Use bash for the install
command. Build the shared library while the node is offline or replace it
atomically. Restart ComfyUI when the queue is empty.

## Workflow

1. Select **MFlashKV H3 RAM Loader** instead of Load Diffusion Model and
   select `minimax_h3_fl2va_pruned_int8_convrot.safetensors`. Connect
   MODEL to the normal model-only LoRA loaders or guider and scheduler.
2. Select the MiniMax CLIP loader with device set to CPU. Use the H3
   video VAE and MiniMaxH3ImageToVideo. Start with 128 x 128 and 5 frames.
3. Use the sampler settings appropriate for the installed checkpoint and LoRAs.
   Use **MFlashKV H3 Serial VAE Decode** with the sampler output and the
   same H3 VAE. Then use CreateVideo and SaveVideo. This decoder uses
   ComfyUI's native H3 spatial blending and temporal windows but processes
   a single spatial tile per call. The stock H3 decoder can batch four
   tiles even with VAEDecodeTiled, which can exhaust the shared GPU.
4. Check the log for verified pages, mapped QKV size and sampler progress.
   Verify the video dimensions and decoded frame count. Disabling the
   extension only requires switching the graph back to the stock loader.

## Scope and costs

The checkpoint occupies about 19.53 GiB of mapped RAM. Projection and
feed-forward work is chunked by token. Each group of four heads attends
to the complete sequence with CUDA SDPA. The workspace is reused between
blocks and released after the forward pass. This costs PCIe bandwidth and
time. It does not cache K/V across denoising steps, modify the LLM or turn
system RAM into a transparent CUDA heap.

Use one job at a time. Allow separate RAM for the CPU text encoder, video
output, model patches and ComfyUI caches. The allocator enforces a 24 GiB
per-store cap, checks memlock and leaves 64 GiB of available host memory
when allocating. GPU memory is still needed for kernels, residuals, VAE
and weight transfers. Watch other GPU jobs and start small. Sparse/custom
attention, training, graph capture and alternative models are outside
the supported path. The integration is specific to this checkpoint.

## Reproduction profile

- A30 (SM80), CUDA Toolkit 12.2, PyTorch CUDA 12.6. The runtime warns
  that optimized CUDA 13 kernels are unavailable. The extension does not
  require a driver replacement.
- Run with `--disable-async-offload --disable-comfy-compiler --vram-headroom 0.6`
  on the constrained worker. These are process-wide settings. Other graphs
  in the same process may run more slowly.
- In the native block check, the maximum absolute difference observed in
  BF16 was 0.0009765625. This check uses synthetic values, not real weights.
- The video test uses a synthetic square image, CPU MiniMax text encoding,
  1024 x 1024, 90 frames, one turbo LoRA, four Euler steps with the simple
  scheduler, and 24 fps. No upscaling is involved. The 30,015-token test
  needed a 1,231 MiB mapped attention workspace per forward pass. Token
  count depends on the prompt and inputs. This is a test profile, not a
  guaranteed minimum VRAM configuration.
