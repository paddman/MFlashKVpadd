# H3 inference with a single ROCm GPU

This integration targets dense MiniMax H3 video inference with the legacy ComfyUI ModelPatcher. It has been exercised on one MI210 (gfx90a), ROCm 7.2, PyTorch 2.14.1 and ComfyUI 0.47.0. Keep it in a dedicated, single-job process. It requires a Linux cgroup v2 with memory.swap.max set to zero for the worker. Do not change system swap settings.

## Build and check

Run from the repository root with the ComfyUI environment active. Set COMFY_ROOT to its checkout. Pick an idle GPU before running. The example assumes GPU 0 and an existing systemd user manager.

```sh
make -C integrations/comfyui/MFlashKV_H3_ROCm ARCH=gfx90a
python integrations/comfyui/test_h3_cache.py
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 PYTHONPATH="$COMFY_ROOT" \
  timeout -k 10 100 python integrations/comfyui/check_h3_rocm.py
```

The synthetic check compares 24 query rows per four-head group across 36,875 tokens with reference SDPA. It needs about 1.48 GiB of mapped memory, a sufficient memlock limit and at least 64 GiB of available host headroom. Mapped storage retains its owner until tensors are freed. The HIP bridge synchronizes each external copy on the PyTorch stream. The attention path requires Flash SDPA. An unsupported backend fails instead of allocating a quadratic attention matrix.

## Model placement

Initialize ComfyUI argument parsing before importing the modules. Use normal VRAM, one visible GPU, and the following worker options.

```text
--disable-dynamic-vram --disable-mmap --disable-fast-disk --disable-async-offload
--disable-comfy-compiler --reserve-vram 6 --cache-none --offline
```

Use a bounded worker such as a transient user service with MemorySwapMax=0, MemoryMax=208G, LimitCORE=0 and a job-specific RuntimeMaxSec. The process-local weight budget defaults to 64 GiB with 128 GiB of available RAM headroom. Both are configurable via MFLASHKV_MODEL_RAM_BUDGET_GIB and MFLASHKV_MODEL_RAM_HEADROOM_GIB. Admission includes up to two file sizes for cold construction. A worker with too little room refuses a new load.

Add integrations/comfyui to the Python path. The MFlashKVH3ROCm node patches attention only. In a serialized Python runner, use the resident API around the individual model calls to schedule weight migration.

```python
from MFlashKV_H3_ROCm import MFlashKVH3ROCm
from MFlashKV_H3_ROCm import resident as ram

clip = ram.get_clip((text_encoder_name,), "minimax")
video = ram.get_vae(video_vae_name)
audio = ram.get_vae(audio_vae_name)
model = ram.get_unet(checkpoint_name, "default")
model = ram.with_lora(model, adapter_name, strength)
model = MFlashKVH3ROCm.execute(model)[0]

with ram.active_weights(clip):
    conditioning = clip.encode_from_tokens_scheduled(tokens)
with ram.active_weights(video, "encode"):
    keyframe = video.encode(image)
with ram.active_weights(audio, "encode"):
    guide = audio.encode(waveform)
# Construct the sampler and H3 conditioning with both guides here.
# Pass the final patched model, including the sigma shift, to the scope.
with ram.active_weights(shifted_model):
    video_latent = sample_video()
with ram.active_weights(video, "decode"):
    frames = video.decode(video_latent)
```

The example shows the stage boundaries. The host application supplies the media, preprocessing, temporal alignment, conditioning and sampler. The scope parks unused H3 VAE branches, requests full GPU placement of the active weights, then unloads the model and restores its branches on exit. Keep graph construction and all inference serialized. Do not use a shared server, a second job, CPU model inference or automatic disk offload. Loader hits return fresh patcher clones that share the base model. Restarting the worker clears the cache. Check ram.POOL.stats() for hits, misses and logical bytes.

## Validation and rollback

Test the same checkpoint, adapter, seed and sampler on both paths. Confirm device placement, finite outputs, release after an exception, short-sample equivalence and a real video decode. The cache test uses synthetic objects and does not replace GPU tests. The extension supports dense H3 only. Other architectures, sparse attention and multi-GPU inference have not been validated here.

To roll back, stop only the dedicated worker, remove this integration from its Python path and return to the previous checkout. The extension does not patch production services or change global system settings.
