"""Serialized H3 model cache and scoped ROCm weight placement."""

import os
import threading
from contextlib import contextmanager
from pathlib import Path

import comfy.memory_management
import comfy.model_management as mm
import comfy.sd
import comfy.system_memory
import comfy.utils
import folder_paths
import nodes
import torch
from comfy.cli_args import args

from .resident_cache import GIB, ModelKey, ResidentPool

POOL = ResidentPool(
    int(os.getenv("MFLASHKV_MODEL_RAM_BUDGET_GIB", "64")) * GIB,
    int(os.getenv("MFLASHKV_MODEL_RAM_HEADROOM_GIB", "128")) * GIB,
    comfy.system_memory.virtual_memory_available,
)


def preflight():
    require_no_swap()
    # Single-GPU worker, no hidden CPU-inference fallback or disk-backed AIMDO.
    if (
        not torch.version.hip
        or torch.cuda.device_count() != 1
        or mm.get_torch_device().type != "cuda"
    ):
        raise RuntimeError(
            "MFlashKV resident models require one visible ROCm GPU; use an isolated per-GPU worker"
        )
    if any(
        getattr(args, k, False)
        for k in (
            "cpu",
            "cpu_vae",
            "gpu_only",
            "highvram",
            "lowvram",
            "novram",
            "fast_disk",
            "mmap_torch_files",
        )
    ):
        raise RuntimeError(
            "Use NORMAL_VRAM GPU compute with RAM offload; incompatible CLI option selected"
        )
    if not args.disable_mmap or not args.disable_fast_disk or comfy.memory_management.aimdo_enabled:
        raise RuntimeError(
            "Require --disable-mmap --disable-fast-disk and legacy ModelPatcher (no disk-backed AIMDO)"
        )
    if mm.vram_state != mm.VRAMState.NORMAL_VRAM:
        raise RuntimeError("Require NORMAL_VRAM")


def patcher(value):
    return getattr(value, "patcher", value)


def validate_device(value):
    p = patcher(value)
    if p.load_device.type != "cuda" or p.offload_device.type != "cpu" or p.is_dynamic():
        raise RuntimeError(
            "Expected GPU load_device, CPU RAM offload_device and legacy ModelPatcher; no CPU inference allowed"
        )
    return value


def clone_model(value):
    return validate_device(value.clone())


def model_measure(value):
    return patcher(validate_device(value)).model_size()


def key(kind, folder, names, options=()):
    paths = tuple(folder_paths.get_full_path_or_raise(folder, n) for n in names)
    # The option tuple contains the visible GPU ordinal and loader dtype/type.
    return ModelKey.build(kind, paths, (str(mm.get_torch_device()),) + tuple(options))


def get_unet(unet_name, weight_dtype):
    preflight()
    if weight_dtype != "default":
        raise ValueError("Use the checkpoint dtype")
    k = key("UNET", "diffusion_models", [unet_name], (weight_dtype,))
    return POOL.get(
        k,
        lambda: nodes.UNETLoader().load_unet(unet_name, weight_dtype)[0],
        model_measure,
        clone_model,
    )


def get_clip(clip_names, clip_type, device="default"):
    if clip_type != "minimax" or len(clip_names) != 1:
        raise ValueError("Expected a single MiniMax H3 text encoder")
    preflight()
    if device != "default":
        raise RuntimeError("CPU CLIP inference is forbidden by this node")
    k = key("CLIP", "text_encoders", clip_names, (clip_type,))
    pathlist = [p[0] for p in k.files]

    def load():
        ctype = comfy.sd.CLIPType.MINIMAX
        cpu = torch.device("cpu")
        opts = {"load_device": mm.get_torch_device(), "offload_device": cpu, "initial_device": cpu}
        return comfy.sd.load_clip(
            ckpt_paths=pathlist,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=ctype,
            model_options=opts,
            disable_dynamic=True,
        )

    return POOL.get(k, load, model_measure, clone_model)


def get_vae(vae_name):
    preflight()
    # Only normal single-file VAE weights. Synthetic/TAESD special loaders
    # deliberately not supported here until their multiple files are keyed.
    if (
        vae_name in nodes.VAELoader.image_taes
        or os.path.splitext(vae_name)[0] in nodes.VAELoader.video_taes
        or vae_name == "pixel_space"
    ):
        raise ValueError("Only ordinary single-file VAE weights are supported")
    k = key("VAE", "vae", [vae_name])
    return POOL.get(k, lambda: nodes.VAELoader().load_vae(vae_name)[0], model_measure, clone_model)


def get_lora(lora_name):
    preflight()
    k = key("LORA", "loras", [lora_name])

    def load():
        return comfy.utils.load_torch_file(k.files[0][0], safe_load=True, return_metadata=True)

    def measure(value):
        tensors = value[0].values()
        seen = set()
        total = 0
        for t in tensors:
            if isinstance(t, torch.Tensor):
                s = t.untyped_storage()
                addr = s.data_ptr()
                if addr not in seen:
                    seen.add(addr)
                    total += s.nbytes()
        return total

    return POOL.get(k, load, measure, lambda value: value)


def with_lora(model, lora_name, strength_model):
    lora, metadata = get_lora(lora_name)
    return comfy.sd.load_lora_for_models(
        model, None, lora, strength_model, 0, lora_metadata=metadata
    )[0]


_guard = threading.Lock()
# The two H3 VAEs have independent encoder and decoder modules. Keep their
# parent buffers visible for normalization in both directions.
_inactive = {
    ("MiniMaxH3VideoVAE", "encode"): ("decoder", "post_quant_conv"),
    ("MiniMaxH3VideoVAE", "decode"): ("encoder", "quant_conv"),
    ("MiniMaxH3AudioVAE", "encode"): ("decoder", "dec_in_proj", "logs_proj"),
}


def require_no_swap():
    paths = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next(p[3:] for p in paths if p.startswith("0::"))
    limit = Path("/sys/fs/cgroup") / relative.lstrip("/") / "memory.swap.max"
    if limit.read_text().strip() != "0":
        raise RuntimeError("Run the isolated worker with MemorySwapMax=0")


@contextmanager
def active_weights(value, operation=None):
    """Bring one model onto the GPU, then offload it even on cancellation.

    Enter before calling the native encoder, sampler, or decoder. Never share
    a patcher with another worker. Only H3 VAEs support branch selection.
    """
    preflight()
    p = patcher(validate_device(value))
    root = p.model
    omit = () if operation is None else _inactive[type(root).__name__, operation]
    if not _guard.acquire(blocking=False):
        raise RuntimeError("Overlapping GPU stages are not supported")
    try:
        if mm.current_loaded_models or any(t.device.type != "cpu" for t in root.parameters()):
            raise RuntimeError("Expected an idle, dedicated worker with weights in RAM")
        parked = {name: getattr(root, name) for name in omit}
        try:
            for name in parked:
                setattr(root, name, None)
            mm.load_models_gpu([p], force_full_load=True)
            torch.cuda.synchronize()
            if root.model_lowvram or any(t.device != p.load_device for t in root.parameters()):
                raise RuntimeError("Model was not fully placed on the selected GPU")
            yield value
        finally:
            try:
                mm.unload_model_and_clones(p)
                torch.cuda.synchronize()
                mm.soft_empty_cache(force=True)
            finally:
                for name, module in parked.items():
                    setattr(root, name, module)
        if any(t.device.type != "cpu" for t in root.parameters()):
            raise RuntimeError("Weights remained on the GPU after offload")
    finally:
        _guard.release()
