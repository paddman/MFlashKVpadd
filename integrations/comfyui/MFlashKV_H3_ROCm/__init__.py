import ctypes
import logging
import resource
import weakref
from functools import lru_cache
from pathlib import Path

import comfy.ldm.minimax.model as h3
import comfy.model_management
import comfy.quant_ops
import comfy.sd
import comfy.utils
import psutil
import torch
from comfy_api.latest import ComfyExtension, io
from torch.nn.attention import SDPBackend, sdpa_kernel

PAGE = 4096
GIB = 1 << 30
ptr = ctypes.c_void_p


@lru_cache(maxsize=1)
def backend():
    lib = ctypes.CDLL(str(Path(__file__).with_name("libmf_video.so")))
    lib.mf_open.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    lib.mf_read.argtypes = [ptr, ptr, ptr, ctypes.c_uint32, ptr]
    lib.mf_close.argtypes = [ptr]
    lib.mf_copy_sync.argtypes = [ptr, ptr, ctypes.c_uint64, ctypes.c_int, ptr]
    lib.mf_copy_sync.restype = ctypes.c_int
    return lib


def copy_ram(dst, src):
    # The tensor view wraps HIP-owned host memory, not Torch-owned pinned
    # memory. Keep the storage owner alive and synchronize the HIP transfer.
    if (
        {dst.device.type, src.device.type} != {"cuda", "cpu"}
        or not dst.is_contiguous()
        or not src.is_contiguous()
    ):
        raise RuntimeError("MFlashKV RAM transfer requires contiguous host/device tensors")
    if dst.dtype != src.dtype or dst.numel() != src.numel():
        raise RuntimeError("MFlashKV RAM transfer geometry mismatch")
    gpu = dst.device if dst.is_cuda else src.device
    if gpu.type != "cuda":
        raise RuntimeError("MFlashKV requires a GPU endpoint")
    with torch.cuda.device(gpu):
        rc = backend().mf_copy_sync(
            dst.data_ptr(),
            src.data_ptr(),
            dst.numel() * dst.element_size(),
            1 if dst.is_cuda else 2,
            torch.cuda.current_stream(gpu).cuda_stream,
        )
    if rc:
        raise RuntimeError(f"MFlashKV HIP copy failed ({rc})")
    return dst


def release(lib, handle):
    rc = lib.mf_close(handle)
    if rc:
        logging.error("MFlashKV HIP release failed (%d)", rc)
    else:
        logging.info("MFlashKV HIP pool released")


def allocate_pages(size, device):
    capacity = (size + PAGE - 1) // PAGE * PAGE
    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if size <= 0 or capacity > 24 * GIB or psutil.virtual_memory().available < capacity + 64 * GIB:
        raise RuntimeError(
            "MFlashKV HIP requires a workspace up to 24 GiB and 64 GiB of free host headroom"
        )
    if limit != resource.RLIM_INFINITY and capacity > limit:
        raise RuntimeError("MFlashKV HIP exceeds the locked memory limit")
    if (
        not torch.version.hip
        or torch.cuda.device_count() != 1
        or device != torch.cuda.current_device()
    ):
        raise RuntimeError("Use a single active ROCm GPU per worker")
    lib = backend()
    handle, address = ptr(), ptr()
    rc = lib.mf_open(device, capacity, ctypes.byref(handle), ctypes.byref(address))
    if rc:
        raise RuntimeError(f"MFlashKV HIP RAM allocation failed ({rc})")
    pages = (ctypes.c_ubyte * capacity).from_address(address.value)
    # torch.frombuffer retains this owner until the final tensor storage is gone.
    owner = weakref.finalize(pages, release, lib, handle)
    owner.atexit = False
    # Check both ends via the MFlashKV HIP kernel on the current torch stream.
    ids = torch.tensor([0, capacity // PAGE - 1], dtype=torch.long, device=device)
    sample = torch.empty((2, PAGE), dtype=torch.uint8, device=device)
    pages[0], pages[-1] = 73, 91
    rc = lib.mf_read(
        handle, ids.data_ptr(), sample.data_ptr(), 2, torch.cuda.current_stream(device).cuda_stream
    )
    if rc or sample[0, 0].item() != 73 or sample[-1, -1].item() != 91:
        raise RuntimeError(f"MFlashKV HIP page verification failed ({rc})")
    pages[0], pages[-1] = 0, 0
    return pages


def serial_blocks(forward):
    def run(h, t_emb, mod_segments, layout, transformer_options):
        opts = dict(transformer_options, prefetch_dynamic_vbars=False)
        opts["mf_h3_scratch"] = {}
        logging.info(
            "MFlashKV HIP packed rows %s, free %d MiB",
            tuple(h.shape),
            torch.cuda.mem_get_info()[0] >> 20,
        )
        return forward(h, t_emb, mod_segments, layout, opts)

    return run


def streamed_block(block):
    # Each head still attends to the entire packed AV sequence. Only change
    # the partitioning of independent axes, never split the softmax dimension.
    def run(x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None):
        if attention is not None or comfy.model_management.in_training:
            raise RuntimeError("MFlashKV HIP supports dense H3 inference only")
        scratch = transformer_options["mf_h3_scratch"]
        attn = block.attn
        n = x.shape[0]
        heads, dim = attn.heads, attn.head_dim
        group = 4
        if heads % group:
            raise ValueError("Unsupported H3 head count")
        if "qkv" not in scratch:
            size = 3 * heads * n * dim * x.element_size()
            pages = allocate_pages(size, x.device.index)
            scratch["qkv"] = torch.frombuffer(pages, dtype=x.dtype, count=3 * heads * n * dim).view(
                heads // group, n, 3, group, dim
            )
            logging.info("MFlashKV HIP mapped QKV %d MiB, %d heads per pass", size >> 20, group)
        store = scratch["qkv"]
        s1, c1, g1, s2, c2, g2 = block.adaln_proj(t_emb)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)

        def tiles():
            for i in range(0, n, 2048):
                comfy.model_management.throw_exception_if_processing_interrupted()
                j = min(n, i + 2048)
                segs = []
                for start, stop, row in mod_segments:
                    a, b = max(start, i), min(stop, j)
                    if a < b:
                        tag = row if isinstance(row, int) else row[a - start : b - start]
                        segs.append((a - i, b - i, tag))
                yield i, j, segs

        for i, j, segments in tiles():
            y = h3._mod_scale_shift(block.norm1(x[i:j]), s1, c1, segments)
            proj = attn.qkv_proj(y).view(1, j - i, 3, heads, dim)
            freqs = rope_freqs[:, i:j]
            comfy.quant_ops.ck.rms_rope_split_half_(
                proj[:, :, 0],
                proj[:, :, 1],
                freqs,
                qw,
                kw,
                epsilon=attn.q_norm.eps,
                rot_dim=freqs.shape[-3] * 2,
            )
            packed = proj.view(j - i, 3, heads // group, group, dim).movedim(2, 0).contiguous()
            for dest, src in zip(store[:, i:j], packed):
                copy_ram(dest, src)
            del y, proj, packed, dest, src
        # Each group reuses its mapped host memory for the result.
        results = attend(store, x.device)
        for i, j, segments in tiles():
            buf = x.new_empty((heads // group, j - i, group * dim))
            for dest, src in zip(buf, results[:, i:j]):
                copy_ram(dest, src)
            out = attn.out_proj(buf.transpose(0, 1).reshape(j - i, heads * dim))
            h3._mod_gate(x[i:j], g1, out, segments)
            del out, dest, src, buf
        for i, j, segments in tiles():
            y = h3._mod_scale_shift(block.norm2(x[i:j]), s2, c2, segments)
            h3._mod_gate(x[i:j], g2, block.mlp(y), segments)
            del y
        return x

    return run


def attend(store, device):
    """One dense SDPA call per four heads. Never allocate a full score matrix."""
    groups, n, _, group, dim = store.shape
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for pages in store:
            comfy.model_management.throw_exception_if_processing_interrupted()
            part = torch.empty_like(pages, device=device)
            copy_ram(part, pages)
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in part.unbind(1))
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            dest = pages.flatten()[: n * group * dim].view(n, group, dim)
            copy_ram(dest, out[0].transpose(0, 1).contiguous())
            del part, q, k, v, out
    return store.flatten(1)[:, : n * group * dim].view(groups, n, group * dim)


class MFlashKVH3ROCm(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MFlashKVH3ROCm",
            display_name="MFlashKV H3 (ROCm RAM)",
            category="model/patches",
            inputs=[io.Model.Input("model")],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model):
        m = model.clone()
        net = m.get_model_object("diffusion_model")
        if type(net) is not h3.MiniMaxH3Model:
            raise ValueError("Expected a MiniMax H3 video model")

        def patch(path, func):
            key = "diffusion_model." + path
            if key in m.object_patches:
                raise ValueError(f"Conflicting patches for {key}")
            m.add_object_patch(key, func)

        patch("_run_blocks", serial_blocks(net._run_blocks))
        for i, block in enumerate(net.blocks):
            patch(f"blocks.{i}.forward", streamed_block(block))
        return io.NodeOutput(m)


class Extension(ComfyExtension):
    async def get_node_list(self):
        return [MFlashKVH3ROCm]


async def comfy_entrypoint():
    return Extension()
