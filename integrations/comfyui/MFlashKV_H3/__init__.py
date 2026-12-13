import ctypes
import logging
import os
from pathlib import Path
import resource
import time
import weakref

import psutil
import torch
import comfy.sd
import torch.nn.attention
import comfy.ldm.minimax.model as h3
import comfy.utils
import comfy.model_management
from comfy_api.latest import ComfyExtension, io
import folder_paths

H3 = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
PAGE = 4096
GIB = 1 << 30
ptr = ctypes.c_void_p


def backend():
    lib = ctypes.CDLL(str(Path(__file__).with_name("libmf_h3.so")))
    lib.mf_open.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    lib.mf_read.argtypes = [ptr, ptr, ptr, ctypes.c_uint32, ptr]
    lib.mf_close.argtypes = [ptr]
    return lib


def release(lib, handle):
    rc = lib.mf_close(handle)
    if rc:
        logging.error("MFlashKV H3 release failed (%d)", rc)
    else:
        logging.info("MFlashKV H3 pool released")


def allocate_pages(size, device):
    capacity = (size + PAGE - 1) // PAGE * PAGE
    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if not size or capacity > 24 * GIB or psutil.virtual_memory().available < capacity + 64 * GIB:
        raise RuntimeError("MFlashKV H3 requires a model up to 24 GiB and 64 GiB of free host headroom")
    if limit != resource.RLIM_INFINITY and capacity > limit:
        raise RuntimeError("MFlashKV H3 exceeds the locked memory limit")
    lib = backend()
    handle, address = ptr(), ptr()
    rc = lib.mf_open(device, capacity, ctypes.byref(handle), ctypes.byref(address))
    if rc:
        raise RuntimeError(f"MFlashKV H3 RAM allocation failed ({rc})")
    pages = (ctypes.c_ubyte * capacity).from_address(address.value)
    # torch.frombuffer retains this owner until the final tensor storage is gone.
    owner = weakref.finalize(pages, release, lib, handle)
    owner.atexit = False
    pages.owner = (lib, handle)
    return pages


def mapped_file(path, device):
    size = os.stat(path).st_size
    pages = allocate_pages(size, device)
    capacity = len(pages)
    lib, handle = pages.owner
    view = memoryview(pages).cast("B")
    progress = comfy.utils.ProgressBar((size + (1 << 28) - 1) >> 28)
    with open(path, "rb", buffering=0) as f:
        pos = 0
        while pos < size:
            comfy.model_management.throw_exception_if_processing_interrupted()
            n = f.readinto(view[pos:min(pos + (1 << 28), size)])
            if not n:
                raise OSError("H3 weights changed while reading")
            pos += n
            progress.update(1)
    samples = [0, capacity // PAGE // 2, capacity // PAGE - 1]
    ids = torch.tensor(samples, dtype=torch.int64, device=device)
    data = torch.empty((len(samples), PAGE), dtype=torch.uint8, device=device)
    rc = lib.mf_read(handle, ids.data_ptr(), data.data_ptr(), len(samples), torch.cuda.current_stream(device).cuda_stream)
    if rc or data.cpu().numpy().tobytes() != b"".join(view[i*PAGE:(i+1)*PAGE] for i in samples):
        raise RuntimeError(f"MFlashKV H3 CUDA page verification failed ({rc})")
    logging.info("MFlashKV H3 GPU %d verified 3 pages in %d blocks", device, capacity // PAGE)
    return pages


def serial_blocks(forward):
    def run(h, t_emb, mod_segments, layout, transformer_options):
        opts = dict(transformer_options, prefetch_dynamic_vbars=False)
        opts["mf_h3_scratch"] = {}
        logging.info("MFlashKV H3 packed rows %s, free %d MiB", tuple(h.shape), torch.cuda.mem_get_info()[0] >> 20)
        return forward(h, t_emb, mod_segments, layout, opts)
    return run


def streamed_block(block):
    # Each head still attends to the entire packed AV sequence. Only change
    # the partitioning of independent axes, never split the softmax dimension.
    def run(x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None):
        if attention is not None or comfy.model_management.in_training:
            raise RuntimeError("MFlashKV H3 supports dense H3 inference only")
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
            scratch["qkv"] = torch.frombuffer(pages, dtype=x.dtype, count=3*heads*n*dim).view(heads//group, n, 3, group, dim)
            logging.info("MFlashKV H3 mapped QKV %d MiB, %d heads per pass", size >> 20, group)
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
                        tag = row if isinstance(row, int) else row[a-start:b-start]
                        segs.append((a-i, b-i, tag))
                yield i, j, segs

        for i, j, segments in tiles():
            y = h3._mod_scale_shift(block.norm1(x[i:j]), s1, c1, segments)
            proj = attn.qkv_proj(y).view(1, j-i, 3, heads, dim)
            freqs = rope_freqs[:, i:j]
            comfy.quant_ops.ck.rms_rope_split_half_(
                proj[:, :, 0], proj[:, :, 1], freqs, qw, kw,
                epsilon=attn.q_norm.eps, rot_dim=freqs.shape[-3]*2)
            packed = proj.view(j-i, 3, heads//group, group, dim).movedim(2, 0).contiguous()
            for dest, src in zip(store[:, i:j], packed):
                dest.copy_(src, non_blocking=True)
            del y, proj, packed, dest, src
        # Reuse each group's Q slot for its output. Copies are ordered on
        # the same stream, and no host access is needed between transfers.
        for pages in store:
            comfy.model_management.throw_exception_if_processing_interrupted()
            part = pages.to(x.device, non_blocking=True)
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in part.unbind(1))
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION,
                                                 torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            pages.view(-1)[:n*group*dim].copy_(out.transpose(1, 2).reshape(-1), non_blocking=True)
            del part, q, k, v, out
        results = store.flatten(1)[:, :n*group*dim].view(heads//group, n, group*dim)
        for i, j, segments in tiles():
            buf = x.new_empty((heads//group, j-i, group*dim))
            for dest, src in zip(buf, results[:, i:j]):
                dest.copy_(src, non_blocking=True)
            out = attn.out_proj(buf.transpose(0,1).reshape(j-i, heads*dim))
            h3._mod_gate(x[i:j], g1, out, segments)
            del out, dest, src, buf
        for i, j, segments in tiles():
            y = h3._mod_scale_shift(block.norm2(x[i:j]), s2, c2, segments)
            h3._mod_gate(x[i:j], g2, block.mlp(y), segments)
            del y
        return x
    return run


def load_h3(path):
    started = time.monotonic()
    device = comfy.model_management.get_torch_device()
    if device.type != "cuda" or not comfy.memory_management.aimdo_enabled:
        raise RuntimeError("MFlashKV H3 requires CUDA and ComfyUI DynamicVRAM")
    stat = os.stat(path)
    state, metadata = comfy.utils.load_safetensors(path)
    with torch.cuda.device(device):
        pages = mapped_file(path, torch.cuda.current_device())
    current = os.stat(path)
    if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns):
        raise OSError("H3 weights changed during load")
    for key, tensor in state.items():
        if tensor.numel():
            offset = tensor.untyped_storage()._comfy_tensor_file_slice.offset
            state[key] = torch.frombuffer(pages, dtype=tensor.dtype, count=tensor.numel(), offset=offset).view(tensor.shape)
    model = comfy.sd.load_diffusion_model_state_dict(state, metadata=metadata)
    if model is None:
        raise RuntimeError("Unrecognized H3 diffusion checkpoint")
    model.add_object_patch("diffusion_model._run_blocks", serial_blocks(model.get_model_object("diffusion_model._run_blocks")))
    blocks = model.get_model_object("diffusion_model.blocks")
    for index, block in enumerate(blocks):
        model.add_object_patch(f"diffusion_model.blocks.{index}.forward", streamed_block(block))
    model.cached_patcher_init = (load_h3, (path,))
    logging.info("MFlashKV H3 loaded %.2f GiB in %.2f seconds", stat.st_size / GIB, time.monotonic() - started)
    return model


class MFlashKVH3Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MFlashKVH3Loader", display_name="MFlashKV  H3 RAM Loader",
                         category="model/loaders", inputs=[io.Combo.Input("unet_name", options=[H3])],
                         outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, unet_name):
        if unet_name != H3:
            raise ValueError("Expected the MiniMax H3 FL2VA INT8 checkpoint")
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        return io.NodeOutput(load_h3(path))


class MFlashKVH3Decode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MFlashKVH3Decode", display_name="MFlashKV H3 Serial VAE Decode",
                         category="model/latent", inputs=[io.Latent.Input("samples"), io.Vae.Input("vae")],
                         outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, samples, vae):
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        decoder = vae.first_stage_model
        if type(decoder) is not MiniMaxH3VideoVAE or not decoder.tiling:
            raise ValueError("Expected a spatially tiled MiniMax H3 video VAE")
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        if latent.ndim != 5 or latent.shape[0] != 1:
            raise ValueError("Use a single H3 video per job")

        def serial_row(z_row, x_idx, x_len):
            # Preserve H3's own tile coordinates, blending and time windows.
            # The default row decoder can batch four tiles on a shared GPU.
            for start, length in zip(x_idx, x_len):
                comfy.model_management.throw_exception_if_processing_interrupted()
                tile = z_row[..., start // decoder.vae_ratio:(start + length) // decoder.vae_ratio]
                yield decoder._decode_pixels(tile.contiguous())

        local = vae.clone()
        local.patcher.add_object_patch("_decode_tile_row", serial_row)
        images = local.decode_tiled(latent, tile_x=16, tile_y=16, overlap=2, tile_t=8, overlap_t=2)
        return io.NodeOutput(images.flatten(0, 1) if images.ndim == 5 else images)


class Extension(ComfyExtension):
    async def get_node_list(self):
        return [MFlashKVH3Loader, MFlashKVH3Decode]


async def comfy_entrypoint():
    return Extension()
