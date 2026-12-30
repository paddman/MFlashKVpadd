"""Validate full-length grouped attention against SDPA at 24 positions."""

import argparse
import json
import time

import MFlashKV_H3_ROCm as mf
import torch


@torch.inference_mode()
def run(n, groups, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda", 0)
    group = 4
    dim = 128
    dtype = torch.bfloat16
    count = groups * n * 3 * group * dim
    size = count * 2
    free_before = torch.cuda.mem_get_info(dev)[0]
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    pages = mf.allocate_pages(size, 0)
    store = torch.frombuffer(pages, dtype=dtype, count=count).view(groups, n, 3, group, dim)
    reference = []
    # Tile batches match the production grouped layout and maintain small VRAM.
    for lo in range(0, n, 2048):
        hi = min(n, lo + 2048)
        data = torch.randn((groups, hi - lo, 3, group, dim), dtype=dtype, device=dev)
        for dest, src in zip(store[:, lo:hi], data):
            mf.copy_ram(dest, src)
        del data, dest, src
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for i in range(groups):
        part = torch.empty_like(store[i], device=dev)
        mf.copy_ram(part, store[i])
        q, k, v = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in part.unbind(1))
        # First, middle, and final 8 queries; all keys are visible.
        indices = torch.tensor(
            list(range(8)) + list(range(n // 2, n // 2 + 8)) + list(range(n - 8, n)), device=dev
        )
        ref = torch.nn.functional.scaled_dot_product_attention(q[:, :, indices], k, v)
        reference.append(ref[0].transpose(0, 1).reshape(24, -1).contiguous())
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    result = mf.attend(store, dev)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    ranges = ((0, 8), (n // 2, n // 2 + 8), (n - 8, n))
    maxerr = 0.0
    for i in range(groups):
        shards = []
        for lo, hi in ranges:
            a = torch.empty((hi - lo, group * dim), device=dev, dtype=dtype)
            mf.copy_ram(a, result[i, lo:hi])
            shards.append(a)
        actual = torch.cat(shards)
        torch.testing.assert_close(actual, reference[i], rtol=0.03, atol=0.03)
        maxerr = max(maxerr, (actual - reference[i]).abs().max().item())
    print(
        json.dumps(
            dict(
                tokens=n,
                groups=groups,
                host_qkv_bytes=size,
                stage_seconds=t1 - t0,
                reference_seconds=t2 - t1,
                attention_seconds=t3 - t2,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(dev),
                free_before_bytes=free_before,
                max_abs=maxerr,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=36875)
    p.add_argument("--groups", type=int, default=14)
    p.add_argument("--seed", type=int, default=19)
    a = p.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError("one isolated AMD GPU required")
    if not 32 <= a.tokens <= 40000 or not 1 <= a.groups <= 14:
        raise ValueError("guarded benchmark ranges")
    run(a.tokens, a.groups, a.seed)
