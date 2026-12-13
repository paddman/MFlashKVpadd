"""Compare the streamed block with ComfyUI on a synthetic packed sequence."""
import torch

import MFlashKV_H3 as mf
from comfy.ldm.minimax import model as h3


@torch.inference_mode()
def check():
    torch.manual_seed(71)
    n, width, dtype = 2213, 256, torch.bfloat16
    device = torch.device("cuda", torch.cuda.current_device())
    block = h3.DiTBlock(width, 8, 128, 512, 128, 1e-5, 1e-5, operations=torch.nn,
                        device=device, dtype=dtype).eval().requires_grad_(False)
    x = torch.randn(n, width, device=device, dtype=dtype)
    t = torch.randn(2, 128, device=device, dtype=dtype)
    segments = [(0, 21, 1), (21, 2117, torch.arange(2096, device=device) % 6), (2117, n, 0)]
    rope = h3.rope_rotation_table(torch.randn(n, 96, device=device), dtype)
    ref = block(x.clone(), t, segments, rope)
    actual = mf.streamed_block(block)(x.clone(), t, segments, rope, {"mf_h3_scratch": {}})
    torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.025)
    print("OK, max abs delta:", (actual.float() - ref.float()).abs().max().item())


if __name__ == "__main__":
    check()
