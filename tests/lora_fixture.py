# harvestwright: rd-moss-lora-shrink https://www.reddit.com/comments/1yhjkg3/ tier - 2026-12-12
"""Synthetic LoRA files for testing tw.py shrink (numpy only, no real weights).

python tests/lora_fixture.py OUT.safetensors [--seed N] [--rank R] [--modules M] [--dim D]
       [--decay F] [--style kohya|peft] [--conv] [--dtype fp32|bf16]
Each module's update has singular values decaying as decay**i, so low ranks keep most of the energy.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "trainwright" / "scripts"))
import tw  # noqa: E402


def make(path, seed=0, rank=16, modules=6, dim=320, decay=0.55, style="kohya", conv=False, dtype="fp32"):
    import numpy as np
    rng = np.random.default_rng(seed)
    t = {}
    for i in range(modules):
        out_d, in_d = dim + 64 * (i % 3), dim
        q1, _ = np.linalg.qr(rng.standard_normal((out_d, rank)))
        q2, _ = np.linalg.qr(rng.standard_normal((in_d * (9 if conv and i % 2 else 1), rank)))
        s = 0.05 * decay ** np.arange(rank)
        alpha = rank / 2.0
        up = q1 * np.sqrt(s) / np.sqrt(alpha / rank)
        down = (np.sqrt(s)[:, None] * q2.T)
        if conv and i % 2:
            down = down.reshape(rank, in_d, 3, 3)
            up = up.reshape(out_d, rank, 1, 1)
        pre = f"lora_unet_block_{i}" if style == "kohya" else f"transformer.blocks.{i}.attn.to_q"
        dn, upk = (".lora_down.weight", ".lora_up.weight") if style == "kohya" else (".lora_A.weight", ".lora_B.weight")
        t[pre + dn] = down.astype("float32")
        t[pre + upk] = up.astype("float32")
        if style == "kohya":
            t[pre + ".alpha"] = np.asarray(alpha, dtype="float32")
        else:
            # peft files carry no alpha: bake the scale in so delta = B @ A
            t[pre + upk] = (up * (alpha / rank)).astype("float32")
    tw.st_write(path, t, {"ss_network_dim": str(rank)}, dtype)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--modules", type=int, default=6)
    ap.add_argument("--dim", type=int, default=320)
    ap.add_argument("--decay", type=float, default=0.55)
    ap.add_argument("--style", choices=["kohya", "peft"], default="kohya")
    ap.add_argument("--conv", action="store_true")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    a = ap.parse_args()
    make(a.out, a.seed, a.rank, a.modules, a.dim, a.decay, a.style, a.conv, a.dtype)
    print(a.out)
