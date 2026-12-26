#!/usr/bin/env python3
# harvestwright: inclusionai-uni-merge https://github.com/inclusionAI/Uni-merge tier - 2026-12-25
"""Record what reaches each layer of a LoRA, for `tw.py merge --inputs`.

python lora_inputs.py --base <model id or folder> --lora <PEFT folder or file> --prompts p.jsonl --out x.safetensors
       [--n 32] [--positions 32] [--device cuda] [--chat] [--all-layers]

p.jsonl holds one JSON object per line with "text": a prompt just as the LoRA sees it in use, without an answer
(--chat wraps each one as a user turn in the base's chat template). Take them from the training side, never from the items
you will score with. --all-layers records the layers this LoRA leaves alone too: use it when the LoRAs of one merge change
different layers, so that each has a say in what the others do there. Needs torch and transformers; reads text models whose layer names follow PEFT
(`base_model.model.<layer>`). A LoRA for an image model needs the same recording inside its own pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tw  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--positions", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--all-layers", action="store_true")
    a = ap.parse_args()
    if a.n < 1 or a.positions < 1:
        raise tw.Bad("--n and --positions are at least 1")
    try:
        rows = [json.loads(x)["text"] for x in Path(a.prompts).read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise tw.Bad(f"{a.prompts}: one JSON object with \"text\" per line ({type(e).__name__})")
    if not all(isinstance(r, str) and r.strip() for r in rows):
        raise tw.Bad(f"{a.prompts}: every \"text\" is a string that is not empty")
    rows = rows[:a.n]
    if not rows:
        raise tw.Bad(f"{a.prompts} holds no prompts")
    warn = []
    parts, _ = tw.lora_parts(a.lora, warn)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(a.device).eval()
    layers = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    short = {p: p[len("base_model.model."):] if p.startswith("base_model.model.") else p for p in parts}
    lost = [p for p, n in short.items() if n not in layers]
    if lost:
        raise tw.Bad(f"{len(lost)} of {len(parts)} LoRA layers are not in this base, e.g. {lost[0]}")
    odd = [p for p, (up, down, *_) in parts.items() if layers[short[p]].weight.shape != (up.shape[0], down.shape[1])]
    if odd:
        raise tw.Bad(f"{len(odd)} of {len(parts)} LoRA layers have another size than this base, e.g. {odd[0]}: wrong base")
    head = model.get_output_embeddings()
    names = {n: "base_model.model." + n for n, m in layers.items() if m is not head} if a.all_layers else {}
    names.update({n: p for p, n in short.items()})
    seen = {p: [] for p in names.values()}

    def hook(p):
        def f(mod, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            x = x[torch.linspace(0, len(x) - 1, min(a.positions, len(x))).long().to(x.device)]
            seen[p].append((x / (x @ x.T).norm().clamp(min=1e-12).sqrt()).cpu())  # every prompt weighs the same
        return f
    with torch.no_grad():
        for p, (up, down, *_) in parts.items():
            w = layers[short[p]].weight
            w.copy_((w.float() + torch.from_numpy(up @ down).float().to(w.device)).to(w.dtype))
        hs = [layers[n].register_forward_pre_hook(hook(p)) for n, p in names.items()]
        for r in rows:
            if a.chat:
                r = tok.apply_chat_template([{"role": "user", "content": r}], add_generation_prompt=True, tokenize=False)
            model(**tok(r, return_tensors="pt", add_special_tokens=not a.chat).to(a.device))
        for h in hs:
            h.remove()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tw.st_write(out, {p: torch.cat(v).numpy() for p, v in seen.items() if v}, {"prompts": str(len(rows)), "lora": tw.lora_name(a.lora)}, "fp16")
    tw.out({"ok": True, "file": str(out), "bytes": out.stat().st_size, "layers": len(seen), "lora_layers": len(parts), "prompts": len(rows), "warn": warn})


if __name__ == "__main__":
    try:
        main()
    except tw.Bad as e:
        tw.out({"ok": False, "error": str(e)}, 1)
