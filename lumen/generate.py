"""Autoregressive byte generation (naive full recompute; correct by construction)."""
from __future__ import annotations

import torch


@torch.no_grad()
def next_byte_logits(model, ctx: torch.Tensor) -> torch.Tensor:
    """ctx [B, L] -> logits for byte L, shape [B, 256]."""
    cfg = model.cfg
    P = cfg.patch_size if cfg.model_type == "lumen" else 1
    max_len = cfg.max_seq_len
    if ctx.shape[1] > max_len:
        ctx = ctx[:, -max_len:]
    L = ctx.shape[1]
    pad = (-L) % P
    if pad:  # right padding is invisible to position L-1 (causality)
        ctx = torch.cat([ctx, ctx.new_zeros(ctx.shape[0], pad)], dim=1)
        if ctx.shape[1] > max_len:
            ctx = ctx[:, P:]
            L -= P
    return model(ctx)[:, L - 1].float()


@torch.no_grad()
def generate(model, prompt: bytes, max_new: int = 200, temperature: float = 0.8,
             top_k: int = 50, device="cpu", stop_byte: int | None = 0) -> bytes:
    was_training = model.training
    model.eval()
    ctx = torch.tensor([list(prompt) or [0]], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        logits = next_byte_logits(model, ctx)
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                v, _ = logits.topk(top_k)
                logits[logits < v[:, -1:]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        b = int(nxt)
        if stop_byte is not None and b == stop_byte:
            break
        out.append(b)
        ctx = torch.cat([ctx, nxt], dim=1)
    model.train(was_training)
    return bytes(out)


if __name__ == "__main__":
    import argparse
    from safetensors.torch import load_model
    from .config import load_config
    from .model import build_model

    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max_new", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(load_config(a.config).model).to(dev)
    load_model(m, a.checkpoint)
    txt = generate(m, a.prompt.encode(), a.max_new, a.temperature, device=dev)
    print(a.prompt + txt.decode("utf-8", errors="replace"))
