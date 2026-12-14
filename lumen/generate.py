"""Autoregressive byte generation with incremental KV-cache (and naive fallback)."""
from __future__ import annotations

import torch


@torch.no_grad()
def next_byte_logits(model, ctx: torch.Tensor) -> torch.Tensor:
	"""ctx [B, L] -> logits for byte L, shape [B, 256]."""
	cfg = model.cfg
	P = cfg.patch_size if (cfg.model_type == "lumen" and cfg.patcher == "fixed") else 1
	max_len = cfg.max_seq_len
	if ctx.shape[1] > max_len:
		ctx = ctx[:, -max_len:]

	L = ctx.shape[1]
	pad = (-L) % P

	if pad:  # right padding is invisible to position L-1 (causality)
		ctx = torch.cat([ctx, ctx.new_zeros(ctx.shape[0], pad)], 1)
		if ctx.shape[1] > max_len:
			ctx = ctx[:, P:]
			L -= P
	return model(ctx)[:, L - 1].float()


def _sample_byte(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
	if temperature <= 0:
		return logits.argmax(-1, keepdim=True)
	logits = logits / temperature
	if top_k:
		v, _ = logits.topk(top_k)
		logits = logits.masked_fill(logits < v[:, -1:], -float("inf"))
	return torch.multinomial(torch.softmax(logits, -1), 1)


@torch.no_grad()
def generate(
	model, prompt: bytes, max_new: int = 200, temperature: float = 0.8,
	top_k: int = 50, device="cpu", stop_byte: int | None = 0, use_cache: bool = True
) -> bytes:
	if max_new <= 0:
		return b""

	was_training = model.training
	model.eval()
	try:
		init_bytes = list(prompt) or [0]
		out: list[int] = []

		if not use_cache:
			ctx = torch.tensor([init_bytes], dtype=torch.long, device=device)
			for _ in range(max_new):
				logits = next_byte_logits(model, ctx)
				nxt = _sample_byte(logits, temperature, top_k)
				b = int(nxt.item())
				if stop_byte is not None and b == stop_byte:
					break
				out.append(b)
				ctx = torch.cat([ctx, nxt], 1)
			return bytes(out)

		max_len = model.cfg.max_seq_len
		keep = max(1, max_len // 2)
		if len(init_bytes) > max_len:
			init_bytes = init_bytes[-max_len:]

		history = list(init_bytes)
		cache = model.init_cache()
		ctx0 = torch.tensor([init_bytes], dtype=torch.long, device=device)
		logits = model.forward_cached(ctx0, cache)[:, -1].float()

		for step in range(max_new):
			nxt = _sample_byte(logits, temperature, top_k)
			b = int(nxt.item())
			if stop_byte is not None and b == stop_byte:
				break
			out.append(b)
			history.append(b)
			if step + 1 == max_new:
				break
			if cache.byte_pos >= max_len:
				cache.reset()
				win = torch.tensor([history[-keep:]], dtype=torch.long, device=device)
				logits = model.forward_cached(win, cache)[:, -1].float()
			else:
				logits = model.forward_cached(nxt, cache)[:, -1].float()

		return bytes(out)
	finally:
		model.train(was_training)


if __name__ == "__main__":
	import argparse
	import time
	from safetensors.torch import load_model
	from .config import load_config
	from .model import build_model

	ap = argparse.ArgumentParser()
	ap.add_argument("config")
	ap.add_argument("checkpoint")
	ap.add_argument("--prompt", default="Once upon a time")
	ap.add_argument("--max_new", type=int, default=300)
	ap.add_argument("--temperature", type=float, default=0.8)
	ap.add_argument("--no-cache", action="store_true")
	a = ap.parse_args()
	dev = "cuda" if torch.cuda.is_available() else "cpu"
	m = build_model(load_config(a.config).model).to(dev)
	load_model(m, a.checkpoint)
	t0 = time.perf_counter()
	txt = generate(m, a.prompt.encode(), a.max_new, a.temperature, device=dev, use_cache=not a.no_cache)
	dt = time.perf_counter() - t0
	print(a.prompt + txt.decode("utf-8", errors="replace"))
	print(f"\n[{len(txt)} bytes in {dt:.3f}s = {len(txt) / max(dt, 1e-9):.1f} B/s]")
