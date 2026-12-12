"""Muon optimizer + hybrid Muon/AdamW parameter grouping."""
from __future__ import annotations

import torch
import torch.nn as nn

# Name fragments that always go to AdamW, even if 2D.
ADAMW_KEYWORDS = (
	"embed", "lm_head", "router", "gate", "pkm", "step_emb", "bos",
	"decay", "strength", "pool_query", "fast_init"
)


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
	"""Orthogonalize G with a quintic Newton-Schulz iteration (Keller Jordan)."""
	assert G.ndim == 2
	a, b, c = 3.4445, -4.7750, 2.0315
	X = G.bfloat16()
	transposed = X.size(0) > X.size(1)
	if transposed:
		X = X.T

	X = X / (X.norm() + 1e-7)
	for _ in range(steps):
		A = X @ X.T
		B = b * A + c * A @ A
		X = a * X + B @ X

	if transposed:
		X = X.T

	return X.to(G.dtype)


@torch.no_grad()
def _zeropower_batched(Gs, steps: int = 5):
	"""Same NS5 as zeropower_via_newtonschulz5, batched over same-shape matrices (one bmm)."""
	a, b, c = 3.4445, -4.7750, 2.0315
	X = torch.stack(Gs).bfloat16()
	transposed = X.size(1) > X.size(2)
	if transposed:
		X = X.transpose(1, 2)

	X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
	for _ in range(steps):
		A = X @ X.transpose(1, 2)
		B = b * A + c * (A @ A)
		X = a * X + B @ X

	if transposed:
		X = X.transpose(1, 2)

	return X.to(Gs[0].dtype).unbind(0)


class Muon(torch.optim.Optimizer):
	def __init__(
		self,
		params,
		lr=3e-3,
		momentum=0.95,
		nesterov=True,
		ns_steps=5,
		weight_decay=0.0
	):
		super().__init__(
			params, dict(
				lr=lr, momentum=momentum, nesterov=nesterov,
				ns_steps=ns_steps, weight_decay=weight_decay
			)
		)

	@torch.no_grad()
	def step(self, closure=None):
		loss = closure() if closure is not None else None
		for group in self.param_groups:
			params, grads, bufs = [], [], []
			for p in group["params"]:
				if p.grad is None:
					continue

				state = self.state[p]
				if "buf" not in state:
					state["buf"] = torch.zeros_like(p.grad)

				params.append(p)
				grads.append(p.grad)
				bufs.append(state["buf"])

			torch._foreach_lerp_(bufs, grads, 1 - group["momentum"])
			eff = grads
			if group["nesterov"]:
				torch._foreach_lerp_(grads, bufs, group["momentum"])
			else:
				eff = bufs

			todo = list(zip(params, eff))

			# Batch Newton-Schulz by shape: dozens of tiny per-matrix launches -> one bmm per shape.
			groups = {}
			for p, g in todo:
				groups.setdefault(tuple(g.shape), []).append((p, g))

			for (rows, cols), items in groups.items():
				us = _zeropower_batched([g for _, g in items], group["ns_steps"])
				# RMS(u)=1/sqrt(max(rows,cols)); 0.5 matches AdamW's empirical update RMS (~0.5*lr).
				scale = 0.5 * max(rows, cols) ** 0.5
				ps = [p for p, _ in items]
				if group["weight_decay"]:
					f = 1 - group["lr"] * group["weight_decay"]
					torch._foreach_mul_(ps, [f] * len(ps))

				torch._foreach_add_(ps, list(us), alpha=-group["lr"] * scale)

		return loss


def split_params(model: nn.Module):
	muon, adamw = [], []
	for name, p in model.named_parameters():
		if not p.requires_grad:
			continue

		if p.ndim == 2 and not any(k in name for k in ADAMW_KEYWORDS):
			muon.append((name, p))
		else:
			adamw.append((name, p))

	return muon, adamw


def build_optimizers(
	model: nn.Module,
	learn_rate: float,
	weight_decay: float = 0.0
):
	muon, adamw = split_params(model)
	opts = []
	if muon:
		opts.append(
			Muon(
				[p for _, p in muon],
				learn_rate,
				weight_decay=weight_decay
			)
		)

	if adamw:
		opts.append(
			torch.optim.AdamW(
				[p for _, p in adamw],
				learn_rate,
				(0.9, 0.95),
				weight_decay=0.0,
				fused=all(p.is_cuda for _, p in adamw)
			)
		)

	for o in opts:
		for g in o.param_groups:
			g["base_lr"] = g["lr"]

	return opts
