"""Stage 2 implemented (StaticMemory/PKM); stage 3-4 modules remain stubs."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import GatedResidual, RMSNorm


class StaticMemory(nn.Module):
	"""Product-Key Memory (stage 2). forward(z [B,C,D]) -> z with gated residual.

	Per head: query RMSNormed, split in two halves scored against two subkey
	sets of size pkm_subkeys; top-pkm_candidates per half are combined
	(candidates^2 combos) and the top-pkm_topk slots read via EmbeddingBag.
	Slot-hit counts accumulate in a buffer for health monitoring.
	"""

	def __init__(self, cfg):
		super().__init__()
		d, h = cfg.d_core, cfg.pkm_heads
		assert d % h == 0 and (d // h) % 2 == 0
		self.h, self.dh, self.dsub = h, d // h, d // h // 2
		self.n, self.topk, self.cand = cfg.pkm_subkeys, cfg.pkm_topk, cfg.pkm_candidates
		assert self.cand * self.cand >= self.topk
		n_slots = self.n * self.n
		self.q_norm = RMSNorm(self.dh)
		self.pkm_keys1 = nn.Parameter(torch.randn(h, self.n, self.dsub) * 0.1)
		self.pkm_keys2 = nn.Parameter(torch.randn(h, self.n, self.dsub) * 0.1)
		self.pkm_values = nn.Parameter(torch.randn(h, n_slots, self.dh) * 0.02)
		self.gated = GatedResidual(d, init=cfg.memory_gate_init)
		self.register_buffer("slot_counts", torch.zeros(h * n_slots))

	def forward(self, z):
		B, C, D = z.shape
		q = self.q_norm(z.view(B, C, self.h, self.dh))
		qa, qb = q.chunk(2, dim=-1)
		va, ia = torch.topk(torch.einsum("bchd,hnd->bchn", qa, self.pkm_keys1), self.cand, dim=-1)
		vb, ib = torch.topk(torch.einsum("bchd,hnd->bchn", qb, self.pkm_keys2), self.cand, dim=-1)
		vals, idx = torch.topk((va.unsqueeze(-1) + vb.unsqueeze(-2)).reshape(B, C, self.h, -1), self.topk, dim=-1)
		slot = torch.gather(ia, -1, idx // self.cand) * self.n + torch.gather(ib, -1, idx % self.cand)
		w = torch.softmax(vals, dim=-1)

		outs = []
		for hh in range(self.h):
			outs.append(F.embedding_bag(
				slot[:, :, hh].reshape(-1, self.topk), self.pkm_values[hh],
				per_sample_weights=w[:, :, hh].reshape(-1, self.topk), mode="sum"))
		out = torch.stack(outs, dim=2).view(B, C, D)

		if not torch.compiler.is_compiling():
			with torch.no_grad():
				offs = (torch.arange(self.h, device=z.device) * (self.n * self.n)).view(1, 1, -1, 1)
				flat = (slot + offs).reshape(-1)
				self.slot_counts.index_add_(0, flat, torch.ones_like(flat, dtype=self.slot_counts.dtype))

		return self.gated(z, out)

	def usage_stats(self):
		"""Window since last reset: fraction of slots hit and KL(counts || uniform)."""
		c = self.slot_counts.float()
		total = c.sum().item()
		kl = 0.0
		if total > 0:
			p = c[c > 0] / total
			kl = float((p * (p * p.numel()).log()).sum())
		return dict(hit_frac=float((c > 0).float().mean()), kl=kl, selections=total)

	def reset_stats(self):
		self.slot_counts.zero_()


class ContextMemory(nn.Module):
	"""Chunk-wise Gated DeltaNet fast weights (stage 3).

	read(z [B,C,D]) -> z  (chunk j reads state after chunks < j)
	write(h [B,C,D])      (delta-rule update after loop R)
	"""

	def __init__(self, cfg):
		super().__init__()
		raise NotImplementedError("ContextMemory (fast weights) is planned for stage 3")

	def read(self, z):  # pragma: no cover
		raise NotImplementedError

	def write(self, h):  # pragma: no cover
		raise NotImplementedError


class HaltingRouter(nn.Module):
	"""Token-choice MoR halting router (stage 4). forward(z) -> p [B,C] in (0,1)."""

	def __init__(self, cfg):
		super().__init__()
		raise NotImplementedError("HaltingRouter (MoR) is planned for stage 4")

	def forward(self, z):  # pragma: no cover
		raise NotImplementedError
