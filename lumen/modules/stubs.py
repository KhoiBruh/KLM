"""Stage 2 (StaticMemory/PKM), stage 3 (ContextMemory/Fast Weights), and stage 4 (HaltingRouter/MoR)."""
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

	Maintains a per-head linear fast-weight matrix W_fast [B, H, dh, dh].
	- read(z [B, Lc, D], state) -> z with gated residual (chunk j reads W_fast^(j-1)).
	- write(h [B, Lc, D], state) -> W_fast^(j) via exact chunk-parallel WY/UT delta rule
	  with learned chunk decay alpha_j in (0, 1) and per-concept strength beta_t in (0, 1).
	"""

	def __init__(self, cfg):
		super().__init__()
		d = cfg.d_core
		h = cfg.context_heads or cfg.n_heads_core
		assert d % h == 0
		self.h = h
		self.dh = d // h
		self.chunk_size = cfg.context_chunk_size
		assert self.chunk_size > 0

		# 2D projections -> Muon; decay/strength/gate -> AdamW (see lumen/optim.py).
		self.write_norm = RMSNorm(d)
		self.w_q = nn.Linear(d, d, bias=False)
		self.w_k = nn.Linear(d, d, bias=False)
		self.w_v = nn.Linear(d, d, bias=False)
		self.w_o = nn.Linear(d, d, bias=False)
		self.decay_proj = nn.Linear(d, h, bias=True)
		self.strength_proj = nn.Linear(d, h, bias=True)
		nn.init.constant_(self.decay_proj.bias, 2.0)  # sigmoid(2) ~ 0.88 retention
		nn.init.constant_(self.strength_proj.bias, -1.0)  # sigmoid(-1) ~ 0.27 write strength
		self.gated = GatedResidual(d, init=cfg.memory_gate_init)

		# Lightweight health stats (updated outside torch.compile).
		self._last_stats: dict[str, float] = {}

	def init_state(self, batch_size: int, device, dtype=torch.float32) -> torch.Tensor:
		return torch.zeros(batch_size, self.h, self.dh, self.dh, device=device, dtype=torch.float32)

	def read(self, z: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
		B, Lc, D = z.shape
		q = self.w_q(z).view(B, Lc, self.h, self.dh).transpose(1, 2).float()
		q = F.normalize(q, p=2, dim=-1, eps=1e-6)
		y = torch.matmul(q, state.float())  # [B, H, Lc, dh]
		out = self.w_o(y.transpose(1, 2).reshape(B, Lc, D).to(z.dtype))
		return self.gated(z, out)

	def write(self, h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
		B, Lc, _ = h.shape
		hn = self.write_norm(h)
		k = self.w_k(hn).view(B, Lc, self.h, self.dh).transpose(1, 2).float()
		k = F.normalize(k, p=2, dim=-1, eps=1e-6)
		v = self.w_v(hn).view(B, Lc, self.h, self.dh).transpose(1, 2).float()
		v = F.rms_norm(v, (self.dh,), eps=1e-6)

		# Soft-capped logits in [-4, 4] prevent sigmoid saturation / head collapse.
		alpha_logits = 4.0 * torch.tanh(self.decay_proj(hn.mean(dim=1)).float() / 4.0)
		beta_logits = 4.0 * torch.tanh(self.strength_proj(hn).float() / 4.0)
		alpha = torch.sigmoid(alpha_logits)  # [B, H]
		beta = torch.sigmoid(beta_logits).transpose(1, 2)  # [B, H, Lc]

		# Exact chunk-parallel WY/UT form of sequential delta updates:
		#   S_0 = alpha_j * state
		#   S_t = S_{t-1} + beta_t * k_t (v_t - S_{t-1}^T k_t)^T
		# => (I + tril(diag(beta) K K^T, -1)) U = beta * (V - K S_0),  S_new = S_0 + K^T U
		s0 = state.float() * alpha[:, :, None, None]
		kk = torch.matmul(k, k.transpose(-1, -2))  # [B, H, Lc, Lc]
		eye = torch.eye(Lc, device=h.device, dtype=torch.float32)
		M = eye + torch.tril(beta.unsqueeze(-1) * kk, diagonal=-1)
		rhs = beta.unsqueeze(-1) * (v - torch.matmul(k, s0))  # [B, H, Lc, dh]
		u_eff = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
		s_new = s0 + torch.matmul(k.transpose(-1, -2), u_eff)

		if not torch.compiler.is_compiling():
			with torch.no_grad():
				self._last_stats = dict(
					state_norm=float(s_new.norm(dim=(-2, -1)).mean()),
					alpha_mean=float(alpha.mean()),
					beta_mean=float(beta.mean()),
					gate_rms=float(self.gated.gate.float().pow(2).mean().sqrt()),
				)

		return s_new

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		"""Batched chunk-parallel Gated DeltaNet over full concept sequence [B, C, D].

		Precomputes WY/UT factors (U_wy, W_wy) for all M-1 write chunks in a single
		batched triangular solve, then runs a tiny M-step state recurrence.
		Chunk j reads only state^(j-1) (strictly causal: previous chunks only).
		"""
		B, C, D = z.shape
		Lc = self.chunk_size
		pad = (-C) % Lc
		z_pad = F.pad(z, (0, 0, 0, pad)) if pad else z
		M = z_pad.shape[1] // Lc

		q = self.w_q(z_pad).view(B, M, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4).float()
		q = F.normalize(q, p=2, dim=-1, eps=1e-6)  # [B, M, H, Lc, dh]

		state = self.init_state(B, z.device)
		if M == 1:
			y = torch.matmul(q[:, 0], state).transpose(1, 2).reshape(B, Lc, D)[:, :C].to(z.dtype)
			return self.gated(z, self.w_o(y))

		# Precompute WY factors for all M_w = M - 1 writing chunks in one batched pass.
		Mw = M - 1
		hn = self.write_norm(z_pad[:, : Mw * Lc])
		k = self.w_k(hn).view(B, Mw, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4).float()
		k = F.normalize(k, p=2, dim=-1, eps=1e-6)
		v = self.w_v(hn).view(B, Mw, Lc, self.h, self.dh).permute(0, 1, 3, 2, 4).float()
		v = F.rms_norm(v, (self.dh,), eps=1e-6)

		hn_chunks = hn.view(B, Mw, Lc, D)
		alpha_logits = 4.0 * torch.tanh(self.decay_proj(hn_chunks.mean(dim=2)).float() / 4.0)
		beta_logits = 4.0 * torch.tanh(self.strength_proj(hn_chunks).float() / 4.0)
		alpha = torch.sigmoid(alpha_logits)  # [B, Mw, H]
		beta = torch.sigmoid(beta_logits).permute(0, 1, 3, 2)  # [B, Mw, H, Lc]

		kk = torch.matmul(k, k.transpose(-1, -2))  # [B, Mw, H, Lc, Lc]
		eye = torch.eye(Lc, device=z.device, dtype=torch.float32)
		M_tri = eye + torch.tril(beta.unsqueeze(-1) * kk, diagonal=-1)
		rhs = torch.cat((beta.unsqueeze(-1) * v, beta.unsqueeze(-1) * k), dim=-1)  # [B, Mw, H, Lc, 2*dh]
		wy = torch.linalg.solve_triangular(M_tri, rhs, upper=False, unitriangular=True)
		u_wy, w_wy = wy.chunk(2, dim=-1)

		outs = []
		for j in range(M):
			outs.append(torch.matmul(q[:, j], state))  # [B, H, Lc, dh]
			if j < Mw:
				s0 = state * alpha[:, j, :, None, None]
				u_eff = u_wy[:, j] - torch.matmul(w_wy[:, j], s0)
				state = s0 + torch.matmul(k[:, j].transpose(-1, -2), u_eff)

		if not torch.compiler.is_compiling():
			with torch.no_grad():
				self._last_stats = dict(
					state_norm=float(state.norm(dim=(-2, -1)).mean()),
					alpha_mean=float(alpha.mean()),
					beta_mean=float(beta.mean()),
					gate_rms=float(self.gated.gate.float().pow(2).mean().sqrt()),
				)

		y = torch.stack(outs, dim=1).permute(0, 1, 3, 2, 4).reshape(B, M * Lc, D)[:, :C].to(z.dtype)
		return self.gated(z, self.w_o(y))

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)


class HaltingRouter(nn.Module):
	"""Token-choice MoR halting router (stage 4).

	Per-concept causal score p_i^(r) = sigmoid(softcap(w^T RMSNorm(Z_i^(r)) + b)) in (0, 1).
	No cross-sequence pooling or top-k, preserving strict patch-level causality.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.norm = RMSNorm(cfg.d_core)
		self.proj = nn.Linear(cfg.d_core, 1, bias=True)
		nn.init.constant_(self.proj.bias, 1.0)  # sigmoid(1) ~ 0.73 initial execution prob
		self.ponder_weight = cfg.router_ponder_weight
		self.balance_weight = cfg.router_balance_weight
		self.target_depth = cfg.router_target_depth if cfg.router_target_depth > 0 else 0.75 * cfg.n_loops
		self.threshold = cfg.router_threshold
		self._last_stats: dict[str, float] = {}

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		logits = self.proj(self.norm(z)).squeeze(-1).float()  # [B, C]
		logits = 4.0 * torch.tanh(logits / 4.0)  # prevent dead 0/1 saturation
		return torch.sigmoid(logits)

	def compute_aux_loss(self, ps: list[torch.Tensor]) -> torch.Tensor:
		p_stack = torch.stack(ps, dim=0)  # [R, B, C]
		depth = p_stack.sum(dim=0)  # [B, C]
		mean_depth = depth.mean()
		ponder = self.ponder_weight * mean_depth
		balance = self.balance_weight * (mean_depth - self.target_depth).pow(2)
		aux = ponder + balance

		if not torch.compiler.is_compiling():
			with torch.no_grad():
				self._last_stats = dict(
					mean_depth=float(mean_depth),
					std_depth=float(depth.std()),
					min_p=float(p_stack.min()),
					max_p=float(p_stack.max()),
					aux_loss=float(aux),
				)

		return aux

	def health_stats(self) -> dict[str, float]:
		return dict(self._last_stats)
