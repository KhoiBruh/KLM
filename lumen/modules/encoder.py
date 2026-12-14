"""Causal local byte encoder with intra-patch attention pooling."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, RMSNorm, RotaryEmbedding, sliding_block_mask, sliding_causal_mask


class ByteEncoder(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_lang
		self.embed = nn.Embedding(cfg.vocab_size, d)
		rope = RotaryEmbedding(d // cfg.n_heads_lang, cfg.max_seq_len, cfg.rope_base)
		self.layers = nn.ModuleList(
			Block(d, cfg.n_heads_lang, rope, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.enc_layers)
		)
		self.norm = RMSNorm(d)
		self.pooler = cfg.pooler
		if self.pooler == "flatten":
			self.pool_query = None
			self.to_core = nn.Linear(d * cfg.patch_size, cfg.d_core, False)
		else:
			self.pool_query = nn.Parameter(torch.randn(d) * d ** -0.5)
			self.to_core = nn.Linear(d, cfg.d_core, False)
		self.out_norm = RMSNorm(cfg.d_core)
		self.grad_ckpt = False

	def forward(self, x: torch.Tensor, patcher, patch_ids: torch.Tensor | None = None):
		"""x: [B, T] uint8/long -> (byte states [B,T,d_lang], concepts [B,C,d_core])."""
		B, T = x.shape
		if patch_ids is None:
			patch_ids = patcher.patch_ids(x)
		h = self.embed(x.long())
		mask = sliding_causal_mask(T, self.cfg.local_window, x.device)
		bm = sliding_block_mask(B, self.cfg.n_heads_lang, T, self.cfg.local_window, x.device) if self.cfg.use_flex_attention else None
		for layer in self.layers:
			if self.grad_ckpt and self.training:
				h = checkpoint(layer, h, mask, False, None, None, bm, None, use_reentrant=False)
			else:
				h = layer(h, mask=mask, block_mask=bm)
		h = self.norm(h)

		# Fixed-size patches: fast reshape path (patch_ids is 1D [T]).
		if patch_ids.ndim == 1:
			C = patcher.num_patches(T)
			P = T // C
			hp = h.view(B, C, P, -1)
			if self.pooler == "flatten":
				return h, self.out_norm(self.to_core(hp.reshape(B, C, P * hp.shape[-1])))

			w = torch.softmax((hp @ self.pool_query) * hp.shape[-1] ** -0.5, -1)
			pooled = (w.unsqueeze(-1) * hp).sum(dim=2)
			return h, self.out_norm(self.to_core(pooled))

		# Variable-length patches (stage 5 entropy patcher): segmented softmax pooling over [B, T].
		if self.pooler == "flatten":
			raise ValueError("pooler='flatten' only supports fixed patches")
		if self.cfg.entropy_max_concepts > 0:
			C = min(T, self.cfg.entropy_max_concepts)
		else:
			C = int(patch_ids.max().item()) + 1
		scores = (h @ self.pool_query).float() * (h.shape[-1] ** -0.5)  # [B, T]
		flat_idx = (patch_ids + (torch.arange(B, device=h.device) * C)[:, None]).reshape(-1)
		max_s = torch.full((B * C,), -1e9, device=h.device, dtype=torch.float32)
		max_s.scatter_reduce_(0, flat_idx, scores.reshape(-1), reduce="amax", include_self=True)
		exp_s = torch.exp(scores.reshape(-1) - max_s[flat_idx])
		sum_e = torch.zeros(B * C, device=h.device, dtype=torch.float32)
		sum_e.scatter_add_(0, flat_idx, exp_s)
		w = (exp_s / sum_e[flat_idx].clamp_min(1e-12)).to(h.dtype)
		pooled = torch.zeros(B * C, h.shape[-1], device=h.device, dtype=h.dtype)
		pooled.index_add_(0, flat_idx, h.reshape(-1, h.shape[-1]) * w.unsqueeze(-1))
		return h, self.out_norm(self.to_core(pooled.view(B, C, -1)))
