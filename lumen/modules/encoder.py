"""Causal local byte encoder with intra-patch attention pooling."""
from __future__ import annotations

import torch
import torch.nn as nn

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

	def forward(self, x: torch.Tensor, patcher):
		"""x: [B, T] uint8/long -> (byte states [B,T,d_lang], concepts [B,C,d_core])."""
		B, T = x.shape
		C = patcher.num_patches(T)
		P = T // C
		h = self.embed(x.long())
		mask = sliding_causal_mask(T, self.cfg.local_window, x.device)
		bm = sliding_block_mask(B, self.cfg.n_heads_lang, T, self.cfg.local_window, x.device) if self.cfg.use_flex_attention else None
		for layer in self.layers:
			h = layer(h, mask=mask, block_mask=bm)
		h = self.norm(h)
		# pooling restricted to bytes inside each patch
		hp = h.view(B, C, P, -1)
		if self.pooler == "flatten":
			return h, self.out_norm(self.to_core(hp.reshape(B, C, P * hp.shape[-1])))

		w = torch.softmax((hp @ self.pool_query) * hp.shape[-1] ** -0.5, -1)
		pooled = (w.unsqueeze(-1) * hp).sum(dim=2)
		return h, self.out_norm(self.to_core(pooled))
