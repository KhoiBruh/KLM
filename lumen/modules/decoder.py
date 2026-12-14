"""Causal byte decoder; cross-attends to concepts shifted by one patch."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, KVCache, RMSNorm, RotaryEmbedding, chunk_causal_mask, patch_block_mask, sliding_block_mask, sliding_causal_mask


class ByteDecoder(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_lang
		rope = RotaryEmbedding(d // cfg.n_heads_lang, cfg.max_seq_len, cfg.rope_base)
		self.layers = nn.ModuleList(
			Block(d, cfg.n_heads_lang, rope, cross_dim=cfg.d_core, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.dec_layers)
		)
		self.bos = nn.Parameter(torch.zeros(1, 1, cfg.d_core))
		self.norm = RMSNorm(d)
		self.lm_head = nn.Linear(d, cfg.vocab_size, False)
		self.grad_ckpt = False

	def forward(self, h_bytes, concepts, patch_ids):
		"""h_bytes [B,T,d_lang], concepts [B,C,d_core], patch_ids [T] -> logits [B,T,256].

		Byte t (in patch i) sees ctx[0..i] where ctx = [bos, c_0, ..., c_{C-2}],
		i.e. only concepts of patches strictly before i.
		"""
		B, T, _ = h_bytes.shape
		ctx = torch.cat(
			[self.bos.expand(B, -1, -1).to(concepts.dtype),
			 concepts[:, :-1]],
			1
		)  # [B, C, d_core]
		C = ctx.shape[1]
		if patch_ids.ndim == 1:
			ctx_mask = torch.arange(C, device=ctx.device)[None, :] <= patch_ids[:, None]
			ctx_bm = patch_block_mask(B, self.cfg.n_heads_lang, T, C, self.cfg.patch_size, h_bytes.device) if self.cfg.use_flex_attention else None
		else:
			ctx_mask = (torch.arange(C, device=ctx.device)[None, None, :] <= patch_ids[:, :, None]).unsqueeze(1)
			ctx_bm = None
		mask = sliding_causal_mask(T, self.cfg.local_window, h_bytes.device)
		bm = sliding_block_mask(B, self.cfg.n_heads_lang, T, self.cfg.local_window, h_bytes.device) if self.cfg.use_flex_attention else None
		h = h_bytes
		for layer in self.layers:
			if self.grad_ckpt and self.training:
				h = checkpoint(layer, h, mask, False, ctx, ctx_mask, bm, ctx_bm, use_reentrant=False)
			else:
				h = layer(h, mask=mask, ctx=ctx, ctx_mask=ctx_mask, block_mask=bm, ctx_block_mask=ctx_bm)

		return self.lm_head(self.norm(h))

	def append_concepts(self, concepts: torch.Tensor, cross_kv: list[KVCache]) -> None:
		"""Project new concepts [B, K, d_core] once and append to each decoder layer's cross-KV cache."""
		for layer, ckv in zip(self.layers, cross_kv):
			layer.cross.append_kv(concepts, ckv)

	def forward_cached(
		self, h_bytes: torch.Tensor, self_kv: list[KVCache], cross_kv: list[KVCache],
		pos_offset: int, ctx_mask: torch.Tensor | None = None
	) -> torch.Tensor:
		"""Incremental byte decoder: h_bytes [B, L, d_lang] -> logits [B, L, 256]."""
		_, L, _ = h_bytes.shape
		window = self.cfg.local_window
		mask = None
		if L > 1 and (pos_offset > 0 or (window > 0 and L > window)):
			kv_start = max(0, pos_offset - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(L, pos_offset + L - kv_start, pos_offset, kv_start, window, h_bytes.device)
		h = h_bytes
		for layer, skv, ckv in zip(self.layers, self_kv, cross_kv):
			h = layer.forward_cached(
				h, skv, pos_offset, window=window, mask=mask,
				cross_cache=ckv, ctx_mask=ctx_mask
			)
		return self.lm_head(self.norm(h))
