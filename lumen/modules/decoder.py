"""Causal byte decoder: O(T) direct concept injection + MultiSlotLocalCross + O(1) FastWeightCrossRead."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, FastWeightCrossRead, GatedResidual, KVCache, MultiSlotLocalCross, RMSNorm, RotaryEmbedding, chunk_causal_mask, sliding_block_mask, sliding_causal_mask


class ByteDecoder(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.multi_slot_layer = cfg.dec_multi_slot_layer
		self.fast_mem_layer = cfg.dec_fast_mem_layer
		self.global_layer = cfg.dec_global_layer
		if self.global_layer >= 0:
			assert self.global_layer < cfg.dec_layers
		self.bypass_fast_mem = bool(getattr(cfg, "bypass_fast_mem", False))
		d = cfg.d_lang
		rope = RotaryEmbedding(d // cfg.n_heads_lang, cfg.max_seq_len, cfg.rope_base)
		self.layers = nn.ModuleList(
			Block(d, cfg.n_heads_lang, rope, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.dec_layers)
		)
		self.to_lang = nn.Linear(cfg.d_core, d, bias=False)
		self.concept_gate = GatedResidual(d, init=0.5)
		self.multi_slot = None
		self.fast_mem = None
		if self.multi_slot_layer >= 0:
			assert self.multi_slot_layer < cfg.dec_layers
			self.multi_slot = MultiSlotLocalCross(
				d, cfg.n_heads_lang, cfg.d_core,
				n_slots=cfg.dec_multi_slot_k, qk_norm=cfg.use_qk_norm
			)
		if self.fast_mem_layer >= 0:
			assert self.fast_mem_layer < cfg.dec_layers
			self.fast_mem = FastWeightCrossRead(
				d, cfg.dec_fast_mem_heads, cfg.d_core,
				chunk_size=cfg.dec_fast_mem_chunk, gate_init=cfg.memory_gate_init,
				multiscale=cfg.dec_fast_mem_multiscale
			)
		self.bos = nn.Parameter(torch.zeros(1, 1, cfg.d_core))
		self.norm = RMSNorm(d)
		self.lm_head = nn.Linear(d, cfg.vocab_size, False)
		self.grad_ckpt = False

	def forward(self, h_bytes, concepts, avail):
		"""h_bytes [B,T,d_lang], concepts [B,C,d_core], exact causal avail -> logits [B,T,256].

		ctx = [bos, c_0, ..., c_{C-1}], byte t uses avail=(t+1)//P or pid[t+1]
		(strictly causal: last byte of patch i sees c_i when predicting first byte of patch i+1).
		"""
		B, T, _ = h_bytes.shape
		ctx = torch.cat(
			[self.bos.expand(B, -1, -1).to(concepts.dtype), concepts],
			1
		)  # [B, C+1, d_core]

		window = self.cfg.local_window
		use_flex = self.cfg.use_flex_attention and h_bytes.is_cuda and T >= 128 and (T % 128 == 0 or torch.compiler.is_compiling())
		if T <= window:
			mask, bm, is_causal = None, None, True
		elif use_flex:
			mask, bm, is_causal = None, sliding_block_mask(None, None, T, window, h_bytes.device), False
		else:
			mask, bm, is_causal = sliding_causal_mask(T, window, h_bytes.device), None, False

		if avail.ndim == 1:
			c_per_byte = ctx[:, avail]
		else:
			c_per_byte = torch.gather(ctx, 1, avail.unsqueeze(-1).expand(-1, -1, ctx.shape[-1]))
		h = self.concept_gate(h_bytes, self.to_lang(c_per_byte))
		for i, layer in enumerate(self.layers):
			if i == self.global_layer:
				l_mask, l_causal, l_bm = None, True, None
			else:
				l_mask, l_causal, l_bm = mask, is_causal, bm
			if self.grad_ckpt and self.training:
				h = checkpoint(layer, h, l_mask, l_causal, l_bm, use_reentrant=False)
			else:
				h = layer(h, mask=l_mask, is_causal=l_causal, block_mask=l_bm)
			if self.multi_slot is not None and i == self.multi_slot_layer:
				if self.grad_ckpt and self.training:
					h = checkpoint(self.multi_slot, h, ctx, avail, use_reentrant=False)
				else:
					h = self.multi_slot(h, ctx, avail)
			if self.fast_mem is not None and not self.bypass_fast_mem and i == self.fast_mem_layer:
				if self.grad_ckpt and self.training:
					h = checkpoint(self.fast_mem, h, ctx, avail, use_reentrant=False)
				else:
					h = self.fast_mem(h, ctx, avail)
		return self.lm_head(self.norm(h))

	def forward_cached(
		self, h_bytes: torch.Tensor, self_kv: list[KVCache],
		pos_offset: int, c_lang: torch.Tensor,
		slot_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
		fast_mem_info: tuple | None = None
	) -> torch.Tensor:
		"""Incremental byte decoder: h_bytes [B, L, d_lang] -> logits [B, L, 256]."""
		_, L, _ = h_bytes.shape
		window = self.cfg.local_window
		mask = None
		if L > 1 and (pos_offset > 0 or (window > 0 and L > window)):
			kv_start = max(0, pos_offset - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(L, pos_offset + L - kv_start, pos_offset, kv_start, window, h_bytes.device)
		global_mask = (
			chunk_causal_mask(L, pos_offset + L, pos_offset, 0, 0, h_bytes.device)
			if (self.global_layer >= 0 and L > 1 and pos_offset > 0) else None
		)

		h = self.concept_gate(h_bytes, c_lang)
		for i, (layer, skv) in enumerate(zip(self.layers, self_kv)):
			if i == self.global_layer:
				h = layer.forward_cached(h, skv, pos_offset, window=0, mask=global_mask)
			else:
				h = layer.forward_cached(h, skv, pos_offset, window=window, mask=mask)
			if self.multi_slot is not None and i == self.multi_slot_layer:
				h = self.multi_slot.attend_slots(h, slot_kv[0], slot_kv[1])
			if self.fast_mem is not None and not self.bypass_fast_mem and i == self.fast_mem_layer:
				if fast_mem_info[0] == "state":
					h = self.fast_mem.read_state(h, fast_mem_info[1])
				else:
					h = self.fast_mem.forward_cached_chunk(h, fast_mem_info[1], fast_mem_info[2], fast_mem_info[3])
		return self.lm_head(self.norm(h))
