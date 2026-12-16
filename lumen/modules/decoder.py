"""Causal byte decoder; fuses shifted latent concepts via O(T) direct injection or cross-attention."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, ConceptRoPECrossAttn, FastWeightCrossRead, GatedResidual, KVCache, MultiSlotLocalCross, RMSNorm, RotaryEmbedding, chunk_causal_mask, patch_block_mask, sliding_block_mask, sliding_causal_mask


class ByteDecoder(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.mode = cfg.decoder_mode
		self.shift = cfg.decoder_shift
		self.rope_cross_layer = cfg.dec_rope_cross_layer
		self.multi_slot_layer = cfg.dec_multi_slot_layer
		self.fast_mem_layer = cfg.dec_fast_mem_layer
		self.bypass_fast_mem = bool(getattr(cfg, "bypass_fast_mem", False))
		d = cfg.d_lang
		rope = RotaryEmbedding(d // cfg.n_heads_lang, cfg.max_seq_len, cfg.rope_base)
		self.rope_cross = None
		self.multi_slot = None
		self.fast_mem = None
		if self.mode == "direct":
			self.layers = nn.ModuleList(
				Block(d, cfg.n_heads_lang, rope, qk_norm=cfg.use_qk_norm)
				for _ in range(cfg.dec_layers)
			)
			self.to_lang = nn.Linear(cfg.d_core, d, bias=False)
			self.concept_gate = GatedResidual(d, init=0.5)
			if self.rope_cross_layer >= 0:
				assert self.rope_cross_layer < cfg.dec_layers
				concept_rope_max = (cfg.max_seq_len + 2) if cfg.patcher == "entropy" else (cfg.max_seq_len // cfg.patch_size + 3)
				self.rope_cross = ConceptRoPECrossAttn(
					d, cfg.n_heads_lang, cfg.d_core,
					max_concepts=concept_rope_max, rope_base=cfg.rope_base, qk_norm=cfg.use_qk_norm
				)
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
		elif self.mode == "cross":
			self.layers = nn.ModuleList(
				Block(d, cfg.n_heads_lang, rope, cross_dim=cfg.d_core, qk_norm=cfg.use_qk_norm)
				for _ in range(cfg.dec_layers)
			)
			self.to_lang = None
			self.concept_gate = None
		else:
			raise ValueError(f"unknown decoder_mode {self.mode}")
		self.bos = nn.Parameter(torch.zeros(1, 1, cfg.d_core))
		self.norm = RMSNorm(d)
		self.lm_head = nn.Linear(d, cfg.vocab_size, False)
		self.grad_ckpt = False

	def forward(self, h_bytes, concepts, patch_ids, avail=None):
		"""h_bytes [B,T,d_lang], concepts [B,C,d_core], patch_ids/avail -> logits [B,T,256].

		In shift='patch': ctx = [bos, c_0, ..., c_{C-2}], byte t uses avail=patch_ids[t].
		In shift='exact': ctx = [bos, c_0, ..., c_{C-1}], byte t uses avail=(t+1)//P or pid[t+1]
		(strictly causal: last byte of patch i sees c_i when predicting first byte of patch i+1).
		"""
		B, T, _ = h_bytes.shape
		if avail is None:
			avail = patch_ids
		if self.shift == "exact":
			ctx = torch.cat(
				[self.bos.expand(B, -1, -1).to(concepts.dtype), concepts],
				1
			)  # [B, C+1, d_core]
		else:
			ctx = torch.cat(
				[self.bos.expand(B, -1, -1).to(concepts.dtype), concepts[:, :-1]],
				1
			)  # [B, C, d_core]

		window = self.cfg.local_window
		use_flex = self.cfg.use_flex_attention and h_bytes.is_cuda and T >= 128 and (T % 128 == 0 or torch.compiler.is_compiling())
		if T <= window:
			mask, bm, is_causal = None, None, True
		elif use_flex:
			mask, bm, is_causal = None, sliding_block_mask(None, None, T, window, h_bytes.device), False
		else:
			mask, bm, is_causal = sliding_causal_mask(T, window, h_bytes.device), None, False

		if self.mode == "direct":
			if avail.ndim == 1:
				c_per_byte = ctx[:, avail]
				rc_bm = (
					patch_block_mask(None, None, T, ctx.shape[1], self.cfg.patch_size, h_bytes.device, exact=(self.shift == "exact"))
					if (self.rope_cross is not None and use_flex)
					else None
				)
			else:
				c_per_byte = torch.gather(ctx, 1, avail.unsqueeze(-1).expand(-1, -1, ctx.shape[-1]))
				rc_bm = None
			h = self.concept_gate(h_bytes, self.to_lang(c_per_byte))
			for i, layer in enumerate(self.layers):
				if self.grad_ckpt and self.training:
					h = checkpoint(layer, h, mask, is_causal, None, None, bm, None, use_reentrant=False)
				else:
					h = layer(h, mask=mask, is_causal=is_causal, block_mask=bm)
				if self.rope_cross is not None and i == self.rope_cross_layer:
					if self.grad_ckpt and self.training:
						h = checkpoint(self.rope_cross, h, ctx, avail, rc_bm, use_reentrant=False)
					else:
						h = self.rope_cross(h, ctx, avail, ctx_block_mask=rc_bm)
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

		C = ctx.shape[1]
		if avail.ndim == 1:
			if use_flex:
				ctx_mask = None
				ctx_bm = patch_block_mask(None, None, T, C, self.cfg.patch_size, h_bytes.device, exact=(self.shift == "exact"))
			else:
				ctx_mask = torch.arange(C, device=ctx.device)[None, :] <= avail[:, None]
				ctx_bm = None
		else:
			ctx_mask = (torch.arange(C, device=ctx.device)[None, None, :] <= avail[:, :, None]).unsqueeze(1)
			ctx_bm = None

		h = h_bytes
		for layer in self.layers:
			if self.grad_ckpt and self.training:
				h = checkpoint(layer, h, mask, is_causal, ctx, ctx_mask, bm, ctx_bm, use_reentrant=False)
			else:
				h = layer(h, mask=mask, is_causal=is_causal, ctx=ctx, ctx_mask=ctx_mask, block_mask=bm, ctx_block_mask=ctx_bm)

		return self.lm_head(self.norm(h))

	def append_concepts(self, concepts: torch.Tensor, cross_kv: list[KVCache]) -> None:
		"""Project new concepts [B, K, d_core] once and append to each decoder layer's cross-KV cache."""
		for layer, ckv in zip(self.layers, cross_kv):
			layer.cross.append_kv(concepts, ckv)

	def forward_cached(
		self, h_bytes: torch.Tensor, self_kv: list[KVCache], cross_kv: list[KVCache] | None,
		pos_offset: int, ctx_mask: torch.Tensor | None = None, c_lang: torch.Tensor | None = None,
		rope_cross_kv: KVCache | None = None, avail: int | torch.Tensor | None = None,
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

		if self.mode == "direct":
			h = self.concept_gate(h_bytes, c_lang)
			for i, (layer, skv) in enumerate(zip(self.layers, self_kv)):
				h = layer.forward_cached(h, skv, pos_offset, window=window, mask=mask)
				if self.rope_cross is not None and i == self.rope_cross_layer:
					h = self.rope_cross.forward_cached(h, rope_cross_kv, avail, mask=ctx_mask)
				if self.multi_slot is not None and i == self.multi_slot_layer:
					h = self.multi_slot.attend_slots(h, slot_kv[0], slot_kv[1])
				if self.fast_mem is not None and not self.bypass_fast_mem and i == self.fast_mem_layer:
					if fast_mem_info[0] == "state":
						h = self.fast_mem.read_state(h, fast_mem_info[1])
					else:
						h = self.fast_mem.forward_cached_chunk(h, fast_mem_info[1], fast_mem_info[2], fast_mem_info[3])
			return self.lm_head(self.norm(h))

		h = h_bytes
		for layer, skv, ckv in zip(self.layers, self_kv, cross_kv):
			h = layer.forward_cached(
				h, skv, pos_offset, window=window, mask=mask,
				cross_cache=ckv, ctx_mask=ctx_mask
			)
		return self.lm_head(self.norm(h))
