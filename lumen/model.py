"""LUMEN model and dense baseline, both mapping bytes [B,T] -> logits [B,T,256]."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .modules.common import Block, KVCache, RMSNorm, RotaryEmbedding, chunk_causal_mask
from .modules.core import CoreCache, LoopedCore
from .modules.decoder import ByteDecoder
from .modules.encoder import ByteEncoder
from .modules.patching import EntropyPatcher, EntropyPatcherCache, build_patcher


def _init_weights(module: nn.Module):
	for m in module.modules():
		if isinstance(m, nn.Linear) and m.weight.requires_grad:
			nn.init.normal_(m.weight, std=m.in_features ** -0.5)
		elif isinstance(m, nn.Embedding) and m.weight.requires_grad and m.weight.shape[0] == 256:
			nn.init.normal_(m.weight, std=m.weight.shape[1] ** -0.5)


class LumenCache:
	"""Incremental inference cache for LumenModel (encoder, core, decoder, patcher)."""

	def __init__(self, model: LumenModel):
		cfg = model.cfg
		self.enc_kv: list[KVCache] = [KVCache(cfg.max_seq_len) for _ in range(cfg.enc_layers)]
		self.core_cache: CoreCache = model.core.init_cache()
		self.dec_self_kv: list[KVCache] = [KVCache(cfg.max_seq_len) for _ in range(cfg.dec_layers)]
		self.dec_cross_kv: list[KVCache] = [KVCache(model.core.rope_max + 1) for _ in range(cfg.dec_layers)]
		self.ent_cache: EntropyPatcherCache | None = (
			model.patcher.init_cache() if isinstance(model.patcher, EntropyPatcher) else None
		)
		self.bos_initialized: bool = False
		self.byte_pos: int = 0
		self.cur_patch_id: int = 0
		self.patch_buf: list[torch.Tensor] = []

	def reset(self):
		for c in self.enc_kv:
			c.reset()
		self.core_cache.reset()
		for c in self.dec_self_kv:
			c.reset()
		for c in self.dec_cross_kv:
			c.reset()
		if self.ent_cache is not None:
			self.ent_cache.reset()
		self.bos_initialized = False
		self.byte_pos = 0
		self.cur_patch_id = 0
		self.patch_buf.clear()


class LumenModel(nn.Module):
	def __init__(self, cfg: ModelConfig):
		super().__init__()
		self.cfg = cfg
		self.patcher = build_patcher(cfg)
		self.encoder = ByteEncoder(cfg)
		self.core = LoopedCore(cfg)
		self.decoder = ByteDecoder(cfg)
		_init_weights(self)
		nn.init.normal_(self.core.step_emb.weight, std=self.core.step_emb.weight.shape[1] ** -0.5)
		if cfg.tie_embeddings:
			self.decoder.lm_head.weight = self.encoder.embed.weight

	def set_grad_ckpt(self, on: bool):
		self.encoder.grad_ckpt = on
		self.core.grad_ckpt = on
		self.decoder.grad_ckpt = on

	def forward(self, x: torch.Tensor, return_aux: bool = False):
		"""x [B,T] -> logits [B,T,256] (logits[:, t] predicts x[:, t+1])."""
		patch_ids = self.patcher.patch_ids(x)
		h_bytes, h0 = self.encoder(x, self.patcher, patch_ids=patch_ids)
		if return_aux:
			h, aux = self.core(h0, return_aux=True)
			return self.decoder(h_bytes, h, patch_ids), aux
		h = self.core(h0)
		return self.decoder(h_bytes, h, patch_ids)

	def init_cache(self) -> LumenCache:
		return LumenCache(self)

	def _close_buffered_patch(self, cache: LumenCache) -> torch.Tensor:
		patch_h = cache.patch_buf[0] if len(cache.patch_buf) == 1 else torch.cat(cache.patch_buf, dim=1)
		cache.patch_buf.clear()
		return self.encoder.pool_patch(patch_h)

	def forward_cached(self, x: torch.Tensor, cache: LumenCache) -> torch.Tensor:
		"""Incremental forward: x [B, L] -> logits [B, L, 256], updating cache in place."""
		B, L = x.shape
		pos = cache.byte_pos
		h_bytes = self.encoder.forward_bytes_cached(x, cache.enc_kv, pos)

		if not cache.bos_initialized:
			bos = self.decoder.bos.expand(B, -1, -1).to(h_bytes.dtype)
			self.decoder.append_concepts(bos, cache.dec_cross_kv)
			cache.bos_initialized = True

		ctx_mask = None
		if cache.ent_cache is None:
			P = self.cfg.patch_size
			if L == 1:
				pid = pos // P
				if pid > cache.cur_patch_id:
					h0 = self._close_buffered_patch(cache)
					c = self.core.forward_cached(h0, cache.core_cache)
					self.decoder.append_concepts(c, cache.dec_cross_kv)
					cache.cur_patch_id = pid
				cache.patch_buf.append(h_bytes)
			else:
				p_start = pos // P
				p_end = (pos + L - 1) // P
				completed_h0s: list[torch.Tensor] = []

				if p_start > cache.cur_patch_id:
					completed_h0s.append(self._close_buffered_patch(cache))
					cache.cur_patch_id = p_start

				if p_end == cache.cur_patch_id:
					cache.patch_buf.append(h_bytes)
				else:
					if cache.patch_buf:
						first_end = (cache.cur_patch_id + 1) * P - pos
						patch_h = torch.cat(cache.patch_buf + [h_bytes[:, :first_end]], dim=1)
						cache.patch_buf.clear()
						completed_h0s.append(self.encoder.pool_patch(patch_h))
						cache.cur_patch_id += 1
						rem_start = first_end
					else:
						rem_start = 0

					n_full = p_end - cache.cur_patch_id
					if n_full > 0:
						full_end = rem_start + n_full * P
						completed_h0s.append(self.encoder.pool_fixed_patches(h_bytes[:, rem_start:full_end], P))
						cache.cur_patch_id = p_end
						rem_start = full_end

					cache.patch_buf = [h_bytes[:, rem_start:]]

				if completed_h0s:
					h0_new = completed_h0s[0] if len(completed_h0s) == 1 else torch.cat(completed_h0s, dim=1)
					c_new = self.core.forward_cached(h0_new, cache.core_cache)
					self.decoder.append_concepts(c_new, cache.dec_cross_kv)

				if cache.cur_patch_id > 0:
					c_ctx = cache.cur_patch_id + 1
					pids_t = torch.arange(pos, pos + L, device=x.device) // P
					ctx_mask = torch.arange(c_ctx, device=x.device)[None, :] <= pids_t[:, None]
		else:
			pid_list = self.patcher.patch_ids_cached(x, cache.ent_cache)
			if L == 1:
				pid = pid_list[0]
				if pid > cache.cur_patch_id:
					h0 = self._close_buffered_patch(cache)
					c = self.core.forward_cached(h0, cache.core_cache)
					self.decoder.append_concepts(c, cache.dec_cross_kv)
					cache.cur_patch_id = pid
				cache.patch_buf.append(h_bytes)
			else:
				p_start, p_end = pid_list[0], pid_list[-1]
				completed_h0s = []

				if p_start > cache.cur_patch_id:
					completed_h0s.append(self._close_buffered_patch(cache))
					cache.cur_patch_id = p_start

				if p_end == cache.cur_patch_id:
					cache.patch_buf.append(h_bytes)
				else:
					split_last = L - 1
					while split_last > 0 and pid_list[split_last - 1] == p_end:
						split_last -= 1

					if cache.patch_buf:
						first_end = 0
						while first_end < split_last and pid_list[first_end] == cache.cur_patch_id:
							first_end += 1
						patch_h = torch.cat(cache.patch_buf + [h_bytes[:, :first_end]], dim=1)
						cache.patch_buf.clear()
						completed_h0s.append(self.encoder.pool_patch(patch_h))
						cache.cur_patch_id += 1
						rem_start = first_end
					else:
						rem_start = 0

					n_mid = p_end - cache.cur_patch_id
					if n_mid > 0:
						rel_pids = torch.tensor(
							[p - cache.cur_patch_id for p in pid_list[rem_start:split_last]],
							device=x.device, dtype=torch.long
						).unsqueeze(0)
						completed_h0s.append(
							self.encoder.pool_variable_patches(h_bytes[:, rem_start:split_last], rel_pids, n_mid)
						)
						cache.cur_patch_id = p_end

					cache.patch_buf = [h_bytes[:, split_last:]]

				if completed_h0s:
					h0_new = completed_h0s[0] if len(completed_h0s) == 1 else torch.cat(completed_h0s, dim=1)
					c_new = self.core.forward_cached(h0_new, cache.core_cache)
					self.decoder.append_concepts(c_new, cache.dec_cross_kv)

				if cache.cur_patch_id > 0:
					c_ctx = cache.cur_patch_id + 1
					pids_t = torch.tensor(pid_list, device=x.device, dtype=torch.long)
					ctx_mask = torch.arange(c_ctx, device=x.device)[None, :] <= pids_t[:, None]

		logits = self.decoder.forward_cached(h_bytes, cache.dec_self_kv, cache.dec_cross_kv, pos, ctx_mask=ctx_mask)
		cache.byte_pos = pos + L
		return logits


class BaselineCache:
	"""Incremental KV-cache for BaselineModel."""

	def __init__(self, model: BaselineModel):
		cfg = model.cfg
		self.kv: list[KVCache] = [KVCache(cfg.max_seq_len) for _ in range(cfg.n_layers)]
		self.byte_pos: int = 0

	def reset(self):
		for c in self.kv:
			c.reset()
		self.byte_pos = 0


class BaselineModel(nn.Module):
	"""Dense causal byte-level Transformer."""

	def __init__(self, cfg: ModelConfig):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_model
		self.embed = nn.Embedding(cfg.vocab_size, d)
		rope = RotaryEmbedding(d // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
		self.layers = nn.ModuleList(
			Block(d, cfg.n_heads, rope, cfg.ffn_mult, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.n_layers)
		)
		self.norm = RMSNorm(d)
		self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
		self.grad_ckpt = False
		_init_weights(self)

	def set_grad_ckpt(self, on: bool):
		self.grad_ckpt = on

	def forward(self, x):
		h = self.embed(x.long())
		for layer in self.layers:
			if self.grad_ckpt and self.training:
				h = torch.utils.checkpoint.checkpoint(layer, h, None, True, use_reentrant=False)
			else:
				h = layer(h, is_causal=True)

		return self.lm_head(self.norm(h))

	def init_cache(self) -> BaselineCache:
		return BaselineCache(self)

	def forward_cached(self, x: torch.Tensor, cache: BaselineCache) -> torch.Tensor:
		"""Incremental forward: x [B, L] -> logits [B, L, 256], updating cache in place."""
		_, L = x.shape
		pos = cache.byte_pos
		mask = chunk_causal_mask(L, pos + L, pos, 0, 0, x.device) if (L > 1 and pos > 0) else None
		h = self.embed(x.long())
		for layer, kv in zip(self.layers, cache.kv):
			h = layer.forward_cached(h, kv, pos, window=0, mask=mask)
		cache.byte_pos = pos + L
		return self.lm_head(self.norm(h))


def build_model(cfg: ModelConfig) -> nn.Module:
	if cfg.model_type == "lumen":
		return LumenModel(cfg)
	if cfg.model_type == "baseline":
		return BaselineModel(cfg)

	raise ValueError(f"unknown model_type {cfg.model_type}")


def lm_loss(logits, targets, z_loss: float = 0.0):
	"""Returns (total_loss, ce_nats). BPB = ce / ln 2."""
	logits = logits.float()
	ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1).long())
	total = ce
	if z_loss:
		total = total + z_loss * torch.logsumexp(logits, -1).pow(2).mean()

	return total, ce


def bpb(ce_nats: float) -> float:
	return ce_nats / math.log(2)


def count_params(model: nn.Module) -> int:
	return sum(p.numel() for p in model.parameters() if p.requires_grad)


def flops_per_byte(model: nn.Module) -> float:
	"""Approximate training FLOPs per byte (6 * effective params, loops counted R times).

	Ignores attention-score FLOPs; good enough for matched-compute comparison.
	"""
	cfg = model.cfg
	if isinstance(model, LumenModel):
		enc = count_params(model.encoder)
		dec = count_params(model.decoder)
		core = count_params(model.core) * cfg.n_loops / cfg.patch_size
		return 6 * (enc + dec + core)

	return 6 * count_params(model)
