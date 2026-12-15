"""Looped latent reasoning core with input injection."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, KVCache, RMSNorm, RotaryEmbedding, chunk_causal_mask, sliding_causal_mask
from .stubs import ContextMemory, HaltingRouter, StaticMemory


class CoreCache:
	"""Incremental inference cache for LoopedCore (per-loop KV + ContextMemory states)."""

	def __init__(self, n_loops: int, n_layers: int, capacity: int):
		self.kv: list[list[KVCache]] = [
			[KVCache(capacity) for _ in range(n_layers)]
			for _ in range(n_loops)
		]
		self.concept_pos: int = 0
		self.ctx_states: list[torch.Tensor | None] = [None] * n_loops
		self.ctx_bufs: list[torch.Tensor | None] = [None] * n_loops

	def reset(self):
		self.concept_pos = 0
		for loop_kv in self.kv:
			for c in loop_kv:
				c.reset()
		for r in range(len(self.ctx_states)):
			self.ctx_states[r] = None


class LoopedCore(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_core
		rope_max = cfg.max_seq_len + 1 if cfg.patcher == "entropy" else cfg.max_seq_len // cfg.patch_size + 1
		self.rope_max = rope_max
		rope = RotaryEmbedding(
			d // cfg.n_heads_core,
			rope_max,
			cfg.rope_base
		)
		self.layers = nn.ModuleList(
			Block(d, cfg.n_heads_core, rope, cfg.ffn_mult, qk_norm=cfg.use_qk_norm)
			for _ in range(cfg.core_layers)
		)
		self.step_emb = nn.Embedding(cfg.n_loops, d)
		nn.init.normal_(self.step_emb.weight, std=d ** -0.5)
		self.beta = nn.Parameter(torch.tensor(cfg.beta_init))
		self.in_norm = RMSNorm(d)
		self.out_norm = RMSNorm(d)
		self.static_memory = StaticMemory(cfg) if cfg.use_static_memory else None
		self.context_memory = ContextMemory(cfg) if cfg.use_context_memory else None
		self.router = HaltingRouter(cfg) if cfg.use_router else None
		self.static_read_loops = {cfg.n_loops // 2}
		self.cm_loops = None if cfg.context_all_loops else {0}
		self.residual_loop = cfg.core_residual_loop
		self.monotonic_router = (cfg.router_mode == "monotonic")
		self.core_window = cfg.core_window
		self.grad_ckpt = False

	def _block(self, z, mask=None):
		for layer in self.layers:
			z = layer(z, mask=mask, is_causal=(mask is None))
		return z

	def _block_chunk(self, z, pos_offset: int, mask, *flat_kv):
		n = len(self.layers)
		out_kv = []
		for i, layer in enumerate(self.layers):
			kv = (flat_kv[2 * i], flat_kv[2 * i + 1]) if flat_kv else None
			z, (k, v) = layer(
				z, mask=mask, is_causal=(mask is None),
				kv_cache=kv, pos_offset=pos_offset, return_kv=True
			)
			if self.core_window > 0 and k.shape[2] > self.core_window:
				k = k[:, :, -self.core_window:]
				v = v[:, :, -self.core_window:]
			out_kv.extend((k, v))
		return (z, *out_kv)

	@torch.compiler.disable
	def _forward_chunked(self, h0: torch.Tensor) -> torch.Tensor:
		B, C, _ = h0.shape
		Lc = self.context_memory.chunk_size
		state = self.context_memory.init_state(B, h0.device, h0.dtype)
		kv_caches: list[tuple[torch.Tensor, ...]] = [() for _ in range(self.cfg.n_loops)]
		chunk_outs = []

		for start in range(0, C, Lc):
			end = min(start + Lc, C)
			h0_c = h0[:, start:end]
			h = h0_c
			q_len = end - start

			for r in range(self.cfg.n_loops):
				z = self.in_norm(h + self.beta * h0_c + self.step_emb.weight[r])
				if self.static_memory is not None and r in self.static_read_loops:
					z = self.static_memory(z)
				z = self.context_memory.read(z, state)

				prev_kv = kv_caches[r]
				prev_len = prev_kv[0].shape[2] if prev_kv else 0
				kv_len = prev_len + q_len
				kv_offset = start - prev_len
				if prev_len == 0 and self.core_window == 0:
					mask = None
				else:
					mask = chunk_causal_mask(q_len, kv_len, start, kv_offset, self.core_window, h0.device)

				if self.grad_ckpt and self.training:
					res = checkpoint(self._block_chunk, z, start, mask, *prev_kv, use_reentrant=False)
				else:
					res = self._block_chunk(z, start, mask, *prev_kv)
				h, kv_caches[r] = res[0], res[1:]

			chunk_outs.append(h)
			if end < C:
				state = self.context_memory.write(h, state)

		return self.out_norm(torch.cat(chunk_outs, dim=1))

	def _loop_step(
		self, h, h0, step_e, mask, use_static: bool, use_ctx: bool,
		surv: torch.Tensor | None, is_first_mono: bool
	):
		z = self.in_norm(h + self.beta * h0 + step_e)
		if use_static:
			z = self.static_memory(z)
		if use_ctx:
			z = self.context_memory(z)
		h_blk = self._block(z, mask)
		delta = (h_blk - z) if self.residual_loop else (h_blk - h)
		if self.router is not None:
			if is_first_mono:
				w = surv
			else:
				p = self.router(z)
				w = (surv * p) if self.monotonic_router else p
			return h + w.unsqueeze(-1).to(h.dtype) * delta, w
		return h + delta

	def forward(self, h0: torch.Tensor, return_aux: bool = False):
		h = h0
		mask = (
			sliding_causal_mask(h0.shape[1], self.core_window, h0.device)
			if (self.core_window > 0 and h0.shape[1] > self.core_window) else None
		)
		ps = [] if self.router is not None else None
		hard_exit = (self.router is not None) and (not self.training) and (self.router.threshold > 0.0)
		active = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.bool) if hard_exit else None
		surv = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.float32) if (self.router is not None and not hard_exit) else None

		for r in range(self.cfg.n_loops):
			use_static = self.static_memory is not None and r in self.static_read_loops
			use_ctx = self.context_memory is not None and (self.cm_loops is None or r in self.cm_loops)
			is_first_mono = self.monotonic_router and (r == 0)
			step_e = self.step_emb.weight[r]
			if hard_exit:
				z = self.in_norm(h + self.beta * h0 + step_e)
				if use_static:
					z = self.static_memory(z)
				if use_ctx:
					z = self.context_memory(z)
				if not is_first_mono:
					p = self.router(z)
					active = active & (p >= self.router.threshold)
				ps.append(active.float())
				h_blk = self._block(z, mask)
				delta = (h_blk - z) if self.residual_loop else (h_blk - h)
				h = torch.where(active.unsqueeze(-1), h + delta, h)
			else:
				if self.grad_ckpt and self.training:
					res = checkpoint(
						self._loop_step, h, h0, step_e, mask, use_static, use_ctx, surv, is_first_mono,
						use_reentrant=False
					)
				else:
					res = self._loop_step(h, h0, step_e, mask, use_static, use_ctx, surv, is_first_mono)
				if self.router is not None:
					h, w = res
					if self.monotonic_router:
						surv = w
					ps.append(w)
				else:
					h = res

		out = self.out_norm(h)
		aux = self.router.compute_aux_loss(ps) if self.router is not None else None
		if return_aux:
			return out, aux
		return out

	def init_cache(self) -> CoreCache:
		return CoreCache(self.cfg.n_loops, len(self.layers), self.rope_max)

	def _context_memory_cached(self, z: torch.Tensor, r: int, cache: CoreCache) -> torch.Tensor:
		cm = self.context_memory
		B, K, D = z.shape
		state = cache.ctx_states[r]
		if state is None or state.shape[0] != B or state.device != z.device:
			state = cm.init_state(B, z.device)
			cache.ctx_states[r] = state
		if cm.intra_chunk:
			out, new_state = cm.forward_with_state(z, state)
			cache.ctx_states[r] = new_state
			return out

		Lc = cm.chunk_size
		buf = cache.ctx_bufs[r]
		if buf is None or buf.shape[0] != B or buf.dtype != z.dtype or buf.device != z.device:
			buf = torch.empty((B, Lc, D), device=z.device, dtype=z.dtype)
			cache.ctx_bufs[r] = buf

		buf_len = cache.concept_pos % Lc
		if K == 1:
			out = cm.read(z, state)
			buf[:, buf_len : buf_len + 1] = z
			if buf_len + 1 == Lc:
				cache.ctx_states[r] = cm.write(buf, state)
			return out

		outs = []
		offset = 0
		while offset < K:
			take = min(Lc - buf_len, K - offset)
			z_slice = z[:, offset : offset + take]
			outs.append(cm.read(z_slice, state))
			buf[:, buf_len : buf_len + take] = z_slice
			buf_len += take
			offset += take
			if buf_len == Lc:
				state = cm.write(buf, state)
				buf_len = 0
		cache.ctx_states[r] = state
		return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

	def _block_cached(
		self, z: torch.Tensor, loop_kv: list[KVCache], pos_offset: int,
		window: int, mask: torch.Tensor | None
	) -> torch.Tensor:
		for layer, kv in zip(self.layers, loop_kv):
			z = layer.forward_cached(z, kv, pos_offset, window=window, mask=mask)
		return z

	def forward_cached(self, h0: torch.Tensor, cache: CoreCache) -> torch.Tensor:
		"""Incremental reasoning core: h0 [B, K, d_core] -> concepts [B, K, d_core]."""
		_, K, _ = h0.shape
		pos = cache.concept_pos
		window = self.core_window
		mask = None
		if K > 1 and (pos > 0 or (window > 0 and K > window)):
			kv_start = max(0, pos - window + 1) if window > 0 else 0
			mask = chunk_causal_mask(K, pos + K - kv_start, pos, kv_start, window, h0.device)

		h = h0
		hard_exit = (self.router is not None) and (not self.training) and (self.router.threshold > 0.0)
		active = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.bool) if hard_exit else None
		surv = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.float32) if (self.router is not None and not hard_exit) else None

		for r in range(self.cfg.n_loops):
			use_static = self.static_memory is not None and r in self.static_read_loops
			use_ctx = self.context_memory is not None and (self.cm_loops is None or r in self.cm_loops)
			is_first_mono = self.monotonic_router and (r == 0)
			z = self.in_norm(h + self.beta * h0 + self.step_emb.weight[r])
			if use_static:
				z = self.static_memory(z)
			if use_ctx:
				z = self._context_memory_cached(z, r, cache)

			h_blk = self._block_cached(z, cache.kv[r], pos, window, mask)
			delta = (h_blk - z) if self.residual_loop else (h_blk - h)
			if hard_exit:
				if not is_first_mono:
					p = self.router(z)
					active = active & (p >= self.router.threshold)
				h = torch.where(active.unsqueeze(-1), h + delta, h)
			elif self.router is not None:
				if is_first_mono:
					w = surv
				else:
					p = self.router(z)
					w = (surv * p) if self.monotonic_router else p
					if self.monotonic_router:
						surv = w
				h = h + w.unsqueeze(-1).to(h.dtype) * delta
			else:
				h = h + delta

		cache.concept_pos = pos + K
		return self.out_norm(h)
