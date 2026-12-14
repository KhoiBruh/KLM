"""Looped latent reasoning core with input injection."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, RMSNorm, RotaryEmbedding, chunk_causal_mask, sliding_causal_mask
from .stubs import ContextMemory, HaltingRouter, StaticMemory


class LoopedCore(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		d = cfg.d_core
		rope_max = cfg.max_seq_len + 1 if cfg.patcher == "entropy" else cfg.max_seq_len // cfg.patch_size + 1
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

	def _loop_step(self, h, h0, step_e, mask, use_static: bool):
		z = self.in_norm(h + self.beta * h0 + step_e)
		if use_static:
			z = self.static_memory(z)
		if self.context_memory is not None:
			z = self.context_memory(z)
		p = self.router(z) if self.router is not None else None
		h_new = self._block(z, mask)
		if p is not None:
			return h + p.unsqueeze(-1).to(h.dtype) * (h_new - h), p
		return h_new

	def forward(self, h0: torch.Tensor, return_aux: bool = False):
		h = h0
		mask = sliding_causal_mask(h0.shape[1], self.core_window, h0.device) if self.core_window > 0 else None
		ps = [] if self.router is not None else None
		hard_exit = (self.router is not None) and (not self.training) and (self.router.threshold > 0.0)
		active = torch.ones(h0.shape[:2], device=h0.device, dtype=torch.bool) if hard_exit else None

		for r in range(self.cfg.n_loops):
			use_static = self.static_memory is not None and r in self.static_read_loops
			step_e = self.step_emb.weight[r]
			if hard_exit:
				z = self.in_norm(h + self.beta * h0 + step_e)
				if use_static:
					z = self.static_memory(z)
				if self.context_memory is not None:
					z = self.context_memory(z)
				p = self.router(z)
				active = active & (p >= self.router.threshold)
				ps.append(active.float())
				h_new = self._block(z, mask)
				h = torch.where(active.unsqueeze(-1), h_new, h)
			else:
				if self.grad_ckpt and self.training:
					res = checkpoint(self._loop_step, h, h0, step_e, mask, use_static, use_reentrant=False)
				else:
					res = self._loop_step(h, h0, step_e, mask, use_static)
				if self.router is not None:
					h, p = res
					ps.append(p)
				else:
					h = res

		out = self.out_norm(h)
		aux = self.router.compute_aux_loss(ps) if self.router is not None else None
		if return_aux:
			return out, aux
		return out
