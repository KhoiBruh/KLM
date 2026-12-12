"""Shared building blocks: RMSNorm, SwiGLU, RoPE, attention, gated residual."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
	def __init__(self, dim: int, eps: float = 1e-6):
		super().__init__()
		self.eps = eps
		self.weight = nn.Parameter(torch.ones(dim))

	def forward(self, x):
		return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(nn.Module):
	def __init__(self, dim: int, mult: float = 8 / 3):
		super().__init__()
		hidden = int(dim * mult)
		hidden = (hidden + 63) // 64 * 64
		self.w_in = nn.Linear(dim, 2 * hidden, bias=False)
		self.w_out = nn.Linear(hidden, dim, bias=False)

	def forward(self, x):
		a, b = self.w_in(x).chunk(2, dim=-1)
		return self.w_out(F.silu(a) * b)


class RotaryEmbedding(nn.Module):
	def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
		super().__init__()
		inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
		t = torch.arange(max_len).float()
		freqs = torch.outer(t, inv)
		self.register_buffer("cos", freqs.cos(), persistent=False)
		self.register_buffer("sin", freqs.sin(), persistent=False)

	def forward(self, x):  # x: [B, H, L, Dh]
		L = x.shape[-2]
		if L > self.cos.shape[0]:
			raise ValueError(f"sequence length {L} > rope max_len {self.cos.shape[0]}")

		cos = self.cos[:L].to(x.dtype)
		sin = self.sin[:L].to(x.dtype)
		x1, x2 = x[..., ::2], x[..., 1::2]
		out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
		return out.flatten(-2)


class Attention(nn.Module):
	"""Multi-head attention (self or cross) built on SDPA."""

	def __init__(
		self, dim: int, n_heads: int, ctx_dim: int | None = None,
		rope: RotaryEmbedding | None = None, qk_norm: bool = False
	):
		super().__init__()
		assert dim % n_heads == 0
		self.n_heads = n_heads
		self.head_dim = dim // n_heads
		ctx_dim = ctx_dim or dim
		self.q = nn.Linear(dim, dim, bias=False)
		self.kv = nn.Linear(ctx_dim, 2 * dim, bias=False)
		self.o = nn.Linear(dim, dim, bias=False)
		self.rope = rope
		self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

	def _split(self, x):
		B, L, _ = x.shape
		return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

	def forward(self, x, ctx=None, mask=None, is_causal=False):
		ctx = x if ctx is None else ctx
		q = self._split(self.q(x))
		k, v = self.kv(ctx).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.q_norm is not None:
			q, k = self.q_norm(q), self.k_norm(k)
		if self.rope is not None:
			q, k = self.rope(q), self.rope(k)

		y = F.scaled_dot_product_attention(
			q, k, v, attn_mask=mask,
			is_causal=is_causal and mask is None
		)
		B, H, L, Dh = y.shape
		return self.o(y.transpose(1, 2).reshape(B, L, H * Dh))


class Block(nn.Module):
	"""Pre-norm transformer block with optional cross-attention."""

	def __init__(
		self,
		dim: int,
		n_heads: int,
		rope=None,
		ffn_mult: float = 8 / 3,
		cross_dim: int | None = None,
		qk_norm: bool = False
	):
		super().__init__()
		self.norm1 = RMSNorm(dim)
		self.attn = Attention(dim, n_heads, rope=rope, qk_norm=qk_norm)
		self.cross = None
		if cross_dim is not None:
			self.norm_c = RMSNorm(dim)
			self.cross = Attention(dim, n_heads, cross_dim, qk_norm=qk_norm)

		self.norm2 = RMSNorm(dim)
		self.ffn = SwiGLU(dim, ffn_mult)

	def forward(self, x, mask=None, is_causal=False, ctx=None, ctx_mask=None):
		x = x + self.attn(self.norm1(x), mask=mask, is_causal=is_causal)
		if self.cross is not None:
			x = x + self.cross(self.norm_c(x), ctx=ctx, mask=ctx_mask)

		return x + self.ffn(self.norm2(x))


class GatedResidual(nn.Module):
	"""h + g * RMSNorm(update), scalar-per-channel gate initialized small."""

	def __init__(self, dim: int, init: float = 0.1):
		super().__init__()
		self.norm = RMSNorm(dim)
		self.gate = nn.Parameter(torch.full((dim,), init))

	def forward(self, h, update):
		return h + self.gate * self.norm(update)


_mask_cache = {}


def sliding_causal_mask(L: int, window: int, device) -> torch.Tensor:
	"""Boolean mask [L, L]: True = may attend. Cached (bounded) — training reuses one shape per step."""
	key = (L, window, str(device))
	m = _mask_cache.get(key)
	if m is None:
		i = torch.arange(L, device=device)
		d = i[:, None] - i[None, :]
		m = (d >= 0) & (d < window)
		if len(_mask_cache) >= 16:
			_mask_cache.clear()
		_mask_cache[key] = m
	return m
