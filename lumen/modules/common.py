"""Shared building blocks: RMSNorm, SwiGLU, RoPE, attention, gated residual."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

_compiled_flex_fn = None


def _run_flex_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask) -> torch.Tensor:
	"""Run fused Triton FlexAttention both inside torch.compile and in eager CUDA prefill/eval."""
	if torch.compiler.is_compiling():
		return flex_attention(q, k, v, block_mask=block_mask)
	global _compiled_flex_fn
	if _compiled_flex_fn is None:
		_compiled_flex_fn = torch.compile(flex_attention)
	return _compiled_flex_fn(q, k, v, block_mask=block_mask)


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

	def forward(self, x, offset: int = 0):  # x: [B, H, L, Dh]
		L = x.shape[-2]
		if offset + L > self.cos.shape[0]:
			raise ValueError(f"sequence length {offset + L} > rope max_len {self.cos.shape[0]}")

		cos = self.cos[offset : offset + L].to(x.dtype)
		sin = self.sin[offset : offset + L].to(x.dtype)
		x1, x2 = x[..., ::2], x[..., 1::2]
		out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
		return out.flatten(-2)


class KVCache:
	"""Pre-allocated [B, H, capacity, Dh] KV buffer with zero-copy slicing."""

	def __init__(self, capacity: int):
		self.capacity = capacity
		self.k: torch.Tensor | None = None
		self.v: torch.Tensor | None = None
		self.length: int = 0

	def reset(self):
		self.length = 0

	def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		B, H, L, Dh = k.shape
		end = self.length + L
		if end > self.capacity:
			raise ValueError(f"KVCache overflow: {end} > capacity {self.capacity}")
		if self.k is None or self.k.shape[0] != B or self.k.dtype != k.dtype or self.k.device != k.device:
			self.k = torch.empty((B, H, self.capacity, Dh), device=k.device, dtype=k.dtype)
			self.v = torch.empty((B, H, self.capacity, Dh), device=v.device, dtype=v.dtype)
		self.k[:, :, self.length:end] = k
		self.v[:, :, self.length:end] = v
		self.length = end
		return self.k[:, :, :end], self.v[:, :, :end]

	def view(self, start: int = 0, end: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
		end = self.length if end is None else end
		return self.k[:, :, start:end], self.v[:, :, start:end]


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

	def forward(
		self, x, ctx=None, mask=None, is_causal=False, block_mask=None,
		kv_cache=None, pos_offset: int = 0, return_kv: bool = False
	):
		ctx = x if ctx is None else ctx
		q = self._split(self.q(x))
		k, v = self.kv(ctx).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.q_norm is not None:
			q, k = self.q_norm(q), self.k_norm(k)
		if self.rope is not None:
			q = self.rope(q, offset=pos_offset)
			k = self.rope(k, offset=pos_offset)

		if kv_cache is not None:
			k_prev, v_prev = kv_cache
			k = torch.cat((k_prev, k), dim=2)
			v = torch.cat((v_prev, v), dim=2)

		if block_mask is not None and q.is_cuda and q.shape[-1] in (16, 32, 64, 128):
			y = _run_flex_attention(q, k, v, block_mask)
		else:
			y = F.scaled_dot_product_attention(
				q, k, v, attn_mask=mask,
				is_causal=is_causal and mask is None
			)
		B, H, L, Dh = y.shape
		out = self.o(y.transpose(1, 2).reshape(B, L, H * Dh))
		if return_kv:
			return out, (k, v)
		return out

	def forward_cached(
		self, x: torch.Tensor, cache: KVCache, pos_offset: int,
		window: int = 0, mask: torch.Tensor | None = None
	) -> torch.Tensor:
		B, L, _ = x.shape
		q = self._split(self.q(x))
		k, v = self.kv(x).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.q_norm is not None:
			q, k = self.q_norm(q), self.k_norm(k)
		if self.rope is not None:
			q = self.rope(q, offset=pos_offset)
			k = self.rope(k, offset=pos_offset)

		cache.update(k, v)
		end = cache.length
		kv_start = max(0, pos_offset - window + 1) if window > 0 else 0
		k_view, v_view = cache.view(kv_start, end)

		if mask is not None:
			is_causal = False
		elif L == 1:
			is_causal = False
		elif pos_offset == 0 and (window == 0 or L <= window):
			is_causal = True
		else:
			mask = chunk_causal_mask(L, end - kv_start, pos_offset, kv_start, window, x.device)
			is_causal = False

		y = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=mask, is_causal=is_causal)
		return self.o(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))

	def append_kv(self, ctx: torch.Tensor, cache: KVCache) -> None:
		k, v = self.kv(ctx).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.k_norm is not None:
			k = self.k_norm(k)
		cache.update(k, v)

	def forward_cross_cached(
		self, x: torch.Tensor, cache: KVCache, mask: torch.Tensor | None = None
	) -> torch.Tensor:
		B, L, _ = x.shape
		q = self._split(self.q(x))
		if self.q_norm is not None:
			q = self.q_norm(q)
		k_view, v_view = cache.view()
		y = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=mask, is_causal=False)
		return self.o(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))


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

	def forward(
		self, x, mask=None, is_causal=False, ctx=None, ctx_mask=None, block_mask=None, ctx_block_mask=None,
		kv_cache=None, pos_offset: int = 0, return_kv: bool = False
	):
		if return_kv:
			attn_out, new_kv = self.attn(
				self.norm1(x), mask=mask, is_causal=is_causal, block_mask=block_mask,
				kv_cache=kv_cache, pos_offset=pos_offset, return_kv=True
			)
			x = x + attn_out
		else:
			x = x + self.attn(self.norm1(x), mask=mask, is_causal=is_causal, block_mask=block_mask)
		if self.cross is not None:
			x = x + self.cross(self.norm_c(x), ctx=ctx, mask=ctx_mask, block_mask=ctx_block_mask)

		x = x + self.ffn(self.norm2(x))
		if return_kv:
			return x, new_kv
		return x

	def forward_cached(
		self, x: torch.Tensor, self_cache: KVCache, pos_offset: int,
		window: int = 0, mask: torch.Tensor | None = None,
		cross_cache: KVCache | None = None, ctx_mask: torch.Tensor | None = None
	) -> torch.Tensor:
		x = x + self.attn.forward_cached(self.norm1(x), self_cache, pos_offset, window=window, mask=mask)
		if self.cross is not None:
			x = x + self.cross.forward_cross_cached(self.norm_c(x), cross_cache, mask=ctx_mask)
		return x + self.ffn(self.norm2(x))


class GatedResidual(nn.Module):
	"""h + g * RMSNorm(update), scalar-per-channel gate initialized small."""

	def __init__(self, dim: int, init: float = 0.1):
		super().__init__()
		self.norm = RMSNorm(dim)
		self.gate = nn.Parameter(torch.full((dim,), init))

	def forward(self, h, update):
		return h + self.gate * self.norm(update)


def apply_rope_indexed(x: torch.Tensor, rope: RotaryEmbedding, pos: torch.Tensor) -> torch.Tensor:
	"""Apply RoPE to x [B, H, L, Dh] at arbitrary integer positions pos ([L] or [B, L])."""
	cos = rope.cos[pos].to(x.dtype)
	sin = rope.sin[pos].to(x.dtype)
	if pos.ndim == 1:
		cos = cos[None, None, :, :]
		sin = sin[None, None, :, :]
	else:
		cos = cos[:, None, :, :]
		sin = sin[:, None, :, :]
	x1, x2 = x[..., ::2], x[..., 1::2]
	return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class ConceptRoPECrossAttn(nn.Module):
	"""Cross-attention from bytes (pos=avail[t]) to concepts (pos=c) with relative concept-distance RoPE."""

	def __init__(
		self, dim: int, n_heads: int, ctx_dim: int, max_concepts: int,
		rope_base: float = 10000.0, qk_norm: bool = True, gate_init: float = 0.5
	):
		super().__init__()
		assert dim % n_heads == 0
		self.n_heads = n_heads
		self.head_dim = dim // n_heads
		self.norm_q = RMSNorm(dim)
		self.norm_kv = RMSNorm(ctx_dim)
		self.q = nn.Linear(dim, dim, bias=False)
		self.kv = nn.Linear(ctx_dim, 2 * dim, bias=False)
		self.o = nn.Linear(dim, dim, bias=False)
		self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.rope = RotaryEmbedding(self.head_dim, max_concepts, rope_base)
		self.gate = nn.Parameter(torch.full((dim,), gate_init))

	def _split(self, x: torch.Tensor) -> torch.Tensor:
		B, L, _ = x.shape
		return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

	def forward(self, h: torch.Tensor, ctx: torch.Tensor, avail: torch.Tensor, ctx_block_mask=None) -> torch.Tensor:
		B, T, _ = h.shape
		C = ctx.shape[1]
		q = self._split(self.q(self.norm_q(h)))
		k, v = self.kv(self.norm_kv(ctx)).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.q_norm is not None:
			q, k = self.q_norm(q), self.k_norm(k)

		q = apply_rope_indexed(q, self.rope, avail)
		k = self.rope(k, offset=0)

		if ctx_block_mask is not None and q.is_cuda and q.shape[-1] in (16, 32, 64, 128):
			y = _run_flex_attention(q, k, v, ctx_block_mask)
		else:
			if avail.ndim == 1:
				ctx_mask = torch.arange(C, device=ctx.device)[None, :] <= avail[:, None]
			else:
				ctx_mask = (torch.arange(C, device=ctx.device)[None, None, :] <= avail[:, :, None]).unsqueeze(1)
			y = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask, is_causal=False)
		out = self.o(y.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))
		return h + self.gate * out

	def append_kv(self, concepts: torch.Tensor, cache: KVCache, concept_offset: int) -> None:
		k, v = self.kv(self.norm_kv(concepts)).chunk(2, dim=-1)
		k, v = self._split(k), self._split(v)
		if self.k_norm is not None:
			k = self.k_norm(k)
		k = self.rope(k, offset=concept_offset)
		cache.update(k, v)

	def forward_cached(
		self, h: torch.Tensor, cache: KVCache, avail: int | torch.Tensor, mask: torch.Tensor | None = None
	) -> torch.Tensor:
		B, L, _ = h.shape
		q = self._split(self.q(self.norm_q(h)))
		if self.q_norm is not None:
			q = self.q_norm(q)
		if isinstance(avail, int):
			q = self.rope(q, offset=avail)
		else:
			q = apply_rope_indexed(q, self.rope, avail)
		k_view, v_view = cache.view()
		y = F.scaled_dot_product_attention(q, k_view, v_view, attn_mask=mask, is_causal=False)
		out = self.o(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))
		return h + self.gate * out


class MultiSlotLocalCross(nn.Module):
	"""O(T*K), O(1)-VRAM local concept unpacker: expands each concept into K slots; each byte attends to its K slots.

	Projects concepts ONCE at concept resolution [B, C_ctx, d_core] -> K (k, v) slots (4x fewer matmuls than byte-level),
	then gathers by avail[t] so each byte inside a patch selectively unpacks its own slot with ZERO cross-KV-cache growth.
	"""

	def __init__(
		self, dim: int, n_heads: int, ctx_dim: int, n_slots: int = 4,
		qk_norm: bool = True, gate_init: float = 0.5
	):
		super().__init__()
		assert dim % n_heads == 0
		self.n_heads = n_heads
		self.head_dim = dim // n_heads
		self.n_slots = n_slots
		self.norm_q = RMSNorm(dim)
		self.norm_c = RMSNorm(ctx_dim)
		self.q = nn.Linear(dim, dim, bias=False)
		self.kv_proj = nn.Linear(ctx_dim, 2 * n_slots * dim, bias=False)
		self.o = nn.Linear(dim, dim, bias=False)
		self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
		self.gate = nn.Parameter(torch.full((dim,), gate_init))

	def project_slots(self, concepts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		"""concepts [B, C, d_core] -> (k_slots, v_slots) each [B, C, K, H, Dh]."""
		B, C, _ = concepts.shape
		D = self.n_heads * self.head_dim
		kv = self.kv_proj(self.norm_c(concepts)).view(B, C, 2, self.n_slots, self.n_heads, self.head_dim)
		k, v = kv[:, :, 0], kv[:, :, 1]
		if self.k_norm is not None:
			k = self.k_norm(k)
		return k, v

	def attend_slots(self, h: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
		"""h [B, L, D], k_t/v_t [B, L or 1, K, H, Dh] -> h + gated local slot attention."""
		B, L, D = h.shape
		q = self.q(self.norm_q(h)).view(B, L, self.n_heads, self.head_dim)
		if self.q_norm is not None:
			q = self.q_norm(q)
		if k_t.shape[1] == 1 and L > 1:
			k_t = k_t.expand(B, L, -1, -1, -1)
			v_t = v_t.expand(B, L, -1, -1, -1)
		scores = torch.einsum("blhd,blkhd->blkh", q, k_t).float() * (self.head_dim ** -0.5)
		w = torch.softmax(scores, dim=2).to(h.dtype)
		y = torch.einsum("blkh,blkhd->blhd", w, v_t).reshape(B, L, D)
		return h + self.gate * self.o(y)

	def forward(self, h: torch.Tensor, ctx: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
		k_c, v_c = self.project_slots(ctx)  # [B, C_ctx, K, H, Dh]
		if avail.ndim == 1:
			k_t, v_t = k_c[:, avail], v_c[:, avail]
		else:
			B, T = avail.shape
			idx = avail[:, :, None, None, None].expand(B, T, self.n_slots, self.n_heads, self.head_dim)
			k_t = torch.gather(k_c, 1, idx)
			v_t = torch.gather(v_c, 1, idx)
		return self.attend_slots(h, k_t, v_t)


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


def chunk_causal_mask(
	q_len: int, kv_len: int, q_offset: int, kv_offset: int, window: int, device
) -> torch.Tensor:
	"""Boolean mask [q_len, kv_len] for chunked causal attention with optional sliding window."""
	key = ("chunk", q_len, kv_len, q_offset, kv_offset, window, str(device))
	m = _mask_cache.get(key)
	if m is None:
		q_pos = torch.arange(q_offset, q_offset + q_len, device=device)[:, None]
		kv_pos = torch.arange(kv_offset, kv_offset + kv_len, device=device)[None, :]
		d = q_pos - kv_pos
		m = (d >= 0) & (d < window) if window > 0 else (d >= 0)
		if len(_mask_cache) >= 64:
			_mask_cache.clear()
		_mask_cache[key] = m
	return m


_block_mask_cache = {}


def _cached_block_mask(key, make):
	bm = _block_mask_cache.get(key)
	if bm is None:
		bm = make()
		if len(_block_mask_cache) >= 16:
			_block_mask_cache.clear()
		_block_mask_cache[key] = bm
	return bm


def sliding_block_mask(B: int | None, H: int | None, L: int, window: int, device):
	"""Flex BlockMask for sliding causal attention (broadcasts across B and H)."""
	def make():
		def mask_mod(b, h, q, kv):
			d = q - kv
			return (d >= 0) & (d < window)
		return create_block_mask(mask_mod, None, None, L, L, device=device)
	return _cached_block_mask(("slide", L, window, str(device)), make)


def patch_block_mask(B: int | None, H: int | None, T: int, C: int, patch_size: int, device, exact: bool = False):
	"""Flex BlockMask for fixed-patch decoder cross-attention (broadcasts across B and H)."""
	def make():
		if exact:
			def mask_mod(b, h, q, kv):
				return kv <= (q + 1) // patch_size
		else:
			def mask_mod(b, h, q, kv):
				return kv <= q // patch_size
		return create_block_mask(mask_mod, None, None, T, C, device=device)
	return _cached_block_mask(("patch", T, C, patch_size, exact, str(device)), make)
