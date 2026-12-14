"""LUMEN model and dense baseline, both mapping bytes [B,T] -> logits [B,T,256]."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .modules.common import Block, RMSNorm, RotaryEmbedding
from .modules.core import LoopedCore
from .modules.decoder import ByteDecoder
from .modules.encoder import ByteEncoder
from .modules.patching import build_patcher


def _init_weights(module: nn.Module):
	for m in module.modules():
		if isinstance(m, nn.Linear) and m.weight.requires_grad:
			nn.init.normal_(m.weight, std=m.in_features ** -0.5)
		elif isinstance(m, nn.Embedding) and m.weight.requires_grad and m.weight.shape[0] == 256:
			nn.init.normal_(m.weight, std=m.weight.shape[1] ** -0.5)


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
