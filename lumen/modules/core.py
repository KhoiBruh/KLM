"""Looped latent reasoning core with input injection."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import Block, RMSNorm, RotaryEmbedding
from .stubs import ContextMemory, HaltingRouter, StaticMemory


class LoopedCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_core
        rope = RotaryEmbedding(d // cfg.n_heads_core,
                               cfg.max_seq_len // cfg.patch_size + 1, cfg.rope_base)
        self.layers = nn.ModuleList(
            Block(d, cfg.n_heads_core, rope=rope, ffn_mult=cfg.ffn_mult)
            for _ in range(cfg.core_layers))
        self.step_emb = nn.Embedding(cfg.n_loops, d)
        nn.init.normal_(self.step_emb.weight, std=0.02)
        self.beta = nn.Parameter(torch.tensor(cfg.beta_init))
        self.in_norm = RMSNorm(d)
        self.out_norm = RMSNorm(d)
        self.static_memory = StaticMemory(cfg) if cfg.use_static_memory else None
        self.context_memory = ContextMemory(cfg) if cfg.use_context_memory else None
        self.router = HaltingRouter(cfg) if cfg.use_router else None
        self.static_read_loops = {0, cfg.n_loops // 2}
        self.grad_ckpt = False

    def _block(self, z):
        for layer in self.layers:
            z = layer(z, is_causal=True)
        return z

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        h = h0
        for r in range(self.cfg.n_loops):
            z = self.in_norm(h + self.beta * h0 + self.step_emb.weight[r])
            if self.static_memory is not None and r in self.static_read_loops:
                z = self.static_memory(z)
            if self.context_memory is not None:
                z = self.context_memory.read(z)
            if self.grad_ckpt and self.training:
                h = checkpoint(self._block, z, use_reentrant=False)
            else:
                h = self._block(z)
        if self.context_memory is not None:
            self.context_memory.write(h)
        return self.out_norm(h)
