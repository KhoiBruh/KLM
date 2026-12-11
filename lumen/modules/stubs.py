"""Stage 2-4 module stubs. Interfaces are fixed; bodies come later."""
from __future__ import annotations

import torch.nn as nn


class StaticMemory(nn.Module):
    """Product-Key Memory (stage 2). forward(z [B,C,D]) -> z with gated residual."""

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("StaticMemory (PKM) is planned for stage 2")

    def forward(self, z):  # pragma: no cover
        raise NotImplementedError


class ContextMemory(nn.Module):
    """Chunk-wise Gated DeltaNet fast weights (stage 3).

    read(z [B,C,D]) -> z  (chunk j reads state after chunks < j)
    write(h [B,C,D])      (delta-rule update after loop R)
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("ContextMemory (fast weights) is planned for stage 3")

    def read(self, z):  # pragma: no cover
        raise NotImplementedError

    def write(self, h):  # pragma: no cover
        raise NotImplementedError


class HaltingRouter(nn.Module):
    """Token-choice MoR halting router (stage 4). forward(z) -> p [B,C] in (0,1)."""

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("HaltingRouter (MoR) is planned for stage 4")

    def forward(self, z):  # pragma: no cover
        raise NotImplementedError
