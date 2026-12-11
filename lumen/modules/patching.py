"""Byte -> patch segmentation."""
from __future__ import annotations

import torch


class FixedPatcher:
    """Fixed-size patches (stage 1-2). Trivially causal."""

    def __init__(self, patch_size: int):
        self.P = patch_size

    def num_patches(self, T: int) -> int:
        if T % self.P:
            raise ValueError(f"T={T} must be a multiple of patch_size={self.P}")
        return T // self.P

    def patch_ids(self, T: int, device) -> torch.Tensor:
        """Patch index of every byte position, shape [T]."""
        self.num_patches(T)
        return torch.arange(T, device=device) // self.P


class EntropyPatcher:
    """BLT-style entropy boundaries (stage 5). Not implemented yet."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("EntropyPatcher is planned for stage 5")


def build_patcher(cfg):
    if cfg.patcher == "fixed":
        return FixedPatcher(cfg.patch_size)
    if cfg.patcher == "entropy":
        return EntropyPatcher(cfg)
    raise ValueError(f"unknown patcher {cfg.patcher}")
