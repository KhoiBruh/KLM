"""Muon optimizer + hybrid Muon/AdamW parameter grouping."""
from __future__ import annotations

import torch
import torch.nn as nn

# Name fragments that always go to AdamW, even if 2D.
ADAMW_KEYWORDS = ("embed", "lm_head", "router", "gate", "pkm", "step_emb", "bos",
                  "decay", "strength", "pool_query", "fast_init")


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize G with a quintic Newton-Schulz iteration (Keller Jordan)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5,
                 weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, group["ns_steps"])
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u, alpha=-group["lr"] * scale)
        return loss


def split_params(model: nn.Module):
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not any(k in name for k in ADAMW_KEYWORDS):
            muon.append((name, p))
        else:
            adamw.append((name, p))
    return muon, adamw


def build_optimizers(model: nn.Module, lr_muon: float, lr_adamw: float,
                     weight_decay: float = 0.0):
    muon, adamw = split_params(model)
    opts = []
    if muon:
        opts.append(Muon([p for _, p in muon], lr=lr_muon, weight_decay=weight_decay))
    if adamw:
        opts.append(torch.optim.AdamW([p for _, p in adamw], lr=lr_adamw,
                                      betas=(0.9, 0.95), weight_decay=0.0,
                                      fused=all(p.is_cuda for _, p in adamw)))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts
