import torch

from conftest import tiny_cfg
from lumen.model import LumenModel
from lumen.optim import Muon, build_optimizers, split_params, zeropower_via_newtonschulz5


def test_every_param_in_exactly_one_group():
    m = LumenModel(tiny_cfg())
    muon, adamw = split_params(m)
    names = [n for n, _ in muon] + [n for n, _ in adamw]
    assert len(names) == len(set(names)) == len(list(m.parameters()))
    assert all(p.ndim == 2 for _, p in muon)
    for n, _ in muon:
        assert not any(k in n for k in ("embed", "lm_head", "bos", "step_emb"))
    adam_names = {n for n, _ in adamw}
    assert "encoder.embed.weight" in adam_names and "decoder.lm_head.weight" in adam_names


def test_newton_schulz_roughly_orthogonal():
    G = torch.randn(64, 32)
    X = zeropower_via_newtonschulz5(G).float()
    s = torch.linalg.svdvals(X)
    assert s.min() > 0.5 and s.max() < 1.5


def test_optimizers_reduce_loss():
    m = LumenModel(tiny_cfg())
    opts = build_optimizers(m, 0.02, 3e-3)
    assert any(isinstance(o, Muon) for o in opts)
    x = torch.randint(0, 256, (2, 32))
    losses = []
    for _ in range(5):
        loss = torch.nn.functional.cross_entropy(m(x).flatten(0, 1), x.flatten())
        loss.backward()
        for o in opts:
            o.step()
        m.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
