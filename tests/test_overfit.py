import pytest
import torch

from conftest import tiny_cfg
from lumen.model import build_model, lm_loss
from lumen.optim import build_optimizers


@pytest.mark.parametrize("model_type", ["lumen", "baseline"])
def test_overfit_single_batch(model_type):
    m = build_model(tiny_cfg(model_type=model_type))
    opts = build_optimizers(m, 0.02, 3e-3)
    data = torch.randint(0, 256, (2, 33))
    x, y = data[:, :-1], data[:, 1:]
    for _ in range(200):
        loss, ce = lm_loss(m(x), y)
        loss.backward()
        for o in opts:
            o.step()
        m.zero_grad()
    assert ce.item() < 0.1, ce.item()
