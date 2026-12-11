import pytest
import torch

from conftest import tiny_cfg
from lumen.generate import generate, next_byte_logits
from lumen.model import build_model


@pytest.mark.parametrize("model_type", ["lumen", "baseline"])
def test_incremental_logits_match_parallel_forward(model_type):
    m = build_model(tiny_cfg(model_type=model_type)).eval()
    x = torch.randint(0, 256, (1, 32))
    with torch.no_grad():
        full = m(x)
    for L in [1, 2, 4, 5, 13, 32]:
        inc = next_byte_logits(m, x[:, :L])
        assert torch.allclose(inc, full[:, L - 1], atol=1e-5), L


def test_generate_runs_and_respects_length():
    m = build_model(tiny_cfg())
    out = generate(m, b"hi", max_new=70, stop_byte=None)  # exceeds max_seq_len
    assert isinstance(out, bytes) and len(out) == 70
