import pytest
import torch

from lumen.config import ModelConfig


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(d_lang=32, n_heads_lang=2, enc_layers=1, dec_layers=1, local_window=16,
                patch_size=4, d_core=64, n_heads_core=2, core_layers=1, n_loops=3,
                d_model=32, n_layers=2, n_heads=2, max_seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
