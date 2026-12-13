import pytest
import torch

from conftest import tiny_cfg
from lumen.model import LumenModel, build_model, count_params, flops_per_byte


def test_tensor_contracts():
	cfg = tiny_cfg()
	m = LumenModel(cfg)
	x = torch.randint(0, 256, (3, 32))
	h_bytes, h0 = m.encoder(x, m.patcher)
	assert h_bytes.shape == (3, 32, cfg.d_lang)
	assert h0.shape == (3, 32 // cfg.patch_size, cfg.d_core)
	h = m.core(h0)
	assert h.shape == h0.shape
	assert m(x).shape == (3, 32, 256)


def test_baseline_shape():
	m = build_model(tiny_cfg(model_type="baseline"))
	assert m(torch.randint(0, 256, (2, 16))).shape == (2, 16, 256)


def test_bad_length_rejected():
	with pytest.raises(ValueError):
		LumenModel(tiny_cfg())(torch.randint(0, 256, (1, 10)))


def test_entropy_patcher_forward():
	m = LumenModel(tiny_cfg(patcher="entropy", entropy_threshold=7.9, max_patch_size=6))
	y = m(torch.randint(0, 256, (2, 31)))  # arbitrary non-multiple length
	assert y.shape == (2, 31, 256)
	st = m.patcher.health_stats()
	assert 1.0 <= st["avg_patch_len"] <= 6.0


def test_static_memory_forward():
	m = LumenModel(tiny_cfg(use_static_memory=True))
	y = m(torch.randint(0, 256, (2, 32)))
	assert y.shape == (2, 32, 256)
	assert m.core.static_memory.usage_stats()["selections"] > 0


def test_context_memory_forward():
	m = LumenModel(tiny_cfg(use_context_memory=True, context_chunk_size=4))
	y = m(torch.randint(0, 256, (2, 32)))
	assert y.shape == (2, 32, 256)
	st = m.core.context_memory.health_stats()
	assert st["state_norm"] > 0 and 0 < st["alpha_mean"] < 1 and 0 < st["beta_mean"] < 1


def test_router_forward_and_aux():
	m = LumenModel(tiny_cfg(use_router=True))
	y, aux = m(torch.randint(0, 256, (2, 32)), return_aux=True)
	assert y.shape == (2, 32, 256)
	assert aux is not None and aux.ndim == 0 and aux.item() > 0
	st = m.core.router.health_stats()
	assert 0 < st["mean_depth"] < m.cfg.n_loops


def test_flex_attention_forward():
	m = LumenModel(tiny_cfg(use_flex_attention=True))
	y = m(torch.randint(0, 256, (2, 32)))
	assert y.shape == (2, 32, 256)


def test_param_and_flop_counts_positive():
	m = LumenModel(tiny_cfg())
	assert count_params(m) > 0 and flops_per_byte(m) > 0


def test_grad_ckpt_matches():
	m = LumenModel(tiny_cfg()).train()
	x = torch.randint(0, 256, (2, 32))
	a = m(x)
	m.set_grad_ckpt(True)
	b = m(x)
	assert torch.allclose(a, b, atol=1e-6)
