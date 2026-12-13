import pytest
import torch

from conftest import tiny_cfg
from lumen.model import build_model


@pytest.mark.parametrize("model_type", ["lumen", "baseline"])
@pytest.mark.parametrize("t", [0, 3, 4, 7, 21, 40, 63])
def test_perturbing_byte_t_never_changes_earlier_logits(model_type, t):
	model = build_model(tiny_cfg(model_type=model_type)).eval()
	x = torch.randint(0, 256, (2, 64))
	x2 = x.clone()
	x2[:, t] = (x2[:, t] + 1) % 256
	with torch.no_grad():
		a, b = model(x), model(x2)
	assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5), "future byte leaked"
	assert not torch.allclose(a[:, t:], b[:, t:]), "byte t has no effect at all"


def test_gradient_causality_lumen():
	"""Gradient of logits at position t wrt input embeddings is zero for positions > t."""
	model = build_model(tiny_cfg()).eval()
	x = torch.randint(0, 256, (1, 64))
	emb = model.encoder.embed
	captured = {}

	def hook(_, __, out):
		out.retain_grad()
		captured["e"] = out
		return out

	h = emb.register_forward_hook(hook)
	t = 17
	model(x)[0, t].sum().backward()
	h.remove()
	g = captured["e"].grad[0].abs().sum(-1)
	assert g[t + 1:].max().item() == 0.0
	assert g[: t + 1].sum().item() > 0


@pytest.mark.parametrize("core_window", [0, 6])
@pytest.mark.parametrize("t", [0, 3, 4, 15, 16, 21, 40, 63])
def test_causality_with_context_memory(core_window, t):
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, core_window=core_window)
	model = build_model(cfg).eval()
	x = torch.randint(0, 256, (2, 64))
	x2 = x.clone()
	x2[:, t] = (x2[:, t] + 1) % 256
	with torch.no_grad():
		a, b = model(x), model(x2)
	assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5), "future byte leaked via context memory"
	assert not torch.allclose(a[:, t:], b[:, t:]), "byte t has no effect at all"


def test_gradient_causality_with_context_memory():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4)
	model = build_model(cfg).eval()
	x = torch.randint(0, 256, (1, 64))
	emb = model.encoder.embed
	captured = {}

	def hook(_, __, out):
		out.retain_grad()
		captured["e"] = out
		return out

	h = emb.register_forward_hook(hook)
	t = 37
	model(x)[0, t].sum().backward()
	h.remove()
	g = captured["e"].grad[0].abs().sum(-1)
	assert g[t + 1:].max().item() == 0.0
	assert g[: t + 1].sum().item() > 0
