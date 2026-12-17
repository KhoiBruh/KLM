import pytest
import torch
import torch.nn.functional as F

from conftest import tiny_cfg
from lumen.model import LumenModel
from lumen.optim import build_optimizers, split_params


@pytest.mark.parametrize("threshold", [0.0, 0.5])
@pytest.mark.parametrize("t", [0, 3, 4, 15, 16, 37, 63])
def test_causality_with_router_and_context(threshold, t):
	cfg = tiny_cfg(
		use_context_memory=True, context_chunk_size=4,
		use_router=True, router_threshold=threshold,
	)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 64))
	x2 = x.clone()
	x2[:, t] = (x2[:, t] + 1) % 256
	with torch.no_grad():
		a, b = m(x), m(x2)
	assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5), "future byte leaked via router"
	assert not torch.allclose(a[:, t:], b[:, t:]), "byte t has no effect"


def test_gradient_causality_with_router():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (1, 64))
	emb = m.encoder.embed
	captured = {}

	def hook(_, __, out):
		out.retain_grad()
		captured["e"] = out
		return out

	h = emb.register_forward_hook(hook)
	t = 29
	m(x)[0, t].sum().backward()
	h.remove()
	g = captured["e"].grad[0].abs().sum(-1)
	assert g[t + 1:].max().item() == 0.0
	assert g[: t + 1].sum().item() > 0


def test_router_param_grouping_and_grads():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	m = LumenModel(cfg).train()
	muon, adamw = split_params(m)
	adam_names = {n for n, _ in adamw}
	assert "core.router.proj.weight" in adam_names
	assert "core.router.proj.bias" in adam_names
	assert "core.router.norm.weight" in adam_names

	x = torch.randint(0, 256, (2, 32))
	y, aux = m(x, return_aux=True)
	loss = F.cross_entropy(y.flatten(0, 1), x.flatten()) + aux
	loss.backward()
	for name, p in m.core.router.named_parameters():
		assert p.grad is not None and p.grad.abs().sum().item() > 0, f"no grad for router.{name}"


def test_hard_exit_freezes_concepts():
	cfg = tiny_cfg(use_router=True, router_threshold=0.99, n_loops=4)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 32))
	with torch.no_grad():
		m(x)
	st = m.core.router.health_stats()
	# Monotonic MoR: loop 0 always runs; initial p ~ 0.73 < 0.99 => concepts exit after loop 0, mean_depth == 1.0.
	assert st["mean_depth"] == 1.0


def test_router_grad_ckpt_and_optimizer_step():
	cfg = tiny_cfg(use_context_memory=True, context_chunk_size=4, use_router=True)
	m = LumenModel(cfg).train()
	x = torch.randint(0, 256, (2, 32))
	a, aux_a = m(x, return_aux=True)
	m.set_grad_ckpt(True)
	b, aux_b = m(x, return_aux=True)
	assert torch.allclose(a, b, atol=1e-6)
	assert torch.allclose(aux_a, aux_b, atol=1e-6)

	opts = build_optimizers(m, 3e-3)
	losses = []
	for _ in range(5):
		y, aux = m(x, return_aux=True)
		loss = F.cross_entropy(y.flatten(0, 1), x.flatten()) + aux
		loss.backward()
		for o in opts:
			o.step()
		m.zero_grad()
		losses.append(loss.item())
	assert losses[-1] < losses[0]
