import pytest
import torch
import torch.nn.functional as F

from conftest import tiny_cfg
from lumen.generate import generate, next_byte_logits
from lumen.model import LumenModel, count_params
from lumen.optim import build_optimizers, split_params


@pytest.mark.parametrize("delta", [0.0, 0.05])
@pytest.mark.parametrize("t", [0, 1, 5, 11, 23, 40, 63])
def test_causality_with_entropy_patcher_full_stack(delta, t):
	"""Full Stage 1+3+4+5 stack must remain strictly byte-causal."""
	cfg = tiny_cfg(
		patcher="entropy", entropy_threshold=7.95, entropy_delta=delta, max_patch_size=6,
		use_context_memory=True, context_chunk_size=4,
		use_router=True,
	)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 64))
	x2 = x.clone()
	x2[:, t] = (x2[:, t] + 1) % 256
	with torch.no_grad():
		a, b = m(x), m(x2)
	assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5), "future byte leaked via entropy patcher"
	assert not torch.allclose(a[:, t:], b[:, t:]), "byte t has no effect"


def test_gradient_causality_with_entropy_patcher():
	cfg = tiny_cfg(patcher="entropy", entropy_threshold=7.95, max_patch_size=6)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (1, 50))
	emb = m.encoder.embed
	captured = {}

	def hook(_, __, out):
		out.retain_grad()
		captured["e"] = out
		return out

	h = emb.register_forward_hook(hook)
	t = 27
	m(x)[0, t].sum().backward()
	h.remove()
	g = captured["e"].grad[0].abs().sum(-1)
	assert g[t + 1:].max().item() == 0.0
	assert g[: t + 1].sum().item() > 0


def test_max_patch_size_strictly_enforced():
	# Huge threshold so only max_patch_size triggers splits.
	cfg = tiny_cfg(patcher="entropy", entropy_threshold=100.0, max_patch_size=5)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 23))
	pids = m.patcher.patch_ids(x)
	assert pids.shape == (2, 23)
	for b in range(2):
		counts = torch.bincount(pids[b])
		assert counts.max().item() <= 5
		assert counts.min().item() >= 1


def test_segmented_pooling_matches_fixed_pooling():
	"""2D patch_ids segmented softmax pooling must match 1D fixed reshape pooling exactly."""
	cfg = tiny_cfg(patcher="fixed", patch_size=4)
	m = LumenModel(cfg).eval()
	x = torch.randint(0, 256, (2, 32))
	pids_1d = m.patcher.patch_ids(x)  # [32]
	pids_2d = pids_1d.unsqueeze(0).expand(2, -1)  # [2, 32]
	with torch.no_grad():
		hb1, h0_1 = m.encoder(x, m.patcher, patch_ids=pids_1d)
		hb2, h0_2 = m.encoder(x, m.patcher, patch_ids=pids_2d)
	assert torch.allclose(hb1, hb2, atol=1e-6)
	assert torch.allclose(h0_1, h0_2, atol=1e-5)


def test_entropy_lm_frozen_and_excluded_from_optimizers():
	cfg_fixed = tiny_cfg(patcher="fixed", max_patch_size=6)
	cfg_ent = tiny_cfg(patcher="entropy", entropy_threshold=7.95, max_patch_size=6)
	m_fixed = LumenModel(cfg_fixed)
	m_ent = LumenModel(cfg_ent)
	assert count_params(m_ent) == count_params(m_fixed)

	m_ent.train()
	assert not m_ent.patcher.ent_lm.training
	for p in m_ent.patcher.ent_lm.parameters():
		assert not p.requires_grad

	muon, adamw = split_params(m_ent)
	all_opt_names = {n for n, _ in muon} | {n for n, _ in adamw}
	assert not any("ent_lm" in n for n in all_opt_names)


def test_arbitrary_lengths_and_generation_with_entropy_patcher():
	cfg = tiny_cfg(patcher="entropy", entropy_threshold=7.95, max_patch_size=6)
	m = LumenModel(cfg).eval()
	for T in (1, 7, 13, 31):
		x = torch.randint(0, 256, (2, T))
		assert m(x).shape == (2, T, 256)
	# Incremental logits match parallel forward
	x = torch.randint(0, 256, (1, 19))
	with torch.no_grad():
		par = m(x)[0, -1].float()
		inc = next_byte_logits(m, x)[0]
	assert torch.allclose(par, inc, atol=1e-4)
	out = generate(m, b"Hello", max_new=10, temperature=0.0, stop_byte=None)
	assert len(out) == 10


def test_entropy_patcher_optimizer_step():
	cfg = tiny_cfg(
		patcher="entropy", entropy_threshold=7.95, max_patch_size=6,
		use_context_memory=True, context_chunk_size=4, use_router=True,
	)
	m = LumenModel(cfg)
	opts = build_optimizers(m, 3e-3)
	x = torch.randint(0, 256, (2, 33))
	losses = []
	for _ in range(4):
		y, aux = m(x, return_aux=True)
		loss = F.cross_entropy(y.flatten(0, 1), x.flatten()) + aux
		loss.backward()
		for o in opts:
			o.step()
		m.zero_grad()
		losses.append(loss.item())
	assert losses[-1] < losses[0]
