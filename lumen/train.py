"""Training loop: python -m lumen.train configs/nano.toml"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import save_model

from .config import load_config
from .data import ByteSampler, prepare
from .generate import generate
from .model import bpb, build_model, count_params, flops_per_byte, lm_loss
from .optim import build_optimizers


def lr_factor(
	step: int, warmup: int, total: int, min_ratio: float = 0.1, schedule: str = "cosine", cooldown: float = 0.2
) -> float:
	if step < warmup:
		return (step + 1) / warmup

	p = (step - warmup) / max(1, total - warmup)
	if schedule == "wsd":
		return 1.0 if p < 1 - cooldown else max(0.0, 1.0 - (p - (1 - cooldown)) / cooldown)

	return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


@torch.no_grad()
def evaluate(model, sampler, n_batches, device, amp_ctx):
	model.eval()
	tot = 0.0
	for _ in range(n_batches):
		x, y = sampler.batch(device)
		with amp_ctx():
			_, ce = lm_loss(model(x), y)

		tot += ce.item()

	model.train()
	return bpb(tot / n_batches)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("config")
	ap.add_argument("--steps", type=int, default=None, help="override train.steps")
	args = ap.parse_args()

	cfg = load_config(args.config)
	tc, mc = cfg.train, cfg.model
	if args.steps is not None:
		tc.steps = args.steps

	if tc.seq_len > mc.max_seq_len:
		raise ValueError("train.seq_len must be <= model.max_seq_len")

	torch.manual_seed(tc.seed)
	device = "cuda" if torch.cuda.is_available() else "cpu"
	torch.backends.cuda.matmul.allow_tf32 = True
	dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[tc.dtype]

	def amp_ctx():
		return torch.autocast(device_type=device, dtype=dtype, enabled=dtype != torch.float32)

	train_p, val_p = prepare(tc.dataset, tc.data_dir, tc.train_bytes, tc.val_bytes)
	train_s = ByteSampler(train_p, tc.seq_len, tc.batch_size, tc.seed)
	val_s = ByteSampler(val_p, tc.seq_len, tc.batch_size, tc.seed + 1)

	model = build_model(mc).to(device)
	model.set_grad_ckpt(tc.grad_ckpt)
	if tc.compile and os.name == "nt" and "CC" not in os.environ:
		# Bundled tcc cannot build against Python 3.15 headers; prefer MSVC cl.exe when present.
		cl = shutil.which("cl")
		if cl:
			os.environ["CC"] = cl

	fwd = torch.compile(model) if tc.compile else model
	if tc.compile and hasattr(getattr(model, "patcher", None), "compile_ent_lm"):
		model.patcher.compile_ent_lm()
	opts = build_optimizers(model, tc.learn_rate, tc.weight_decay)
	ema = None
	if tc.ema_decay > 0:
		ema = {n: p.detach().clone() for n, p in model.named_parameters()}

	n_params, fpb = count_params(model), flops_per_byte(model)
	out = Path(tc.out_dir)
	out.mkdir(parents=True, exist_ok=True)
	(out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
	print(f"model={mc.model_type} params={n_params / 1e6:.2f}M flops/byte={fpb / 1e6:.1f}M")

	try:
		from torch.utils.tensorboard import SummaryWriter
		tb = SummaryWriter(out / "tb")
	except Exception:
		tb = None

	log_f = open(out / "log.csv", "w", newline="")
	log = csv.writer(log_f)
	log.writerow(["step", "bytes", "flops", "train_bpb", "val_bpb", "lr_mult", "sec"])

	bytes_per_step = tc.batch_size * tc.grad_accum * tc.seq_len
	t0 = time.time()
	run_ce = None
	for step in range(tc.steps + 1):
		f = lr_factor(step, tc.warmup, tc.steps, tc.min_lr_ratio, tc.lr_schedule, tc.cooldown_ratio)
		for o in opts:
			for g in o.param_groups:
				g["lr"] = g["base_lr"] * f

		val = ""
		if step % tc.eval_every == 0 or step == tc.steps:
			val = evaluate(fwd, val_s, tc.eval_batches, device, amp_ctx)
			sample = generate(model, b"Once upon a time", 120, device=device)
			print(
				f"[eval] step {step} val_bpb {val:.4f} | "
				f"{sample.decode('utf-8', errors='replace')!r}"
			)

			sm = getattr(getattr(model, "core", None), "static_memory", None)
			cm = getattr(getattr(model, "core", None), "context_memory", None)
			rt = getattr(getattr(model, "core", None), "router", None)
			pt = getattr(model, "patcher", None)
			has_pt_stats = pt is not None and hasattr(pt, "health_stats")
			if sm is not None or cm is not None or rt is not None or has_pt_stats:
				xv, _ = val_s.batch(device)  # eager recount batch (stats are skipped while compiling)
				with torch.no_grad():
					model(xv)
			if has_pt_stats:
				ps = pt.health_stats()
				if ps:
					print(
						f"  [patch] avg_len {ps['avg_patch_len']:.2f} "
						f"max_C {ps['max_concepts']:.0f} ent {ps['entropy_mean']:.2f}b"
					)
					if tb:
						for k, v in ps.items():
							tb.add_scalar(f"patch/{k}", v, step)
			if sm is not None:
				st = sm.usage_stats()
				print(f"  [pkm] hit_frac {st['hit_frac']:.3f} kl {st['kl']:.3f} selections {st['selections']:.0f}")
				if tb:
					tb.add_scalar("pkm/hit_frac", st["hit_frac"], step)
					tb.add_scalar("pkm/kl", st["kl"], step)
				sm.reset_stats()
			if cm is not None:
				cs = cm.health_stats()
				if cs:
					print(
						f"  [ctx] state_norm {cs['state_norm']:.3f} alpha {cs['alpha_mean']:.3f} "
						f"beta {cs['beta_mean']:.3f} gate_rms {cs['gate_rms']:.3f}"
					)
					if tb:
						for k, v in cs.items():
							tb.add_scalar(f"ctx/{k}", v, step)
			fm = getattr(getattr(model, "decoder", None), "fast_mem", None)
			if fm is not None:
				fs = fm.health_stats()
				if fs:
					extra = (
						f" (short {fs['alpha_short']:.3f} / long {fs['alpha_long']:.4f})"
						if "alpha_long" in fs else ""
					)
					print(
						f"  [dec_mem] state_norm {fs['state_norm']:.3f} alpha {fs['alpha_mean']:.3f}{extra} "
						f"beta {fs['beta_mean']:.3f} gate_rms {fs['gate_rms']:.3f}"
					)
					if tb:
						for k, v in fs.items():
							tb.add_scalar(f"dec_mem/{k}", v, step)
			if rt is not None:
				rs = rt.health_stats()
				if rs:
					print(
						f"  [mor] mean_depth {rs['mean_depth']:.3f}/{mc.n_loops} "
						f"std {rs['std_depth']:.3f} p=[{rs['min_p']:.2f},{rs['max_p']:.2f}] "
						f"aux {rs['aux_loss']:.4f}"
					)
					if tb:
						for k, v in rs.items():
							tb.add_scalar(f"mor/{k}", v, step)

			if tb:
				tb.add_scalar("val/bpb", val, step)

		if step == tc.steps:
			el = time.time() - t0
			log.writerow([step, step * bytes_per_step, step * bytes_per_step * fpb, bpb(run_ce) if run_ce is not None else "", val, f, round(el, 1)])
			log_f.flush()
			break

		for _ in range(tc.grad_accum):
			x, y = train_s.batch(device)
			with amp_ctx():
				if mc.model_type == "lumen" and mc.use_router:
					logits, aux = fwd(x, return_aux=True)
					loss, ce = lm_loss(logits, y, tc.z_loss)
					if aux is not None:
						loss = loss + aux
				else:
					loss, ce = lm_loss(fwd(x), y, tc.z_loss)
			(loss / tc.grad_accum).backward()

		torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
		for o in opts:
			o.step()

		model.zero_grad(set_to_none=True)

		if ema is not None:
			with torch.no_grad():
				for n, p in model.named_parameters():
					ema[n].mul_(tc.ema_decay).add_(p.detach(), alpha=1 - tc.ema_decay)

		ce_v = ce.item() if step % tc.log_every == 0 else None
		if ce_v is not None:
			if not math.isfinite(ce_v):
				raise RuntimeError(f"non-finite loss at step {step}")

			run_ce = ce_v if run_ce is None else 0.9 * run_ce + 0.1 * ce_v
			el = time.time() - t0
			nb = (step + 1) * bytes_per_step
			print(
				f"step {step} train_bpb {bpb(run_ce):.4f} lr×{f:.3f} "
				f"{nb / el / 1e3:.1f} kB/s"
			)
			log.writerow([step, nb, nb * fpb, bpb(run_ce), val, f, round(el, 1)])
			log_f.flush()
			if tb:
				tb.add_scalar("train/bpb", bpb(run_ce), step)

		elif val != "":
			log.writerow([step, (step + 1) * bytes_per_step, "", "", val, f, ""])

		if tc.save_every and step and step % tc.save_every == 0:
			save_model(model, str(out / "model.safetensors"))

	if ema is not None:
		with torch.no_grad():
			for n, p in model.named_parameters():
				p.copy_(ema[n])
		print(f"saved EMA weights (decay={tc.ema_decay})")

	save_model(model, str(out / "model.safetensors"))
	log_f.close()
	print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
	main()
