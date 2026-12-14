"""Byte-level datasets: HF dataset -> uint8 .bin memmap -> random windows."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

DOC_SEP = b"\x00"

DATASETS = {
	"tinystories": dict(path="roneneldan/TinyStories", name=None, field="text"),
	"fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", field="text"),
	"python-code": dict(path="Nan-Do/code-search-net-python", name=None, field="code"),
}


def prepare(dataset: str, data_dir: str, train_bytes: int, val_bytes: int) -> tuple[Path, Path]:
	"""Stream the dataset and write val.bin (first val_bytes) and optionally train.bin. Idempotent."""
	out = Path(data_dir) / dataset
	train_p, val_p = out / "train.bin", out / "val.bin"
	need_val = val_bytes > 0 and not val_p.exists()
	need_train = train_bytes > 0 and not train_p.exists()
	if not need_val and not need_train:
		return train_p, val_p

	from datasets import load_dataset

	spec = DATASETS[dataset]
	out.mkdir(parents=True, exist_ok=True)
	ds = load_dataset(spec["path"], spec["name"], split="train", streaming=True)
	targets = []
	if need_val:
		targets.append((val_p, val_bytes))
	if need_train:
		targets.append((train_p, train_bytes))
	it = iter(ds)

	for path, budget in targets:
		tmp = path.with_suffix(".tmp")
		written = 0

		with open(tmp, "wb") as f:
			buf = []
			for ex in it:
				text = ex[spec["field"]]
				if not text:
					continue
				b = text.encode("utf-8") + DOC_SEP
				buf.append(b)
				written += len(b)
				if len(buf) >= 4096:
					f.write(b"".join(buf))
					buf.clear()
				if written >= budget:
					break
			f.write(b"".join(buf))

		os.replace(tmp, path)
		print(f"wrote {path} ({written / 1e6:.1f} MB)")

	return train_p, val_p


class ByteSampler:
	"""Random contiguous windows of seq_len+1 bytes (input + shifted target)."""

	def __init__(self, path: Path, seq_len: int, batch_size: int, seed: int = 0):
		self.data = np.memmap(path, np.uint8, "r")
		self.seq_len, self.batch_size = seq_len, batch_size
		self.rng = np.random.default_rng(seed)

		if len(self.data) <= seq_len + 1:
			raise ValueError(f"{path} too small for seq_len={seq_len}")

	def batch(self, device) -> tuple[torch.Tensor, torch.Tensor]:
		L = self.seq_len + 1
		idx = self.rng.integers(0, len(self.data) - L, size=self.batch_size)
		arr = np.stack([self.data[i:i + L] for i in idx])
		t = torch.from_numpy(arr).to(device, non_blocking=True).long()
		return t[:, :-1], t[:, 1:]
