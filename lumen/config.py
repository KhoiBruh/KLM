"""Configuration dataclasses + TOML loading."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path


@dataclass
class ModelConfig:
	model_type: str = "lumen"  # "lumen" | "baseline"
	vocab_size: int = 256

	# Language I/O
	d_lang: int = 128
	n_heads_lang: int = 4
	enc_layers: int = 2
	dec_layers: int = 2
	local_window: int = 512  # causal sliding window over bytes
	patcher: str = "fixed"  # "fixed" | "entropy"
	patch_size: int = 4
	# Entropy patcher (stage 5, BLT-style): split when H(x_t | x_<t) > threshold (bits)
	entropy_threshold: float = 2.0
	entropy_delta: float = 0.0  # optional jump H_t - H_{t-1} > delta (bits); 0 = off
	max_patch_size: int = 16
	entropy_max_concepts: int = 0  # >0: fixed concept buffer C for single-graph torch.compile (0 = dynamic)
	entropy_model_config: str = ""  # TOML path for frozen byte LM; "" = tiny built-in LM
	entropy_model_ckpt: str = ""  # safetensors checkpoint for frozen byte LM
	pooler: str = "attn"  # "attn" | "flatten" (fixed only) | "multihead" (multi-head + intra-patch pos emb)
	decoder_mode: str = "cross"  # "cross" (global cross-attn) | "direct" (O(T) gated concept injection)
	decoder_shift: str = "patch"  # "patch" (t//P) | "exact" ((t+1)//P or pid[t+1], zero boundary lag)
	dec_rope_cross_layer: int = -1  # >=0: add 1 Concept-RoPE cross-attn layer after this decoder layer (direct mode)
	dec_multi_slot_layer: int = -1  # >=0: add O(T) Multi-Slot Local Cross-Attn (K slots, 0 cross-KV) after this layer
	dec_multi_slot_k: int = 4  # number of unpacked local slots per concept in MultiSlotLocalCross
	dec_fast_mem_layer: int = -1  # >=0: add O(T), O(1)-state Gated DeltaNet FastWeightCrossRead after this layer
	dec_fast_mem_heads: int = 4  # heads for FastWeightCrossRead (d_lang=512, H=4 -> dh=128, 256KB state)
	dec_fast_mem_chunk: int = 64  # concept chunk size for WY/UT parallelization (exact, invariant to chunk size)
	dec_fast_mem_multiscale: bool = False  # True: pin half of heads to long-range decay floors (0.985..0.996/concept)
	use_qk_norm: bool = False
	use_flex_attention: bool = False  # compiled sliding/patch masks via FlexAttention (SDPA fallback when eager)
	tie_embeddings: bool = False

	# Reasoning core
	d_core: int = 256
	n_heads_core: int = 4
	core_layers: int = 2  # layers in the shared block
	n_loops: int = 4  # R (total allocated loop steps in step_emb)
	active_loops: int = 0  # 0 = full n_loops; 1..n_loops = Loop Curriculum (fast early pretrain)
	beta_init: float = 1.0
	core_residual_loop: bool = False  # True: h = h + delta (preserves residual stream magnitude)
	ffn_mult: float = 8 / 3

	# Optional modules (stages 2-5)
	use_static_memory: bool = False
	use_context_memory: bool = False
	use_router: bool = False
	memory_gate_init: float = 0.1
	# Static memory (PKM, stage 2): per-head slots = pkm_subkeys^2, read topk by product-key search.
	pkm_heads: int = 4
	pkm_subkeys: int = 64
	pkm_topk: int = 32
	pkm_candidates: int = 16
	pkm_sparse: bool = True  # single flattened EmbeddingBag(sparse=True) for O(touched) VRAM/updates
	pkm_query_noise: float = 0.0  # training-only Gaussian jitter on PKM queries to boost slot coverage
	pkm_balance_weight: float = 0.0  # auxiliary subkey load-balancing loss weight
	pkm_read_loops: str = ""  # comma-separated loop indices (e.g. "2" or "1,3"); "" -> {n_loops // 2}
	pkm_placement: str = "in_loop"  # "in_loop" | "post_core" (100% Core in no_grad during Knowledge-Fill!)
	# Fast-pretrain stage bypasses (keep weights in checkpoint for strict=True transfer, skip compute)
	bypass_pkm: bool = False
	bypass_context_memory: bool = False
	bypass_fast_mem: bool = False
	bypass_router: bool = False
	# Contextual memory (Fast Weights / Gated DeltaNet, stage 3)
	context_chunk_size: int = 64
	context_heads: int = 0  # 0 = use n_heads_core
	context_all_loops: bool = True  # False: run ContextMemory at loop 0 only (faster, avoids 6x solve)
	context_intra_chunk: bool = False  # True: exact per-concept Gated DeltaNet with intra-chunk causality (zero blind spot)
	core_window: int = 0  # 0 = full causal attention over concepts; >0 = sliding window in concepts
	# MoR halting router (stage 4): per-concept dynamic loop depth
	router_mode: str = "independent"  # "independent" | "monotonic" (loop 0 always runs, survival s^r=s^{r-1}*p^r)
	router_ponder_weight: float = 1e-3
	router_balance_weight: float = 1e-2
	router_target_depth: float = 0.0  # 0 = auto 0.75 * n_loops
	router_threshold: float = 0.0  # 0 = soft routing in eval; >0 = hard early exit tau in eval/inference

	# Baseline (dense causal byte transformer)
	d_model: int = 256
	n_layers: int = 6
	n_heads: int = 4

	max_seq_len: int = 1024
	rope_base: float = 10000.0


@dataclass
class TrainConfig:
	train_mode: str = "pretrain"  # "pretrain" | "knowledge_fill" | "sft"
	dataset: str = "tinystories"  # single name or weighted mix "wikipedia:0.5,fineweb-edu:0.5"
	data_dir: str = "data"
	train_bytes: int = 200_000_000
	val_bytes: int = 2_000_000
	seq_len: int = 1024
	batch_size: int = 16
	grad_accum: int = 1
	steps: int = 5000
	warmup: int = 200
	learn_rate: float = 3e-3  # base LR for Muon and AdamW
	pkm_lr_mult: float = 5.0  # LR multiplier for sparse PKM value slots
	pkm_key_lr_mult: float = 2.0  # LR multiplier for PKM keys/norms/gate
	min_lr_ratio: float = 0.1  # cosine floor, fraction of peak LR
	ema_decay: float = 0.0  # >0: save EMA weights instead of raw final weights
	lr_schedule: str = "cosine"  # "cosine" | "wsd" (constant, then linear cooldown)
	cooldown_ratio: float = 0.2  # wsd: fraction of training spent cooling down to 0
	weight_decay: float = 0.0
	grad_clip: float = 1.0
	z_loss: float = 1e-4
	grad_ckpt: bool = False
	freeze_policy: str = "auto"  # "auto" | "none" | "kfill" | "kfill_with_head" | "sft_freeze_pkm"
	init_from: str = ""  # optional safetensors checkpoint to initialize weights from
	resume: bool = False  # resume from out_dir/trainer_state.pt when present
	backup_dir: str = ""  # "" = off | "auto" = Google Drive KLM_Workspace/runs if mounted | custom root path
	dtype: str = "bf16"
	eval_every: int = 250
	eval_batches: int = 20
	save_every: int = 1000
	log_every: int = 10
	out_dir: str = "runs/nano"
	seed: int = 0
	compile: bool = False


@dataclass
class Config:
	model: ModelConfig = field(default_factory=ModelConfig)
	train: TrainConfig = field(default_factory=TrainConfig)

	def to_dict(self) -> dict:
		return asdict(self)


def _fill(cls, data: dict):
	known = {f.name for f in fields(cls)}
	unknown = set(data) - known

	if unknown:
		raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")

	return cls(**data)


def load_config(path: str | Path) -> Config:
	with open(path, "rb") as f:
		raw = tomllib.load(f)

	return Config(
		_fill(ModelConfig, raw.get("model", {})),
		_fill(TrainConfig, raw.get("train", {}))
	)
