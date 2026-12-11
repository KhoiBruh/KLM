# KLM
A foundation to build optimized LMs (Language Models)

# LUMEN (Latent Unified Memory & Execution Network) architecture

---

# Technical Specification: Decoupled 4-Region Latent AI Architecture (v2)

## 1. Overview
- Modular, tokenizer-free, **autoregressive** neural architecture that decouples **Language I/O**, **Latent Reasoning**, **Static Knowledge**, and **Contextual Memory** into isolated weight regions.
- All modules communicate exclusively over a **Shared Latent Bus** in continuous concept space, eliminating natural-language Chain-of-Thought (CoT) overhead.
- **Causality invariant (global):** every module must be strictly causal at the patch level. Concept $c_i$ may only depend on bytes belonging to patches $\le i$. Any operation that pools, ranks, or normalizes across the sequence dimension is forbidden unless it is causal.

---

## 2. Core Modules

### 2.1 Language I/O (Byte-to-Patch)
- **Input/Output:** Raw UTF-8 bytes (`vocab_size = 256`). No BPE tokenizer.
- **Encoder:** Lightweight local **causal** sliding-window Transformer (window = 512 bytes) + patcher compressing $T$ bytes into $C$ concept vectors ($C \ll T$, ~4:1 to 6:1 ratio). Patch vector = cross-attention pooling of the bytes **inside** that patch only.
  + *Stage 1–2:* Fixed-size patches (P = 4). Deterministic, trivially causal, easy to debug.
  + *Stage 3:* BLT-style entropy boundaries from a small separately-trained byte LM (frozen). Boundaries depend only on past bytes.
  + *Optional / research:* H-Net end-to-end dynamic chunking. Only attempted after all other stages beat baseline.
- **Decoder (causal, shifted):** Lightweight local causal byte Transformer. Bytes of patch $i$ cross-attend to latent concepts $H^{(R)}_{\le i-1}$ (**shifted by one patch**) plus causal self-attention over previous bytes. This prevents patch $i$'s own concept from leaking its bytes.
- **Training objective:** next-byte cross-entropy; report **bits-per-byte (BPB)**.

### 2.2 Latent Reasoning Core (Looped / MoR)
- **Structure:** Shared-weight Transformer block (**causal** self-attention over concepts + RoPE + SwiGLU FFN) looped $R$ times ($R = 4\text{--}8$).
- **Input Injection:** Injects original latent state $H^{(0)}$ and loop step embedding $e_r$ at every iteration to prevent representation drift:
  $$Z^{(r)} = \text{RMSNorm}(H^{(r-1)} + \beta H^{(0)} + e_r)$$
- **Dynamic Routing (MoR, token-choice):**
  + Each concept independently computes a halting score $p_i^{(r)} = \sigma(w^\top Z_i^{(r)})$ — no top-k across the sequence (top-k over $C$ is non-causal).
  + Training: soft routing — update $H_i^{(r)} = H_i^{(r-1)} + p_i^{(r)} \cdot \Delta_i^{(r)}$; add compute penalty $\mathcal{L}_{ponder} = \alpha \sum_r \text{mean}(p^{(r)})$ and a balance loss targeting a desired average depth.
  + Inference: hard threshold $p_i^{(r)} < \tau$ → concept exits; its state is frozen and its KV is **reused** (copied forward) for deeper loops so later concepts can still attend to it.
  + Router enabled only in Stage 4 (start with all concepts running all $R$ loops).

### 2.3 Static Memory (Sparse Parametric Store)
- **Structure:** Product-Key Memory (PKM) with $N = n^2$ slots, multi-head (4 heads), top-$k$ = 32. Query passes through BatchNorm/RMSNorm before product-key scoring.
- **Cost:** $O(\sqrt{N} + k^2)$ per query (not $O(1)$). Value lookup via `EmbeddingBag` (sparse gradient).
- **Placement:** Read once per loop at loops $r \in \{1, R/2\}$ (not every loop) to cut cost.
- **Integration:** `RMSNorm` + Gated Residual, gate init **0.1** (not 0.0 — a zero gate can stay dead).
- **Health monitoring (mandatory):** log slot usage (% slots hit per 1M tokens) and KL to uniform; if usage < 20%, increase query noise / reduce LR on keys.
- Inherently causal (per-concept, no sequence interaction).

### 2.4 Contextual Memory (Fast Weights, chunk-wise)
- **Structure:** Linear fast-weight matrix $W_{fast} \in \mathbb{R}^{d_k \times d_v}$ per head (DeltaNet / Gated DeltaNet style). VRAM $O(1)$ in context length.
- **Chunking:** The concept sequence is split into chunks of $L_c = 64$ concepts. "Turn" = chunk (works for pretraining text and chat alike).
- **Read:** Chunk $j$ reads from $W_{fast}^{(j-1)}$ (state after previous chunks only) at each reasoning loop: $f_{W}(Z) = Z W_q W_{fast}$, fused via Gated Residual (init 0.1).
- **Write:** After loop $R$ finishes for chunk $j$, update using the gated delta rule from final states $H^{(R)}$:
  $$W_{fast}^{(j)} = \alpha_j W_{fast}^{(j-1)} + \sum_{t \in j} \beta_t \, k_t \left(v_t - W_{fast}^{(j-1)\top} k_t\right)^\top$$
  with learned decay $\alpha_j \in (0,1)$ and write strength $\beta_t \in (0,1)$.
- **Gradient:** full backprop through writes within a training sequence (chunk-parallel WY/UT form as in the DeltaNet kernels; reuse `flash-linear-attention`). Truncate gradients across sequence boundaries.
- **Role split:** causal attention in the Core handles the local window (last 1–2K concepts, sliding window); Fast Weights carry longer-range context beyond the window.

---

## 3. Data Flow & Tensor Contracts

| Stage | Operation | Tensor Shape | Frequency | Causal mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **1. Encode** | Bytes → Patches → Bus | `[B, T]` → `[B, C, D_core]` | 1x / input | causal local attn, intra-patch pooling |
| **2. Loop ($r=1..R$)** | Inject $H^{(0)}$, compute halting $p^{(r)}$ | `[B, C, D_core]` | Per loop | per-concept router |
| **2a. Static Read** | PKM lookup + Gated Residual | `[B, C, D_core]` | loops $1, R/2$ | per-concept |
| **2b. Context Read** | Read $W_{fast}^{(j-1)}$ + Gated Residual | `[B, C, D_core]` | Per loop | previous chunks only |
| **2c. Reason** | Shared block (causal SWA) + soft/hard halting | `[B, C, D_core]` | Per loop | causal mask |
| **3. Context Write** | Delta-rule update per chunk | `[B, C, D_core]` → $W_{fast}^{(j)}$ | 1x / chunk | after loop $R$ |
| **4. Decode** | Shifted cross-attn + causal byte attn | `[B, C, D_core]` → `[B, T, 256]` | 1x / output | concepts $\le i-1$ |

**Inference (generation):** generate bytes of patch $i$ with the decoder using $H_{\le i-1}$; once patch $i$ is complete (P bytes or entropy boundary), encode it, run $R$ loops for concept $i$ only (KV-cached), then write to $W_{fast}$ when a chunk closes.

---

## 4. Reference Configurations

| Parameter | Micro (~100M Total) | Prototype (~400M Total) |
| :--- | :--- | :--- |
| **Active Params / Pass** | ~45M | ~160M |
| **$D_{lang}$ / $D_{core}$** | 256 / 512 | 512 / 1024 |
| **Language I/O** | ~15M (2 Enc + 2 Dec layers) | ~40M (2 Enc + 2 Dec layers) |
| **Reasoning Core** | ~25M (4 shared layers, $R=4$) | ~90M (4 shared layers, $R=4\text{--}6$) |
| **Static Memory** | ~50M (32K → 64K slots, grow later) | ~240M (256K slots) |
| **Contextual Memory** | ~10M (proj + gates + decay) | ~30M |
| **Training VRAM (BF16)** | 4GB–8GB (with checkpointing) | 10GB–14GB (with checkpointing) |

---

## 5. Training & Optimization Rules

- **Hybrid Optimizer (Mandatory):**
  + **Muon:** 2D hidden linear matrices inside the Reasoning Core, Language I/O, and Fast-Weight projections ($W_q, W_k, W_v$).
  + **AdamW:** PKM keys/values (sparse, higher LR), byte embeddings / LM head, `RMSNorm`, routers, gates, decay/strength params.
- **Stability Guards:**
  + `RMSNorm` before every residual fusion onto the Latent Bus.
  + Memory gates init 0.1; monitor gate magnitudes every N steps.
  + Gradient clipping 1.0; z-loss on byte logits.
- **Staged Training (each stage must beat its baseline on BPB before proceeding):**
  1. Language I/O (fixed patches) + Looped Core, all concepts run $R$ loops.
  2. \+ Static Memory (PKM).
  3. \+ Contextual Memory (Fast Weights).
  4. \+ MoR halting router (with ponder loss).
  5. \+ Entropy-based patching (→ optional H-Net).
- **Baselines (mandatory):**
  + Dense causal byte-level Transformer, same training FLOPs.
  + Same model without loops ($R=1$, unshared layers, matched params).
- **Causality test (CI):** perturb bytes at position $t$, assert logits at positions $< t$ (and in earlier patches) are unchanged.
