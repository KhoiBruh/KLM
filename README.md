# KLM
A foundation to build optimized LMs (Language Models)

# LUMEN (Latent Unified Memory & Execution Network) architecture

---

# Technical Specification: Decoupled 4-Region Latent AI Architecture

## 1. Overview
- Modular, tokenizer-free neural architecture that decouples **Language I/O**, **Latent Reasoning**, **Static Knowledge**, and **Contextual Memory** into isolated weight regions.
- All modules communicate exclusively over a **Shared Latent Bus** in continuous concept space, eliminating natural-language Chain-of-Thought (CoT) overhead.

---

## 2. Core Modules

### 2.1 Language I/O (Byte-to-Patch)
- **Input/Output:** Raw UTF-8 bytes (`vocab_size = 256`). No BPE tokenizer.
- **Encoder:** Lightweight local sliding-window Transformer + dynamic patcher compressing $T$ bytes into $C$ concept vectors ($C \ll T$, ~4:1 to 6:1 ratio).
  + *Prototype phase:* Fixed/BLT-style entropy boundaries for stability.
  + *Target phase:* End-to-end H-Net dynamic chunking (cosine-similarity router + smoothing + ratio loss).
- **Decoder:** Lightweight local Transformer using Cross-Attention over final latent concepts to decode back into UTF-8 bytes.

### 2.2 Latent Reasoning Core (Looped / MoR)
- **Structure:** Shared-weight Transformer block (bidirectional self-attention + SwiGLU FFN) looped $R$ times ($R = 4\text{--}8$).
- **Input Injection:** Injects original latent state $H^{(0)}$ and loop step embedding $e_r$ at every iteration to prevent representation drift:
  $$Z^{(r)} = \text{RMSNorm}(H^{(r-1)} + \beta H^{(0)} + e_r)$$
- **Dynamic Routing (MoR):** Lightweight router scores concepts per loop, routing top-$k$ active concepts ($C_{act} \le C$) deeper while letting easy concepts exit early.

### 2.3 Static Memory (Sparse Parametric Store)
- **Structure:** Ultra-sparse Key-Value lookup table (PKM / Engram style) storing factual/world knowledge outside the reasoning weights.
- **Access:** Read-only during inference; $O(1)$ top-$k$ sparse retrieval per active concept.
- **Integration:** Fused into the Latent Bus via `RMSNorm` + Gated Residual (initialized near 0).

### 2.4 Contextual Memory (Fast Weights)
- **Structure:** Session-scoped dynamic neural memory $W_{fast}$ (small MLP or DeltaNet-style linear attention matrix) with $O(1)$ VRAM scaling over context length.
- **Read:** Queried at each reasoning loop via forward pass $f_{W_{fast}}(Z)$, fused via Gated Residual.
- **Write:** Updated **once** per turn *after* loop $R$ finishes (never mid-loop) using chunk-wise Test-Time Training / Delta Rule:
  $$W_{fast}^{(t)} = (1 - \lambda) W_{fast}^{(t-1)} - \eta \nabla_{W_{fast}} \| f_{W_{fast}}(K_{mem}) - V_{mem} \|^2$$

---

## 3. Data Flow & Tensor Contracts

| Stage | Operation | Tensor Shape | Frequency |
| :--- | :--- | :--- | :--- |
| **1. Encode** | Bytes $\rightarrow$ Concepts $\rightarrow$ Bus | `[B, T]` $\rightarrow$ `[B, C, D_core]` | 1x / input |
| **2. Loop ($r=1..R$)** | Inject $H^{(0)}$ + MoR Gather | `[B, C, D_core]` $\rightarrow$ `[B, C_act, D_core]` | Per loop |
| **2a. Static Read** | Sparse Lookup + Gated Residual | `[B, C_act, D_core]` | Per loop |
| **2b. Context Read** | Fast Weights Forward + Gated Residual | `[B, C_act, D_core]` | Per loop |
| **2c. Reason** | Shared Core Block + MoR Scatter | `[B, C_act, D_core]` $\rightarrow$ `[B, C, D_core]` | Per loop |
| **3. Context Write** | Update $W_{fast}$ from final $H^{(R)}$ | `[B, C, D_core]` $\rightarrow$ $\Delta W_{fast}$ | 1x / turn |
| **4. Decode** | Bus $\rightarrow$ Cross-Attn $\rightarrow$ Bytes | `[B, C, D_core]` $\rightarrow$ `[B, T_out, 256]` | 1x / output |

---

## 4. Reference Configurations

| Parameter | Micro (~120M Total) | Prototype (~400M Total) |
| :--- | :--- | :--- |
| **Active Params / Pass** | ~45M | ~160M |
| **$D_{lang}$ / $D_{core}$** | 256 / 512 | 512 / 1024 |
| **Language I/O** | ~15M (2 Enc + 2 Dec layers) | ~40M (2 Enc + 2 Dec layers) |
| **Reasoning Core** | ~25M (4 shared layers, $R=4$) | ~90M (4 shared layers, $R=4\text{--}6$) |
| **Static Memory** | ~70M (64K–128K slots) | ~240M (256K–512K slots) |
| **Contextual Memory** | ~10M (proj + fast-weight init) | ~30M (proj + fast-weight init) |
| **Training VRAM (BF16)** | 4GB–8GB (with checkpointing) | 10GB–14GB (with checkpointing) |

---

## 5. Training & Optimization Rules

- **Hybrid Optimizer (Mandatory):**
  + **Muon:** Apply strictly to 2D hidden linear matrices inside the Reasoning Core and Language I/O.
  + **AdamW:** Apply to Static Memory lookup tables, Byte Embeddings/LM Head, `RMSNorm`, MoR/H-Net Routers, Gates, and Fast Weight initializations.
- **Stability Guards:**
  + Place `RMSNorm` before every residual fusion onto the Latent Bus.
  + Initialize memory fusion gates near `0.0` so the Reasoning Core stabilizes first.
  + Train in stages: (1) Language I/O + Looped Core baseline $\rightarrow$ (2) Enable Static Memory $\rightarrow$ (3) Enable Fast Weights & MoR routing.