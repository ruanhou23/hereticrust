# HereticRust (`heretic-rs`)

[![CI](https://github.com/ruanhou23/hereticrust/actions/workflows/ci.yml/badge.svg)](https://github.com/ruanhou23/hereticrust/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)](Cargo.toml)

**HereticRust** is a standalone **100% Pure Rust** training-free Large Language Model (LLM) behavior modification engine. It runs natively on `candle-core`, memory-mapped `safetensors`, `tokenizers`, `minijinja`, and `rayon` with **zero runtime Python or PyTorch dependencies**.

---

## Key Features

- **Zero Python / PyTorch Runtime**: Single compiled native binary (`heretic`) with `mmap` weight loading and low-rank `(A, B)` delta overlays so base weights are never duplicated in RAM across optimization trials.
- **Supported Transformer Architectures**: Layer-inspectable CausalLM execution for **Llama**, **Qwen2**, **Qwen3**, **Gemma2**, and **Mistral** model families.
- **Two Weight-Modification Algorithms**:
  1. **Abliteration / Projected Abliteration / MPOA** (*Magnitude-Preserving Orthogonal Ablation*) with deterministic `svd_lowrank` + Jacobi SVD.
  2. **ARA** (*Arbitrary-Rank Ablation*) using k-NN contrastive steering objectives, analytical low-rank gradients, and Armijo line-search `L-BFGS`.
- **Multi-Objective Bayesian TPE Optimizer (`src/tpe.rs`)**: Built-in Tree-structured Parzen Estimator with Pareto-front selection and resumable JSONL trial checkpoints (`checkpoints/study.jsonl`).
- **Four Native Rust Scorers (`src/scorers.rs`)**:
  - `KeywordRate` — Contrastive refusal/target phrase rate scoring
  - `KLDivergence` — First-token logit KL-divergence preservation against baseline
  - `ResponseLength` — Generation length tracking and targeting
  - `BERTClassifier` — Native sequence-classification scoring with multi-instance `[scorer.<Class>_<instance>]` support
- **Flexible Export Formats (`src/model.rs`)**:
  - `merge` — Full weight-merged `safetensors` output with automatic shard splitting (`max_shard_size` + `model.safetensors.index.json`), Model Card `README.md`, and reproducibility manifest (`reproduce/reproduce.json`).
  - `adapter` — Lightweight Hugging Face PEFT-compatible LoRA `adapter_model.safetensors` + `adapter_config.json`.

---

## Project Structure

```text
hereticrust/
├── Cargo.toml               # Rust workspace root & release LTO profile
├── config.*.toml            # Ready-to-use behavior modification presets
└── rust/
    ├── Cargo.toml           # heretic-rs library & heretic CLI binary crate
    ├── src/
    │   ├── backend.rs       # Layer-inspectable CausalLM engine (Llama/Qwen/Gemma/Mistral)
    │   ├── config.rs        # CLI flags, HERETIC_* env & TOML configuration loader
    │   ├── dataset.rs       # Hugging Face dataset fetcher, local cache & slice parser
    │   ├── math.rs          # SIMD/Rayon linear algebra, SVD, L-BFGS & residual collapse
    │   ├── model.rs         # Safetensors mmap loader, LoRA overlay & sharded/PEFT exporter
    │   ├── modifiers.rs     # Abliteration (MPOA) & Arbitrary-Rank Ablation (ARA)
    │   ├── runner.rs        # End-to-end multi-trial optimization study runner
    │   ├── scorers.rs       # KeywordRate, KLDivergence, ResponseLength & BERTClassifier
    │   ├── template.rs      # MiniJinja chat template engine & system-role folding
    │   ├── tpe.rs           # Multi-objective Bayesian TPE sampler & Pareto front
    │   └── main.rs          # CLI entrypoint
    └── tests/
        └── heretic_suite.rs # Unit & end-to-end safetensors modification test suite
```

---

## Build & Installation

### Standard Multi-Core CPU Build (Default)
```bash
git clone https://github.com/ruanhou23/hereticrust.git
cd hereticrust
cargo build --release
```

### NVIDIA CUDA GPU Acceleration (Optional)
Requires the NVIDIA CUDA Toolkit (`nvcc`) installed on the build machine:
```bash
cargo build --release --features cuda
```

The compiled binary is generated at `./target/release/heretic`.

---

## Quick Start

### 1. Validate Configuration & Overrides
```bash
./target/release/heretic \
  --config config.noslop.toml \
  --model Qwen/Qwen3-0.6B \
  --check-config
```

### 2. Run Multi-Objective Optimization & Export Merged Safetensors
```bash
./target/release/heretic Qwen/Qwen3-0.6B \
  --config config.default.toml \
  --n-trials 30 \
  --export-strategy merge \
  --save-directory ./Qwen3-0.6B-modified
```

### 3. Export as Lightweight PEFT LoRA Adapter
```bash
./target/release/heretic Qwen/Qwen3-0.6B \
  --config config.nosyco.toml \
  --n-trials 20 \
  --export-strategy adapter \
  --save-directory ./Qwen3-0.6B-lora
```

### 4. Built-in Configuration Presets

| Preset File | Purpose |
|---|---|
| `config.default.toml` | General refusal / over-restriction reduction while minimizing KL divergence |
| `config.noslop.toml` | Suppress repetitive AI filler phrases ("slop") |
| `config.nosyco.toml` | Reduce sycophancy and excessive flattery |
| `config.nohumor.toml` | Suppress forced jokes and off-tone humor |
| `config.terse.toml` | Encourage concise, direct responses |
| `config.emotions.toml` | Steer emotional tone and expressiveness |
| `config.classifier.toml` | Multi-objective steering guided by a BERT sequence classifier |
| `config.piqa.toml` | Reasoning preservation preset |

---

## Testing

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
