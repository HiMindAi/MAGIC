# MAGIC: Memory Augmented Generally Intelligent Cognition
By: Chance Brownfield
<p float="center">
  <img src="images/screenshotA.png" width="400" />
</p>

**Technical Overview & Comprehensive Training Guide**

---

## Table of Contents

1. [Overview](#overview)
2. [Introduction](#introduction)
3. [Core Subsystems](#core-subsystems)
   3.1 [Logging & Telemetry](#logging--telemetry)
   3.2 [Modular Adapters & Embedding Modules](#modular-adapters--embedding-modules)
   3.3 [SubGator Module Registry](#subgator-module-registry)
   3.4 [Web Search & Knowledge Retrieval (Spider)](#web-search--knowledge-retrieval-spider)
   3.5 [Command & Automation Engine](#command--automation-engine)
   3.6 [Gator Memory & Reasoning Framework](#gator-memory--reasoning-framework)
   3.7 [Advanced Components: MoE & Retrieval](#advanced-components-moe--retrieval)
   3.8 [Enhanced Attention & Position Encoding](#enhanced-attention--position-encoding)
   3.9 [Diffusion Integration: MagicDifformer](#diffusion-integration-magicdifformer)
   3.10 [Multi-Modal Adapters & Preprocessors](#multi-modal-adapters--preprocessors)
   3.11 [MagicTokenizer: Unified Tokenization and Latentization Pipeline](#magictokenizer-unified-tokenization-and-latentization-pipeline)
   3.12 [Transformer Generation Framework](#transformer-generation-framework)
4. [Comprehensive Training & Usage Guide](#comprehensive-training--usage-guide)
   4.1 [Subsystem Orientation & Pretraining Order](#subsystem-orientation--pretraining-order)
   4.2 [Core Loss Functions](#core-loss-functions)
   4.3 [Training Modes & Recipes](#training-modes--recipes)
   4.4 [Optimizer & Learning Rate Recommendations](#optimizer--learning-rate-recommendations)
   4.5 [Data Pipelines & Batch Management](#data-pipelines--batch-management)
   4.6 [Validation, Preview Sampling, & Metrics](#validation-preview-sampling--metrics)
   4.7 [Checkpointing & Sharded Saves](#checkpointing--sharded-saves)
   4.8 [Inference & Generation Recipes](#inference--generation-recipes)
   4.9 [Debugging Checklist & Common Pitfalls](#debugging-checklist--common-pitfalls)
   4.10 [Quick Run Config Example (YAML)](#quick-run-config-example-yaml)
   4.11 [Small-scale Experiments & Production Tips](#small-scale-experiments--production-tips)
   4.12 [Minimal End-to-End Training Script](#minimal-end-to-end-training-script)
5. [Comparative Evaluation](#comparative-evaluation)
6. [Conclusion & Future Directions](#conclusion--future-directions)
7. [References & Acknowledgements](#references--acknowledgements)
8. [Appendix: Training Mode Quick Reference](#appendix-training-mode-quick-reference)
9. [License: Creative Commons Non-Commercial (CC BY-NC 4.0)](#license)
10. [Contact Me](#contact)

---

## Overview

MAGIC (Memory Augmented Generally Intelligent Cognition) is a **unified AI framework** integrating:

* Transformer stacks (encoder, decoder, cross-modal bottleneck)
* Diffusion-inspired generative modules (MagicDifformer)
* Sparse retrieval-augmented mixture-of-experts (MagicMoE)
* Persistent memory for commands, knowledge, and conversations (Gator)
* Multimodal adapters (text, audio, images, tabular)
* Telemetry & logging (MagicWindow & LogManager)
* System-level automation & command execution

It is designed for **extensibility, production-readiness, and multimodal reasoning**, bridging state-of-the-art modeling with practical operational workflows.

---
[Table of Contents](#table-of-contents)

## Introduction

Modern AI applications require **modular architectures**, retrieval-enabled memory, safe observability, and multimodal reasoning. MAGIC consolidates these needs into a single framework:

* **Modularity**: Adapters, MoE experts, difformers, and transformers are pluggable.
* **Persistent memory**: Conversation, command, and knowledge trees maintain context and history.
* **Retrieval integration**: Memory and web search directly influence model routing and reasoning.
* **Multimodality**: Text, images, audio, and structured data flow seamlessly through shared transformer bottlenecks.
* **Safe observability**: Telemetry records structured events, enabling audits without leaking sensitive data.

The goal is a **production-ready AI agent platform** capable of reasoning, generation, and action under a unified API.

---
[Table of Contents](#table-of-contents)

## Core Subsystems

### Logging & Telemetry

* **MagicWindow**: Entry-point for structured logs (entry/exit/exception, artifact summaries)
* **LogManager**: Central manager that validates, batches, and exports logs
* **Exporters**: `FileJSONLinesExporter`, `HTTPExporter`
* **Safety helpers**: `_safe_json_dumps`, `redact`, `_maybe_store_artifact`
* **Request/Trace Context**: Tracks identifiers across components

**Operational Tips**: Hooks allow enrichment, redaction is automatic, and large artifacts are stored externally with hashed references.

---
[Table of Contents](#table-of-contents)

### Modular Adapters & Embedding Modules

* **TransformersEmbedder**: Produces sentence embeddings
* **Seq2SeqSummarizer**: Generates abstractive summaries
* **QAAdapter**: Span-based extractive QA
* **LlamaAdapter**: Causal LM interface with optional timeout

**Principles**: Consistent `.to()` device semantics, internal logging via MagicWindow, and drop-in SubGator integration.

---
[Table of Contents](#table-of-contents)

### SubGator Module Registry

* **Lazy-loading registry & factory**: Avoids heavy model instantiation until needed
* **Convenience methods**: `embed`, `summarize`, `answer`, `generate`
* **Utilities**: `load_weights`, `swap_submodule`, `train_submodule`

Default factories provide adapters for text, summarization, QA, and optionally LLaMA.

---
[Table of Contents](#table-of-contents)

### Web Search & Knowledge Retrieval (Spider)

* Multi-engine search (e.g., DuckDuckGo)
* Semantic re-ranking via embeddings
* Robust extraction: HTML, headless render, PDF fallback
* Chunking & summarization to respect token limits
* Subquery decomposition for complex queries

**Workflow**: `search_web(query, deep_search)` produces summaries for ingestion into Gator memory trees.

---
[Table of Contents](#table-of-contents)

### Command & Automation Engine

* Record & replay macros
* Execute system commands safely
* Map shortcuts & triggers
* Utility helpers: file management, keypress automation
* Logging & audit through MagicWindow

---
[Table of Contents](#table-of-contents)

### Gator Memory & Reasoning Framework

* **CommandTree**: command embeddings, clustering
* **ConversationTree**: paired input/output exchanges
* **ProfileTree**: user profiles & personalized leaves
* **KnowledgeTree**: ingested web and internal knowledge

**Pipeline**: APIs combine retrieval, inference, and command execution (`process`, `process_knowledge`, `process_conversation`, `process_actions`).

---
[Table of Contents](#table-of-contents)

### Advanced Components: MoE & Retrieval

* **MagicMoE**: retrieval-aware sparse routing (Top-2 experts)
* **GatorExpert**: integrates retrieved vectors into expert outputs
* **Grouped weights & inference cache**
* Load-balancing losses to prevent collapse
* Telemetry diagnostics for routing weights & expert utilization

---
[Table of Contents](#table-of-contents)

### Enhanced Attention & Position Encoding

* **AttentionFactory**: runtime selection of FlashAttention, Performer, or fallback
* KV cache with append/concat semantics
* RoPE variants: geometric, linear, interpolated, multi-scale
* ALiBi-style biases and T5 relative position
* Stable softmax for numeric stability

---
[Table of Contents](#table-of-contents)

### Diffusion Integration: MagicDifformer

* Stack of DifformerBlocks (attention + GLU feedforward + AdaLayerNorm)
* Cosine noise schedule (`q_sample`, `p_mean_variance`, `p_sample`)
* Sampling modes: `sample_parallel` and `sample_blockwise`
* Optional VAE latent encoder/decoder
* Enhances textual or multimodal representations stochastically

---
[Table of Contents](#table-of-contents)

### Multi-Modal Adapters & Preprocessors

* **TextAdapter**: tokens → shared latent
* **ImageAdapter**: CNN → sequence-like latents
* **LearnableFilterbank**: audio → mel-like features
* **TabularAdapter**: structured features → sequence
* **Output modules**: GroupedResidualVQ, FlowVocoder, GANGenerator, ConvEncoder/Decoder

---
[Table of Contents](#table-of-contents)

### MagicTokenizer: Unified Tokenization and Latentization Pipeline

#### Overview

While MAGIC supports a wide range of modalities through adapters, all modalities must ultimately be converted into a **shared latent token space** before entering the transformer stack, MoE layers, or difformers. The **MagicTokenizer** is the component responsible for this unification.

It is not a traditional text tokenizer: it is a **full neural tokenizer pipeline** that can ingest raw waveforms, images, text embeddings, or tabular features and convert them into:

1. **Spectrogram-like latent frames**
2. **Compact discrete codes (RVQ tokens)**
3. **Continuous transformer embeddings**

MagicTokenizer wraps several subsystems—adapters, learnable filterbanks, convolutional encoders, residual vector quantizers, and (optionally) vocoders—into a single interface.

[Table of Contents](#table-of-contents)

#### Architecture

##### 1. **Frontend Adapter Selection**

Depending on the modality:

* **LearnableFilterbank** → audio (waveforms) → mel-like magnitude frames
* **ImageAdapter** → images → CNN → flattened feature sequence
* **TextAdapter** → text embeddings → linear projection → spectrogram-like frames
* **TabularAdapter** → structured features → MLP encoder → latent sequence

After this step, all modalities converge to:

```text
(Batch, n_mels, Frames)
```

##### 2. **Learned Spectrogram Processing**

* Light normalization
* Dynamic range compression (log1p)
* Frame padding/truncation

##### 3. **Convolutional Encoder**

* 1D ConvEncoder → `(B, Frames, embed_dim)`
* Downsamples in time, increases channel depth, returns skip connections

##### 4. **Residual Vector Quantization (RVQ)**

* GroupedResidualVQ: multi-level, multi-group
* Provides quantized latent vectors + integer token IDs
* Enables discrete tokenization for all modalities

##### 5. **Transformer Encoding & Decoding**

* **Encoding path** → transformer input (latent tokens)
* **Decoding path** → reconstruction via DiffusionVocoder, FlowVocoder, or GANGenerator

**Key Benefits**:

* Multimodal unification
* Discrete tokenization for transformers
* High-quality reconstruction
* Extensible for new modalities
* Full integration with MAGIC subsystems

---
[Table of Contents](#table-of-contents)

### Transformer Generation Framework

* **MagicTransformer**: manages encoder/decoder stacks, KV caching, sampling
* **MAGIC orchestration**: wires transformers, difformers, adapters, critic networks
* Specialized generation routines: `generate_meta_prompt`, `generate_self_refine`, `generate_stochastic_scaffolds`, `generate_gscp`

---
<p float="left">
  <img src="images/screenshotB.png" width="300" />
  <img src="images/screenshotC.png" width="300" />
</p>

[Table of Contents](#table-of-contents)

## Comprehensive Training & Usage Guide

### Subsystem Orientation & Pretraining Order

1. Adapters → lightweight, usually trained first
2. MagicTokenizer → pretrain autoencoder
3. MagicTransformer → pretraining or finetuning
4. MagicDifformer → denoising modules
5. MagicMoE → sparse expert routing
6. Vocoder/Generator → diffusion/flow/GAN outputs

---
[Table of Contents](#table-of-contents)

### Core Loss Functions

* Reconstruction (L1 + L2)
* VQ / RVQ codebook commitment
* Perceptual (VGG / audio models)
* Adversarial (GAN refiners)
* Diffusion (MSE / score matching)
* Flow / KL (likelihood maximization)
* Contrastive / alignment (cross-modal)
* Cycle consistency
* Auxiliary regularization (entropy, code diversity)

---
[Table of Contents](#table-of-contents)

### Training Modes & Recipes

1. Tokenizer pretrain (autoencoder warm-up)
2. Encoder-only (map modalities → latent indices)
3. Decoder-only (indices → modality reconstruction)
4. End-to-end joint (adapters + tokenizer + transformer + vocoder)
5. Multimodal alignment / translation (contrastive + cycle + adversarial)
6. Difformer (denoising pretraining)
7. MagicMoE (experts + load balancing)

---
[Table of Contents](#table-of-contents)

### Optimizer & Learning Rate Recommendations

* Pretrained transformer: `1e-5–1e-4`
* New tokenizer/adapters: `2e-4–5e-4`
* Vocoder/difformer: `1e-4–3e-4`
* AdamW weight decay: transformer 1e-2, tokenizer/difformer 1e-6
* Gradient clipping: 1.0
* Mixed precision strongly recommended

---
[Table of Contents](#table-of-contents)

### Data Pipelines & Batch Management

* Maintain alignment across modalities
* Canonical shapes: audio (B, T, C), images (B, 3, H, W), text tokens (B, L)
* Collate heterogeneous batches; pad & mask variable-length sequences

---
[Table of Contents](#table-of-contents)

### Validation, Preview Sampling, & Metrics

* Small preview generation per epoch
* Reconstruction metrics: L1/L2, perceptual metrics (FID, LPIPS, PESQ, STOI)
* Track codebook usage & token perplexity

---
[Table of Contents](#table-of-contents)

### Checkpointing & Sharded Saves

* Save model_state, optimizer_state, tokenizer config, `env_snapshot.json`
* Sharded checkpoints & `safetensors` for large models
* Archive preview outputs

---
[Table of Contents](#table-of-contents)

### Inference & Generation Recipes

* Encode-only (for retrieval)
* Decode from discrete indices
* Text → image/audio translation
* KV-cache enabled autoregressive decoding
* Sampling control (temperature, top-k/p)

---
[Table of Contents](#table-of-contents)

### Debugging Checklist & Common Pitfalls

1. Dead codebook vectors
2. Gradient issues
3. Data normalization mismatch
4. Decoder mismatch
5. Overfitting
6. MoE collapse
7. Batching errors

---
[Table of Contents](#table-of-contents)

### Quick Run Config Example (YAML)

```yaml
training:
  epochs: 10
  batch_size: 32
  lr_transformer: 1e-4
  lr_tokenizer: 5e-4
  use_amp: true
  scheduler: cosine

checkpoint:
  use_safetensors: true
  save_interval_steps: 10000

preview:
  n_samples: 5
  decode_mode: greedy
```

---
[Table of Contents](#table-of-contents)

### Small-scale Experiments & Production Tips

* Tokenizer-only warm-up for fast testing
* Adapter tuning for new domains
* Low-resource multimodal alignment
* Large-scale joint training

---
[Table of Contents](#table-of-contents)

### Minimal End-to-End Training Script

```python
import torch
magic = build_magic(cfg)
dataloader = DataLoader(dataset, batch_size=8, collate_fn=multimodal_collate)

optimizer = torch.optim.AdamW([
    {"params": magic.tokenizer.parameters(), "lr": 5e-4},
    {"params": magic.transformer.parameters(), "lr": 1e-4},
])

for epoch in range(epochs):
    for batch in dataloader:
        out = magic.forward(batch, return_meta=True)
        loss = F.l1_loss(out["mel_hat"], batch["mels"]) + 0.25*out.get("vq_loss",0.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    preview_samples(magic)
    save_checkpoint(magic, optimizer, f"ckpt_ep{epoch}.pt")
```

---
[Table of Contents](#table-of-contents)

## Comparative Evaluation

* Versus Transformer-only systems: adds retrieval, memory, MoE, and diffusion
* Versus RAG: integrates retrieval into routing/expert computation
* Versus MoE-only: adds retrieval-aware GatorExpert outputs
* Versus agent frameworks: combines execution, memory, and web synthesis

---
[Table of Contents](#table-of-contents)

## Conclusion & Future Directions

MAGIC is a **modular, production-ready AI architecture** unifying transformers, sparse experts, memory, diffusion, and multimodal adapters. Future directions:

* Rigorous benchmarking
* Automatic configuration selection
* Enhanced safety controls
* Retrieval-augmented training
* Expanded multimodal pretraining

---
[Table of Contents](#table-of-contents)

## References & Acknowledgements

MAGIC draws from research in transformers, diffusion models, MoE, RAG, and multimodal learning. Components include telemetry (MagicWindow & LogManager), SubGator, Spider, Gator memory, MagicMoE, MagicDifformer, attention/RoPE utilities, and multimodal adapters.

---
[Table of Contents](#table-of-contents)

## Appendix: Training Mode Quick Reference

* **Discrete tokens / retrieval:** Tokenizer warm-up → freeze → transformer sequence modeling
* **Highest quality outputs:** Train decoder + vocoder with adversarial & diffusion losses
* **Fast domain adaptation:** Train adapters only
* **Cross-modal translation:** Tokenizer warm-up → transformer alignment → optional decoder finetune
---
[Table of Contents](#table-of-contents)

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/).  

You are free to:

- Share — copy and redistribute the material in any medium or format  
- Adapt — remix, transform, and build upon the material  

<a href="https://github.com/HiMindAi/MAGIC">MAGIC</a> © 2025 by <a href="https://github.com/HiMindAi">Chance Brownfield</a> is licensed under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a><img src="https://mirrors.creativecommons.org/presskit/icons/cc.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;"><img src="https://mirrors.creativecommons.org/presskit/icons/by.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;"><img src="https://mirrors.creativecommons.org/presskit/icons/nc.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;">

**Non-Commercial Clause:** You may **not use the material for commercial purposes** without prior written permission from the author.
---
[Table of Contents](#table-of-contents)

## Contact

| Name                | Role       | Email                                                     |
|---------------------|------------|-----------------------------------------------------------|
| Chance Brownfield   | Author     | HiMindAi@proton.me [Email Me](mailto:HiMindAi@proton.me)  |
| ------------------- |------------| --------------------------------------------------------- |

