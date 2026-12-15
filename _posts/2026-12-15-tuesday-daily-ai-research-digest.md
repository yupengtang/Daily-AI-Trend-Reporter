---
layout: post
title: "Daily AI Research Papers - Tuesday, December 15, 2026"
date: 2026-12-15
---

Keywords: multimodal large language models (MLLMs), visual-language understanding, 3D-native MLLM, instruction-guided 3D object grounding, structured 3D bounding boxes, depth input, spatial perception, 3D grounding tasks

---

### 1. OpenPhysics-Bench: Measuring Autonomous AI Research at the Frontier of Physics

[Read Paper](https://huggingface.co/papers/2612.18501)

Can autonomous AI agents make verifiable advances on open problems in physics? Answering this question requires measuring scientific progress when the optimal solution is unknown. We introduce OpenPhysics-Bench, a benchmark of 50 research tasks across seven subdomains of physics, including 41 open research problems. Each task establishes a research reference from the literature or verified results and uses a programmatic verifier to measure further progress. The benchmark is validated through domain-expert review, adversarial verifier testing, and trajectory audits. Using OpenPhysics-Bench, we evaluate 20 model-harness configurations across 1,200 autonomous research runs, with a six-hour budget per task. AI agents advance beyond established research references on 30 of the 41 open problems. Agents are more successful at advancing existing results through rigorous proofs and certified computations than through new constructions or optimization. Beyond benchmark performance, these experiments yield 35 new scientific results identified through independent verification and literature comparison. Among them, agents establish optimal distances for seven quantum error-correcting code-table entries, rigorously prove the existence of periodic three-body orbits, and construct a configuration of five equal positive charges with more equilibrium points than conjectured by Maxwell.

### 2. ArcheOne-3D: Grounding Any 3D Object in the Wild

[Read Paper](https://huggingface.co/papers/2612.19038)

ArcheOne-3D is a 3D-native multimodal large language model that performs instruction-guided 3D object grounding with structured 3D bounding boxes and depth-enhanced spatial perception, outperforming specialist monocular 3D grounding and spatial understanding models.

### 3. AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models

[Read Paper](https://huggingface.co/papers/2612.21728)

AuxGeoWAM uses an auxiliary geometry diffusion transformer to supervise a robotic policy backbone with ground-truth XYZ point maps, improving manipulation success without requiring geometric inputs at inference.

### 4. NexTron: Next-Generation Training Engine for Frontier Models

[Read Paper](https://huggingface.co/papers/2612.20313)

The cost of advancing frontier intelligence depends as much on software as on hardware. We present NexTron, Physion Labs' GPU-agnostic training engine, which introduces a new paradigm for model training by breaking the traditional dependence of model scale and training efficiency on GPU memory capacity through a RAM-centric architecture: persistent model states reside in host RAM, while GPU high-bandwidth memory (HBM) holds only the working set of computation. This separation enables larger batches, less recomputation, and longer contexts, while the runtime overlaps data movement and state updates with GPU execution. Across 14 open dense and Mixture-of-Experts (MoE) models spanning 4B to 2.8T parameters on 8 to 224 NVIDIA H100 GPUs, NexTron achieves up to 54.9% Model FLOPs Utilization (MFU) in BF16, scales MoE pre-training to 224 GPUs at 97.5% of linear throughput, and enables full-parameter training of the 2.8T-parameter Kimi-K3.1-Pro at a million-token context length. On the same models, NexTron achieves 1.13--6.6times the per-GPU throughput of NVIDIA's fastest published Megatron Bridge runs, including one using FP8 matrix multiplications, and 3.35--21.4times that of Megatron Core and DeepSpeed ZeRO-3. On eight AMD Instinct MI325X GPUs, the same engine achieves 45.6% MFU, up to 4.44times the throughput of ROCm + Megatron, and 1.22--1.67times its own throughput on eight NVIDIA H200 GPUs. In online reinforcement learning, NexTron achieves 1.3--3.3times the GRPO iteration throughput of veRL and Miles on Qwen3.8-27B using the same 16 GPUs, with GRPO and vLLM rollouts demonstrated across eight models on up to 96 GPUs. Within the same hardware budget, NexTron enables the training of far larger models while extracting substantially more computational performance from existing GPUs.

### 5. OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems

[Read Paper](https://huggingface.co/papers/2612.19433)

OpenOCRv2 combines scalable automated data construction with compact task-specific detection and recognition models to achieve accurate, efficient general OCR across diverse tasks and languages.

### 6. CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications

[Read Paper](https://huggingface.co/papers/2612.18082)

CAMEL is a modular multi-agent framework designed to support research on scaling laws of agents through scaling agents, environments, and evolution, and it is empirically validated across over 30 benchmarks.

### 7. SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis

[Read Paper](https://huggingface.co/papers/2612.20551)

Sustained LLM self-evolution depends on continually generating training data suited to the model's current state rather than relying on static corpora or manually escalating surface complexity. We introduce SENS (Self-Evolution via Needs-Driven Synthesis), which uses a model's post-RL copy to expose capability gaps via token-level KL divergence, synthesizes targeted problems within a fixed pipeline, and iterates self-evolution via on-policy distillation (OPD) and reinforcement learning (RL). Starting from a base model forked into student and teacher copies, SENS performs one cold-start RL update on 1,024 external math problems and then operates entirely without external problem banks under a fixed finite-integer interpreter. Each round trains a synthesizer to amplify teacher-student conditional divergence, transfers preferences via OPD, re-selects RL problems by combining divergence with verifiable accuracy advantage, and runs GRPO from a student copy to form the next teacher. Over nine self-generated rounds on Qwen3-4B, SENS raises the six-benchmark math average by 24.28 percentage points above the cold-start teacher to 68.05% (AIME2024: 28.96% to 60.42%), transferring across mathematical structures to geometry and continuous math (45.33% of AIME net gain) and zero-shot to coding. Mechanistic analysis explains why this loop works: same-architecture teachers allow small-budget synthetic OPD to reliably absorb policy preferences, outcome-advantage re-selection isolates residual gaps even when average token distributions are close, and each RL round introduces new update directions rather than repeating prior extrapolation.

### 8. Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models

[Read Paper](https://huggingface.co/papers/2612.16507)

Typed decision models are cheap to build: developers quickly adapt a few public backbone checkpoints and deploy them for sensitive decisions such as financial risk assessment. We show that this also makes them easy to attack. The sibling attack crafts adversarial image perturbations on a public sibling adapted from the same checkpoint as a private target. Across six held-out targets, sibling-crafted perturbations flip 55.9\% of initially correct decisions, compared with 15.4\% for the shared ancestor and 62.5\% for white-box attacks on the same targets. Layer-depth and gradient analyses reveal that this sibling advantage crystallizes at the final decision readout and siblings retain shared spatial sensitivities and aligned perturbation directions. We then propose alignment-based fusion rules on a bank of public models to improve transfer across scales. Across six held-out targets and three seeds, fusion raises the mean ASR over a single D3-9B source from 12.9\% to 27.3\% on Hateful Memes, 20.1\% to 48.7\% on FinMME, 13.6\% to 39.6\% on KIE, and 21.0\% to 52.1\% on DecisionRobust. We also evaluate the model-bank attack on two commercial APIs, including Jev. Adversarial training mitigates model-bank attacks within the training domain, whereas its effects on other domains are smaller and less consistent, underscoring the need for lineage-aware defenses for private decision models.
  Keywords: AI Safety, Jev, System One Models, Adversarial Attacks, Red Teaming

### 9. BiSeek: Repurposing Generative Video--Language Models for Fine-Grained Perception

[Read Paper](https://huggingface.co/papers/2612.20721)

Fine-grained video perception requires language understanding to be associated with specific times and regions. Generative video--language models provide semantic context through autoregressive response states, while their native video positions retain temporal and spatial indices. Under a video-first input order, however, causal attention prevents these visual positions from incorporating the subsequent instruction. We introduce BiSeek, which brings language conditioning into native video states through the joint design of bidirectional contextualization and structure-preserving readouts. The encoder allows video and query positions to integrate the complete input before prediction. The readouts use unit boundaries for temporal extent, time-addressed spatial patches for box geometry, and query--boundary conditions for mask-set prediction with independently encoded image features. All output times reuse one backbone encoding of the video--query pair, without an intermediate generated response. BiSeek achieves strong results on Charades-TimeLens and leads the listed comparisons on ReVOS and GroundMoRe.

### 10. LiveSpace: Online Spatial Memory and Real-Time Reasoning for Streaming Spatial Intelligence

[Read Paper](https://huggingface.co/papers/2612.18693)

LiveSpace is a training-free framework that incrementally builds online spatial memory from continuous video and uses query-aware plan-retrieve-answer with a frozen MLLM to answer spatial questions accurately and with low latency.
