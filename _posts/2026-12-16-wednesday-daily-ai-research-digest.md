---
layout: post
title: "Daily AI Research Papers - Wednesday, December 16, 2026"
date: 2026-12-16
---

Keywords: visual encoders, latent prediction, 360° panoramic geometry, equirectangular grid, ray correspondence, 360°-JEPA, momentum-teacher representations, continuous embeddings

---

### 1. 360°-JEPA: Latent Prediction Is All You Need

[Read Paper](https://huggingface.co/papers/2612.22573)

A simple latent-prediction objective adapts frozen pretrained visual encoders to 360° panoramas, improving geometric and semantic performance without changing inference cost.

### 2. Just-in-Time Worlds: An Agentic World Model That Grows Where You Go

[Read Paper](https://huggingface.co/papers/2612.22951)

JiT-World connects coding agents and a streaming video model through 2D boxes to enable on-demand, persistent, and continuously evolving interactive worlds without costly 3D annotations.

### 3. AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue

[Read Paper](https://huggingface.co/papers/2612.11004)

AV-DuplexBench provides a unified full-duplex audio-visual benchmark evaluating whether assistants should change or preserve behavior across speaking/silent states and audio/visual cues, while revealing gaps in current real-time systems.

### 4. Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation

[Read Paper](https://huggingface.co/papers/2612.24800)

Sustaining self-evolving post-training hinges less on training execution than on whether evaluation continuously surfaces genuine capability gaps, as static, exposed benchmarks saturate quickly and invite overfitting or rubric gaming. We present  1.0, an open-source framework built on a dual-loop architecture that pairs model optimization with dynamic capability observation. While observation continuously steers training priorities, its evaluation component, Sage Atlas, evolves independently of training feedback to prevent leakage and gaming. Specifically, Sage Atlas shifts evaluation from fixed tests to dynamic item banks, from single benchmarks to capability matrices, and from white-box exposure to black-box isolation, backed by causal consistency checks, fixed anchors, and versioned archival. On the execution side,  turns diagnostics into iterative updates via experiment-tree memory, strict data gates, and cross-round skill distillation. Applied to a 35B-parameter MoE model (3B active), Sage-Evolve-35B-A3B outperforms multi-generation baselines, with gains transferring strongly to public benchmarks---reaching 97.8 on RULER 128K, 95.8 on MRCR v2 256K, and 84.2 on IFBench.

### 5. InnovatorVL-v2: A Multimodal Large Language Model for Scientific Discovery and Industry

[Read Paper](https://huggingface.co/papers/2612.21257)

We introduce InnovatorVL-v2, a dense 9B-parameter multimodal model built on Qwen3.5-9B-Base that strengthens both general and scientific understanding through a training pipeline centred on systematic curation of public multimodal corpora. The training pipeline combines data selection, instruction synthesis, mixture optimisation, and token-level credit assignment. Recursive self-improvement guides data scoring and retention-range search for continued pre-training. For supervised fine-tuning, failure-guided synthesis creates evidence-grounded instructions for problem types identified from development-set errors. Accepted synthetic examples are combined with original instructions before joint selection using the same curation procedure. Rank-based mixture optimisation then adapts MergeMix's model-merging proxy to select proportions for the retained data using within-benchmark ranks. For reinforcement learning, we introduce Visual Evidence-Calibrated Reinforcement Learning (VEC-RL), which applies Outcome-Conditioned Visual Credit (OVC) to redistribute sequence-level advantages across tokens. Across 22 benchmarks, InnovatorVL-v2 achieves average scores of 80.18, 59.71, and 61.56 in general, scientific, and spatial understanding, respectively, leading all compared baselines in every category. Relative to Qwen3.5-9B, InnovatorVL-v2 improves general and scientific averages by 3.32 and 17.70 points, respectively, and outperforms it on 21 of the 22 benchmarks.

### 6. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation

[Read Paper](https://huggingface.co/papers/2612.13532)

A large-scale vision-tactile-language-action dataset and a hierarchical visuo-tactile world action model with tactile feedback at execution and prediction levels improve real-world manipulation success, robustness, and generalization.

### 7. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future

[Read Paper](https://huggingface.co/papers/2612.24999)

Dexterous manipulation systems can be organized into task decision-making, motion generation, and contact execution layers, with contact execution and contact data emerging as the key bottleneck for future progress.

### 8. Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models

[Read Paper](https://huggingface.co/papers/2612.15996)

EE-VLA assigns lightweight visual experts to additional camera views, producing compact tokens for action generation and reducing computation while matching or improving robotic manipulation performance.

### 9. Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling

[Read Paper](https://huggingface.co/papers/2612.20844)

Delta-Softmax Attention uses thresholded cosine erasure and page-aligned positional mechanisms to enable efficient long-context memory removal, improved test-time scaling, and frozen-model adaptation with minimal added parameters.

### 10. Connecting the Dots: Turning Video Collections into Illustrated Learning Reports

[Read Paper](https://huggingface.co/papers/2612.21700)

Video understanding systems answer questions about individual videos and retrieve evidence across large collections. Learning from educational collections requires coherent, illustrated resources that connect dispersed knowledge. Generating such reports presents two challenges: organizing this dispersed knowledge and recovering fine-grained visual evidence, such as boardwork and example explanations. To address these challenges, we introduce Educational Video Agent (EVA), a multimodal deep research framework with two complementary agents. The Memorizer dynamically synthesizes concepts, derivations, and examples scattered across videos into a source-linked hierarchy that serves as both a knowledge memory and an evolving report outline. Guided by this memory, the Researcher generates the report while selectively revisiting original video segments and frames to recover fine-grained visual evidence missing from the memory. To evaluate this task, we introduce Video2ReportBench, comprising 240 educational video collections with independently constructed, source-localized knowledge references and exam questions. On Video2ReportBench, EVA achieves 100.0%, 90.9%, and 73.1% overall preference over adapted STORM, AutoSurvey, and WebWeaver, respectively. Shared memory boosts knowledge coverage by +6.18 percentage points, and up to +10.36 pp on highly complementary collections, while transferring across writer models. Just-intime source inspection and visual presentation earn 64.6% and 93.9% preference over their respective ablations. Across 14 model readers, reports generated with memory improve average exam accuracy by 7.14 percentage points over reports generated without memory.
