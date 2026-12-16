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

### 4. InnovatorVL-v2: A Multimodal Large Language Model for Scientific Discovery and Industry

[Read Paper](https://huggingface.co/papers/2612.21257)

We introduce InnovatorVL-v2, a dense 9B-parameter multimodal model built on Qwen3.5-9B-Base that strengthens both general and scientific understanding through a training pipeline centred on systematic curation of public multimodal corpora. The training pipeline combines data selection, instruction synthesis, mixture optimisation, and token-level credit assignment. Recursive self-improvement guides data scoring and retention-range search for continued pre-training. For supervised fine-tuning, failure-guided synthesis creates evidence-grounded instructions for problem types identified from development-set errors. Accepted synthetic examples are combined with original instructions before joint selection using the same curation procedure. Rank-based mixture optimisation then adapts MergeMix's model-merging proxy to select proportions for the retained data using within-benchmark ranks. For reinforcement learning, we introduce Visual Evidence-Calibrated Reinforcement Learning (VEC-RL), which applies Outcome-Conditioned Visual Credit (OVC) to redistribute sequence-level advantages across tokens. Across 22 benchmarks, InnovatorVL-v2 achieves average scores of 80.18, 59.71, and 61.56 in general, scientific, and spatial understanding, respectively, leading all compared baselines in every category. Relative to Qwen3.5-9B, InnovatorVL-v2 improves general and scientific averages by 3.32 and 17.70 points, respectively, and outperforms it on 21 of the 22 benchmarks.

### 5. Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation

[Read Paper](https://huggingface.co/papers/2612.24800)

Sustaining self-evolving post-training hinges less on training execution than on whether evaluation continuously surfaces genuine capability gaps, as static, exposed benchmarks saturate quickly and invite overfitting or rubric gaming. We present  1.0, an open-source framework built on a dual-loop architecture that pairs model optimization with dynamic capability observation. While observation continuously steers training priorities, its evaluation component, Sage Atlas, evolves independently of training feedback to prevent leakage and gaming. Specifically, Sage Atlas shifts evaluation from fixed tests to dynamic item banks, from single benchmarks to capability matrices, and from white-box exposure to black-box isolation, backed by causal consistency checks, fixed anchors, and versioned archival. On the execution side,  turns diagnostics into iterative updates via experiment-tree memory, strict data gates, and cross-round skill distillation. Applied to a 35B-parameter MoE model (3B active), Sage-Evolve-35B-A3B outperforms multi-generation baselines, with gains transferring strongly to public benchmarks---reaching 97.8 on RULER 128K, 95.8 on MRCR v2 256K, and 84.2 on IFBench.

### 6. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation

[Read Paper](https://huggingface.co/papers/2612.13532)

A large-scale vision-tactile-language-action dataset and a hierarchical visuo-tactile world action model with tactile feedback at execution and prediction levels improve real-world manipulation success, robustness, and generalization.

### 7. Finding scientific opportunities for artificial intelligence

[Read Paper](https://huggingface.co/papers/2612.23625)

Artificial intelligence (AI) has advanced science largely by addressing predefined tasks, yet identifying where AI could further advance scientific knowledge remains challenging. We developed AI Science Navigator to identify research opportunities in the scientific literature. Across 24,349 question records in 24 fields, most research plans prioritized establishing conditions for learning and validation. Among 5,261 records that met our AI readiness criteria and showed limited AI progress, 47.2% showed substantial progress when all scientific methods were considered. Most literature-supported proposals for AI addressed specific scientific subgoals. Task-specific evidence assembled by AI Science Navigator improved ratings of model-generated research plans. Studies of four questions selected from its candidate list yielded measurable performance gains. Our approach makes scientific target selection a systematic, evidence-informed step in AI-driven discovery.

### 8. Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models

[Read Paper](https://huggingface.co/papers/2612.15996)

EE-VLA assigns lightweight visual experts to additional camera views, producing compact tokens for action generation and reducing computation while matching or improving robotic manipulation performance.

### 9. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future

[Read Paper](https://huggingface.co/papers/2612.24999)

Dexterous manipulation systems can be organized into task decision-making, motion generation, and contact execution layers, with contact execution and contact data emerging as the key bottleneck for future progress.

### 10. Anneal: Hand Pose, Camera Trajectory, and Action Language from a Single World Model for Egocentric Video

[Read Paper](https://huggingface.co/papers/2612.24835)

Scaling dexterous robot manipulation from human egocentric video requires converting raw RGB recordings into frame-aligned supervision: metric 3D poses for both hands and the head camera, paired with per-hand action language on the same timeline. Existing multi-model pipelines chain independent detectors, SLAM, depth estimators, and VLMs that compound occlusion dropouts, scale drift, and cross-modal desynchronization. We present Anneal, a unified egocentric video annotator built by parameter-efficient adaptation of a single frozen Cosmos 3 Mixture-of-Transformers (MoT) world model to predict action language, bimanual 3D hand pose, and metric head-camera trajectory at once across monocular and synchronized stereo RGB streams. Processing a video clip at a time in one pass amortizes the 15.2B backbone into 6.7 s per 16-second clip on one GPU via deterministic single-forward action readout, while bidirectional temporal context and pretrained world priors provide implicit infilling against occlusion without any hand detector. The generation tower regresses continuous 3D hand skeletons and metric camera motion with camera-intrinsics conditioning; the understanding tower emits untimed macro activities interleaved with dual-slot per-hand timelines. Across ARCTIC, HOT3D, and EgoStandard, Anneal achieves 1.000 / 0.992 / 1.000 hand frame accuracy, 15.33 / 15.22 / 9.19 mm penalized 3D pose error (MP-p), and native metric camera trajectories (0.941 / 0.987 arc-length ratio; 14.4 and 13.3 mm translation RPE with lightweight KLT bundle adjustment). We introduce AnnealBench (49 egocentric manipulation clips), where Anneal scores 69.33 overall (+7.47 over unadapted Cosmos 3, comparable to GPT-6.3 Astra at 72.39, with top 0.820 transition precision). Scaling training data to 20,000 hours cuts wrist error by 61% (57.9 to 22.5 mm) and finger error by 48% (12.7 to 6.6 mm) log-linearly without saturation.
