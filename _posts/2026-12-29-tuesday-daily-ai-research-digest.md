---
layout: post
title: "Daily AI Research Papers - Tuesday, December 29, 2026"
date: 2026-12-29
---

Keywords: multi-robot manipulation, decentralized policies, centralized policies, joint action generation, shared predictive Brain, Action Experts, language instruction, future multi-view 3D features

---

### 1. LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex

[Read Paper](https://huggingface.co/papers/2612.44721)

We introduce LLaDA3.0-Live, an open-source full-duplex speech-to-speech model integrating a streaming audio encoder, a 7.9B mixture-of-experts language backbone Thinker (1.3B active), and an expressive streaming audio decoder (Talker). Designed for real-time interaction, it aligns perception, generation, and delegation along a unified causal timeline to handle pauses, backchannels, and interruptions. For advanced delegation such as search and computer-use agents, it decouples dialogue from background execution and information integration. To reduce latency, Thinker jointly optimizes autoregressive and block diffusion objectives in a shared backbone for self-speculative decoding, while Talker achieves ~10~ms first-frame latency with fine-grained control over prosody, emotion, dialects, and paralinguistics. LLaDA3.0-Live scores 94.3 on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark (600~ms interruption and 990~ms resumption latencies) and 53 on Full-Duplex-Bench v3, while surpassing GPT-Realtime-2 in streaming speech synthesis quality.

### 2. Look Ahead Together, Act Locally: Learning a Shared Predictive Brain for Multi-Robot Manipulation

[Read Paper](https://huggingface.co/papers/2612.45387)

A multi-robot manipulation framework separates coordination from control using a shared predictive Brain that aligns with future multi-view 3D features and guides independently adapted single-robot Action Experts, achieving high success while preserving modularity.

### 3. TerraWeld: Persistent 3D Worlds from Imperfect Generated Views

[Read Paper](https://huggingface.co/papers/2612.42213)

World generation requires high-quality novel views as well as persistent 3D reconstructions that preserve scene structure and texture detail at novel viewpoints. We present TerraWeld, which reconstructs persistent 3D Gaussian scenes from sparse generated panoramas by first building a geometric scaffold and then welding visual details into it one location at a time. We refine geometry predicted by a camera-conditioned feed-forward 3D reconstruction model through patch-wise depth alignment (TerraAlign) to reduce cross-view surface separation and establish a coherent scene scaffold. A tailored feed-forward Gaussian predictor (TerraInit) then initializes scene attributes to improve rendering at novel viewpoints while preserving the recovered geometry. For scene refinement, our location-wise scene-welding strategy (3D Spot-Welding) samples scene locations one at a time. At each location, we render directional views spanning the surroundings and restore them with a single-step, reference-conditioned diffusion transformer (TerraFix). We keep the restored targets fixed and perform multiple Gaussian updates to consolidate local texture details before moving on. Experiments on 50 scenes show higher mean visual-quality and aesthetic scores and lower mean tracking and flow-cycle errors than the compared reconstruction baselines. Ablation studies support the roles of depth alignment and learned initialization, while target reuse reduces restoration calls relative to per-step refresh. Project page: https://ealicesora.github.io/TerraWeld/

### 4. Real-Time Computer Use Agents with Asymmetric Self-Play

[Read Paper](https://huggingface.co/papers/2612.41976)

SpeedCUA pairs a fast 4B executor with a 27B supervisor and trains them via collaborative self-play reinforcement learning to complete computer-use tasks more quickly while preserving high success.

### 5. FileMem: Remembering Personal Files at the Right Level of Detail

[Read Paper](https://huggingface.co/papers/2612.42665)

FileMem stores observations at multiple fidelities and selectively inspects source regions to answer claims, improving file retrieval and answer accuracy while reducing unsupported claims and query-time perception.

### 6. Code2Pref: Visual Code as an Interface for Constructing Multimodal Preference

[Read Paper](https://huggingface.co/papers/2612.45136)

Code2Pref uses executable visual code constraints to construct multimodal preference data, improving reward model evaluation and reinforcement learning for text-to-image diffusion models.

### 7. C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration

[Read Paper](https://huggingface.co/papers/2612.44332)

Cross-architecture kernel migration requires both functional correctness and high performance. Adapting to architectural differences often involves repeated profiling, optimization, and validation on target hardware, a feedback-driven process we call Continuous Kernel Evolution. Autonomous coding agents offer a promising path to automating it. Continually refining optimization strategies from hardware feedback under time constraints is a hallmark of intelligence in coding agents, and with objectively measurable migration time, correctness, and speed, continuous kernel evolution provides a natural testbed for assessing this capability. Migrating kernels from NVIDIA GPUs to Huawei's Ascend 910B3 NPUs exemplifies this challenge: moving from NVIDIA's unified SIMT execution model to the Da Vinci architecture's decoupled matrix and vector pipelines, explicit on-chip memory management, and cross-pipeline synchronization requires deep algorithmic re-engineering rather than syntactic translation. To evaluate agents in this setting, we introduce C2A-Kernel-Bench, a benchmark of 115 real-world tasks in which agents start from upstream CUDA or Triton source code, migrating and optimizing kernels on one or multiple Ascend 910B3 NPUs under a fixed wall-clock budget. Evaluating ten frontier models, we find that the four highest-scoring agents reach a first passing implementation in a median of just 10-23% of the budget, and subsequently achieve 2.41x-4.05x geometric-mean speedups over that initial implementation on the tasks they ultimately pass. Yet even among these leading agents with similarly high pass rates (91-97%), final kernel performance varies widely. These findings show that functional correctness is only the starting point: truly capable migration agents must sustain feedback-driven, hardware-aware optimization throughout the remaining budget.

### 8. Learning Transferable Interaction Capabilities in Omni-modal LLMs

[Read Paper](https://huggingface.co/papers/2612.31986)

OmniStream adapts omni-modal large language models to spoken, multi-turn, temporally interleaved multimodal interaction using a data synthesis pipeline and Verified Sampling Fine-Tuning, improving spoken-query understanding and multi-turn interaction across multiple benchmarks.

### 9. Can Image Models Animate on Cue? A Benchmark and Agentic Workflow for GIF Generation

[Read Paper](https://huggingface.co/papers/2612.44940)

GIFGen-Bench evaluates GIF generation from text, images, or GIFs across 19 dimensions, and GIFGen improves scores by planning, cutting, and repairing frames without altering the image model.

### 10. Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents

[Read Paper](https://huggingface.co/papers/2612.41890)

We introduce Chronicle and WavAgentBench, a unified data synthesis, post-training, and evaluation framework for voice agents that coordinate a real-time full-duplex front-brain with an asynchronous generalist back-brain. WavAgentBench comprises 1,007 live sandbox instances (749 single-turn snapshots and 258 end-to-end tasks) across code and generalist domains; through a harness-agnostic design, it enables decoupled evaluation of standalone front-brains, single-harness cross-model generalization, and full system performance across direct chat, local tool use, and asynchronous delegation. For data construction, we build a live-execution closed-loop collection pipeline that decouples offline user behavior specifications encoding task constraints, knowledge boundaries, and dependency-gated nodes from an online agentic user simulator equipped with read-only environment perception, asynchronous timing decisions, and first-person appraisal to generate real-time spoken instructions in live sandboxes, while further exploring a node-free simulated back-brain for low-resource training. We also explore a multi-stage post-training pipeline spanning mixed SFT and online RL, combining Predicate Graph process rewards with Sibling Branching counterfactual replay to address sparse terminal credit assignment, node-criticality differentiation, and fatal delegation error attribution across heterogeneous harnesses. Post-trained models substantially outperform their base models and match frontier closed-source realtime voice models on WavAgentBench while preserving foundational spoken and full-duplex capabilities. Finally, we conduct systematic attribution analyses over trajectory synthesis paradigms, role pools, SFT data composition, harness protocols, and RL mechanisms, and open-source the complete framework, benchmark, data, and model weights.
