---
layout: post
title: "Daily AI Research Papers - Tuesday, December 22, 2026"
date: 2026-12-22
---

Keywords: language model agents, multi-agent systems, self-managing agent teams, orchestrator-led teams, fixed-size decentralized teams, shared context, ProgramBench, SWE-sweep

---

### 1. Self-Managing Agent Teams Achieve Collective Intelligence

[Read Paper](https://huggingface.co/papers/2612.34628)

Self-managing language model agent teams that collectively organize roles and shared context outperform independent, orchestrator-led, and fixed decentralized teams and can build an SMT solver that beats competition winners.

### 2. CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery

[Read Paper](https://huggingface.co/papers/2612.18102)

A controllable, realistic benchmark of synthesized vulnerabilities across real open-source projects evaluates LLM agents on repository-level vulnerability discovery and exposes bottlenecks in exploration, identification, and exhaustiveness.

### 3. Ichnia: From General to Medical Deep Research

[Read Paper](https://huggingface.co/papers/2612.34550)

Ichnia is a family of 35B-A3B agents for general and medical deep research that maintain structured research states and are trained with supervised fine-tuning and reinforcement learning to improve evidence synthesis and guideline revision.

### 4. Keep Moving, Robot

[Read Paper](https://huggingface.co/papers/2612.35234)

AsyncRUA is an asynchronous framework for vision-language robot-use agents that uses speculative forecasting, command correction, and motion blending to improve motion continuity and smoothness while maintaining comparable success rates.

### 5. Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality

[Read Paper](https://huggingface.co/papers/2612.33656)

A unified LLM-judged evaluation protocol and a 193M-pair semantically curated dataset enable code retrieval embedding models to outperform larger baselines.

### 6. CoSiT: Construct, Simulate, and Transfer for Real-to-Sim-to-Real Robot Manipulation

[Read Paper](https://huggingface.co/papers/2612.34071)

A real-to-sim-to-real framework uses a vision-language agent and an autoregressive video diffusion renderer to generate photorealistic simulated experience, improving real-robot policy execution by reducing action segments and active execution time.

### 7. LLScenes: A Dataset of High-Fidelity 3D Scenes Modeled Agentically from Real-World Scans

[Read Paper](https://huggingface.co/papers/2612.34577)

We present LLScenes, a collection of editable 3D scenes reconstructed from images of real environments. The models reproduce the captured views and provide a starting point for physical simulation. The first release includes 1,000 outdoor scenes from DL3DV and 1,000 indoor scenes from ScanNet++. For each scene, a coding agent estimates the layout from multiple views and writes Python code to construct the geometry, assign materials, and set up lighting. It then renders the scene from the original camera viewpoints and compares the results with the source images to guide further revisions. We review every scene manually before release. Each Blender project preserves the camera trajectory alongside the geometry, materials, and lighting. Users can edit individual objects, add joints and physical properties, and render the resulting changes from the original viewpoints.

### 8. SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

[Read Paper](https://huggingface.co/papers/2612.29342)

While robot-use agents (RUAs) generalize broadly across tasks but run slowly, world-action models (WAMs) are better suited for fast, domain-specific execution. Yet recent WAMs rely on multi-billion-parameter pretrained video or vision-language backbones, incurring heavy inference latency that hinders high-frequency closed-loop control on consumer GPUs. To find the most efficient form of a WAM, we present SwiftWAM (and its low-latency asynchronous variant SwiftWAM-Async), a minimal latent flow-matching WAM trained from scratch on frozen compact visual features. At each step, SwiftWAM advances dense near-term and sparse far-horizon slots with a single rolling denoising step and passes only the near-term plan to a language-blind inverse dynamics model (IDM), while natively supporting feature canonicalization and full-episode memory. On RoboTwin 2.0 C2R, SwiftWAM outperforms matched from-scratch baselines across clean, 2D-augmented, and same-trajectory 3D re-rendered protocols, reaching 78.7% average and surpassing several multi-billion pretrained models (including π_{0.5} fine-tuned on the same 3D re-rendered data). Across the LIBERO family, a 0.85B SwiftWAM outperforms all standard-trained pretrained models on natural-language paraphrasing without paraphrase augmentation (80.7%), matches or surpasses the 12.4B Fast-WAM across visual perturbation, relayout, and paraphrase suites, and reaches 97.1% on LIBERO-Para with SwiftWAM-Async. With full-episode history, a 55M-WM SwiftWAM reaches 66.4% on MIKASA-Robo-VLA hidden-cue tasks, outperforming the memory-augmented MME-VLA baseline (21.0%). Deployed on a single RTX 4090, a 0.63B SwiftWAM-Async runs closed-loop at 15-30 Hz, smoothly completing long-horizon manipulation tasks.

### 9. Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges

[Read Paper](https://huggingface.co/papers/2612.31362)

The pursuit of spatial intelligence, i.e., enabling agents to perceive, represent, reason about, and act within complex environments, is a foundational pillar on the path toward Artificial General Intelligence (AGI). From embodied perception to multimodal understanding and interactive world modeling, spatial intelligence spans a broad range of research domains and applications. This handbook offers a systematic and forward-looking overview of spatial intelligence, bridging insights across computer vision, natural language processing, 3D/4D modeling, robotics, and cognitive reasoning. We organize it into five parts. Part I motivates why spatial intelligence matters now, traces how the representation of space has evolved, and gives a working definition. Part II lays the groundwork in Spatially Aware Representation, where we study representations across single modalities (2D, 3D, 4D, language, audio, etc.) and their cross-modal alignment. Part III follows the full pipeline from Perception to Generation, including perception (e.g., detection, segmentation), reasoning (e.g., symbolic, geometric, LLM-driven), and generation (e.g., scene, video, world synthesis). Part IV turns to Applications, spanning embodied agents, virtual/augmented realities, geo-spatial systems, biomedical domains, intelligent assistants, and further fields such as construction, sports, and cultural heritage. Finally, Part V, Discussions and Futures, examines what spatial intelligence requires and discusses research gaps, benchmarking, and directions for real-world deployment. By synthesizing principles from AI, cognitive science, and spatial computing, this handbook aims to serve as both a reference for researchers and a practical guide for developers. We hope it inspires work toward building agents and systems that are spatially aware, robustly generalizable, and deeply grounded in real-world interactions.

### 10. Intellect-4

[Read Paper](https://huggingface.co/papers/2612.35428)

How well open-weight models handle long-running agentic work depends on co-designing post-training data, environments, agent harnesses, and reinforcement learning (RL) infrastructure. We present INTELLECT-4, a 284B-parameter Mixture-of-Experts model post-trained from DeepSeek-V4-Flash-Base on a single unified stack spanning data generation, supervised fine-tuning, asynchronous RL (1,130 steps, 9.5 days on 456 B200 GPUs), and evaluation. We open-source the model weights on Hugging Face alongside the core stack: prime-rl, verifiers, and prime-agent. We train INTELLECT-4 in prime-agent, so it operates natively as a recursive language model (RLM): writing Python in a persistent kernel, calling tools from code, compacting context beyond the context window, and delegating subtasks to sub-agents. Across 14 agentic benchmarks covering coding, knowledge work, and frontier environments, INTELLECT-4 outperforms DeepSeek-V4-Flash-0731 (post-trained from the same base model) on 13 of 14 suites, ranks first overall and on seven individual suites among six evaluated open-weight models, and defines the overall score-versus-inference-cost Pareto frontier. In cross-harness evaluations holding INTELLECT-4 weights fixed, model-harness co-training pays off directly: running natively as an RLM inside prime-agent places INTELLECT-4 at the top of the pass-rate versus cost frontier over external harnesses.
