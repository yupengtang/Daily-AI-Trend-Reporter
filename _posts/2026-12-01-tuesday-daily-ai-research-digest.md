---
layout: post
title: "Daily AI Research Papers - Tuesday, December 01, 2026"
date: 2026-12-01
---

Keywords: large language model (LLM) agents, external skills, skill repositories, skill search, on-demand skill acquisition, skill-search meta-skill, skill-grounded synthesis pipeline, executable tasks

---

### 1. Skill-Venus: Towards Agent-Oriented Skill Search

[Read Paper](https://huggingface.co/papers/2611.38132)

Skill-Venus enables LLM agents to autonomously search for and load skills during task execution, using synthesized trajectories and a masked contrastive objective to improve end-to-end task scores while reducing skill search calls.

### 2. Mundo: Towards Customizable World Models

[Read Paper](https://huggingface.co/papers/2611.37932)

Mundo is a customizable world model that uses editable scene programs to separate object layout and physical properties from appearance, enabling controllable physical simulation and video generation that improves 3D proxy reconstruction and camera-controlled video generation.

### 3. MarrBench: Can Multimodal Agents Solve Classic Vision Tasks?

[Read Paper](https://huggingface.co/papers/2611.38006)

Multimodal agents increasingly do visual work, yet their vision is evaluated by answering questions about images or by computing results with operators and pretrained models, which credits a stated answer or the tools rather than the agent's own perception. We introduce MarrBench, which poses classic vision tasks to generalist agents under one rule: the image reaches only the model's vision encoder, and the result map must be drawn by a program the agent writes, re-executed without images and scored against hidden ground truth. The suite comprises 54 tasks in eight families: detecting edges and restoring strokes; grouping pixels into parts and instances; separating surfaces, reflectance, and illumination; inferring occluded structure; estimating motion and cross-frame correspondence; restoring warped or degraded images; parsing layouts and graphics; and extracting structures from scientific imagery. Each task is scored by two to five checkpoints with fixed task-specific weights that prioritize the defining pixel geometry of dense outputs. Across ten high-effort multimodal models, Gemini 4 Argon leads with 65.2/100, followed by Claude Opus 5.5 and GPT-6.1 Sol at 60.2. Every model earns 14.0--36.4 points more coarse- than pixel-level credit within the same tasks, so recognition remains substantially easier than pixel delineation.

### 4. Bowerbird: Evolving and Internalizing Behavioral Strategies for Long-Horizon Visual Coding

[Read Paper](https://huggingface.co/papers/2611.37943)

A training framework for multimodal website-building agents combines dense step-level feedback, self-evolving strategies, and strategy internalization to improve task success while reducing token use and interaction turns.

### 5. RoboRecast: Intent-Preserving Demonstration Augmentation via Diagnosis-Driven Optimization

[Read Paper](https://huggingface.co/papers/2611.32622)

Collecting diverse real-world manipulation demonstrations is costly, motivating the use of simulation to augment existing demonstrations for robot policy learning. When objects, layouts, or robots change, transferring motions from a source demonstration can produce behavior that is semantically implausible or physically infeasible in the new setting. We introduce RoboRecast, an agentic optimization framework that preserves the interactions required by the source task while jointly optimizing the simulated scene and robot motion to make those interactions executable in the target setting. When an interaction fails, the agent uses simulation feedback to diagnose the cause, revise the relevant scene or motion parameters, and test whether the revision resolves the failure. This flexibility allows RoboRecast to generate synthetic data from both human and robot demonstrations and to adapt them to new layouts, objects, and robot embodiments. When target demonstrations are available, adding RoboRecast data improves policy success on both real-world single-arm and simulated bimanual tasks. Even without demonstrations in the target configuration, RoboRecast adapts source demonstrations to support policy learning with new objects or robot embodiments.

### 6. ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent

[Read Paper](https://huggingface.co/papers/2611.36517)

Frontier AAA games provide a challenging testbed for artificial general intelligence (AGI), requiring agents to master diverse skills, interact with dynamic environments in real time, and pursue complex objectives over extended temporal horizons. While recent game agents have demonstrated promising capabilities in small-scale games and isolated segments of AAA titles, sustained gameplay remains challenging due to highly state-dependent action semantics and the tension between real-time responsiveness and long-horizon reasoning. To address these challenges, we introduce ZETA (Zeroth Embodied Task Agent), a generalist embodied agent powered by our trained vision-language model, MOSS-ZETA-preview. ZETA adopts a dual-system architecture that decouples fast, reactive control (System 1) from long-horizon reasoning and memory management (System 2), allowing the agent to respond to immediate environmental changes while maintaining persistent task awareness. Furthermore, we introduce a dual-path inference infrastructure that addresses KV cache inconsistency arising from history compression, enabling efficient inference over prolonged interactions. ZETA successfully completes 20 hours of main-story gameplay in Grand Theft Auto V (GTA V) and demonstrates promising cross-game generalization to Grand Theft Auto VI (GTA VI) in live-streamed gameplay. We release our dual-system agent framework and inference infrastructure, with the model weights to follow upon the official model release. As a bonus, we release gameplay trajectories collected by ZETA in GTA VI to facilitate future research on world models.

### 7. EmbodiedBrain: 3D Visual Harness for Embodied Agents

[Read Paper](https://huggingface.co/papers/2611.39655)

EmbodiedBrain is a 3D visual harness that equips vision-language models with a memory bank, joint action space, and pluggable interfaces to support diverse embodied tasks and real-world long-horizon planning without task-specific policy fine-tuning.

### 8. Eidetic Code World Model

[Read Paper](https://huggingface.co/papers/2611.28878)

Executable code can preserve a world's structural layout, yet video renderers frequently alter the appearance of previously visited places once they leave the camera view. We present Paintress, a code-conditioned world model that couples an executable geometric proxy with an independently parameterized 3D Gaussian appearance memory in a shared metric coordinate frame. While the proxy enforces structural and visibility constraints, 3D Gaussians capture the visual realization synthesized by emitted observations. To balance stable incremental fusion with consistent readout, Paintress separates writing from reading: newly emitted frames update a persistent raw Gaussian map under confidence-gated selection, whereas a cloned reader copy is globally refined against the observation archive and rendered with coverage masks to condition generation. We also introduce Expedition-33, a benchmark for generated-appearance retention across 11 static scenes, five route families, and 15, 30, and 60 s target absences (165 settings per system). Excluded from the opening image, targets are synthesized during a shared prefix and scored against each system's own first visit at matched return cameras. Across ten systems (1,650 videos), Paintress achieves 0.1220 ROI-LPIPS, 0.0613 MAE, and 52.12% detail retention (vs. 0.2731, 0.1401, and 10.91% for CWM), with lower discrepancy at 60 s (0.1630) than CWM, AgentGarten, and Lyra 2.0 achieve at 15 s.

### 9. Native Scalable Memory Models with Transformers

[Read Paper](https://huggingface.co/papers/2611.37432)

A hierarchical recurrent memory mechanism enables vision Transformers to scale memory capacity independently, improving video recognition accuracy with compact persistent state and minimal latency overhead.

### 10. Kiln: Asynchronous Flow for Artist Mesh Generation, Editing, and Refinement

[Read Paper](https://huggingface.co/papers/2611.37349)

Kiln is a shape-conditioned framework that combines a spatially addressable mesh variational autoencoder with asynchronous flow matching to generate, locally edit, and refine triangle and quad meshes while preserving topology and controlling vertex count.
