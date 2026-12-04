---
layout: post
title: "Daily AI Research Papers - Friday, December 04, 2026"
date: 2026-12-04
---

Keywords: multimodal large language models (MLLMs), embodied agents, frontier MLLMs, interactive 3D escape-room benchmark, trajectory diagnostics, evidence-grounded memory architecture, CoordMem, memory curation

---

### 1. Time to Ground: Can GUI Grounding Match Human Efficiency?

[Read Paper](https://huggingface.co/papers/2611.41659)

GUI tasks require repeated visual grounding, whose efficiency is key to completion time. Efficiency relative to humans matters for agents' practical value and adoption. High-performing agents often pursue accuracy through extended reasoning, zooming, and cropping at substantial latency costs, yet this trade-off lacks systematic human-referenced evaluation. We introduce ScreenSpot-Efficiency (SS-E), the most comprehensive GUI grounding efficiency benchmark to date. Its 9,160 tasks from real screen recordings span 36 scenario types across diverse devices, covering the vast majority of everyday work and life scenarios. These tasks cover routine grounding for fast localization in common operations and time-sensitive grounding for timely responses to interface changes and other participants' actions. We annotate every task in SS-E and 4 influential grounding benchmarks with human expert completion times. We propose Human-referenced Grounding Accuracy-Time Efficiency (H-GATE), a metric jointly evaluating accuracy and latency against per-task references. Our evaluation spans 5 benchmarks, 7 GPU types, 14 model families, 38 models, and 87 inference configurations. State-of-the-art agents approach human expert efficiency on simple tasks, yet all evaluated agents lag substantially behind on tasks involving small targets, complex interfaces, and stringent response-time requirements, as in SS-E. Extended reasoning and zooming generally reduce efficiency. Moderate reductions in visual-token budgets improve efficiency for some models. Some reduced budgets increase latency relative to the default setting, while aggressive reductions sharply lower grounding accuracy. The most efficient model varies across hardware, and mixture-of-experts models show strong efficiency potential. SS-E and H-GATE support human-referenced efficiency evaluation and guide the development of accurate, responsive GUI agents.

### 2. PuzzleMixEscape: Let Multimodal Large Language Models Explore, Think, and Act

[Read Paper](https://huggingface.co/papers/2612.00725)

PuzzleMixEscape is an interactive 3D escape-room benchmark that reveals frontier multimodal large language models struggle with long-horizon exploration and multi-stage reasoning, and CoordMem, an evidence-grounded memory architecture, improves performance by selectively surfacing task-relevant context.

### 3. Recurloop Transformer: Superposition Across Depth and Tokens

[Read Paper](https://huggingface.co/papers/2612.03907)

Scaling large language models has relied on growing parameters, data, and compute together, leaving open how far efficiency can be pushed at fixed parameter count, in both finite-data and fresh-data regimes. A natural route is superposition, reusing shared weights for multiple computation steps along the two orthogonal dimensions of autoregressive modeling. Vertical depth loops iterate shared layers within each token, while horizontal cross-token loops pass each position's final state to the next token. Unifying both promises compounding gains, yet naive single-stream composition creates a representational conflict between token identity and carried history, trailing a plain Looped baseline at matched compute. Guided by ablations and mechanistic analysis, we introduce the Recurloop Transformer, combining gated RMS-rescaled feedback, asymmetric two-stream multiplexing, and a periodic multi-pass schedule, where preserving an unperturbed token pathway enables cleaner information fusion between current tokens and carried history. Across 113M-1.3B parameters, Recurloop outperforms standard and looped baselines at every scale under matched tokens and FLOPs, delivering up to 2.39x FLOP efficiency (2.0x without data repetition), higher effective dense capacity, and 1.64x-1.85x H100 wall-clock training speedups. At 1.3B, Recurloop also achieves substantially stronger entity tracking and scratchpad-free code execution while surpassing Qwen3.5-2B-Base on the ten-task mean and all four math and coding benchmarks. Full-prefix decoding with Parallel KV caching aligns inference with training, adding +7.6 points at 1.3B while retaining 87%-93% of single-pass decode speed. We release all models, data, and code.

### 4. Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky

[Read Paper](https://huggingface.co/papers/2612.05086)

Simulating a hypothetical scenario in a real city requires more than rendering it: one must determine what the scenario implies at that location, and where and from what height to observe it. A flood spreading across a district is best seen from above; a tree falling onto a street, from the ground. A recent real-city world model, Seoul World Model (SWM1), renders long-range videos across Seoul from retrieved street-view images, but it leaves these decisions to user-specified text prompts and camera paths, and it observes the city only from street level. To mitigate these limitations, we present Seoul World Model 2 (SWM2), an agentic world simulator that makes these decisions from a natural-language query and observes the city from street level to aerial views. Its agentic workflow derives scenario constraints from terrain, building, and other geospatial records, and plans a camera route at the altitude the scenario calls for. It then edits the retrieved references into a simulation draft that shows the scenario's extent and progression while preserving the surrounding cityscape, and the world model synthesizes the dynamics between these states. To observe the city from above, we synthesize flight videos from sparse aerial panoramas. The world model is trained jointly on aerial and street-level videos, with camera motion normalized to a shared scale so that the same camera control applies at both altitudes. SWM2 reduces street-level FVD by 27.3% and aerial camera error by 65.9% relative to SWM1. It also achieves the best simulation performance among the evaluated video world models and video editing models.

### 5. Agentic Geometric Perception

[Read Paper](https://huggingface.co/papers/2612.06322)

An AI agent that writes and executes sample-specific programs at test time improves geometric perception tasks such as pose estimation, point tracking, and view synthesis without task-specific training.

### 6. AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression

[Read Paper](https://huggingface.co/papers/2612.05524)

AnyFlow 2.0 uses distributional trajectory regression to jointly apply trajectory and distribution supervision on the same on-policy student states, improving diversity and stability in few-step diffusion distillation and achieving state-of-the-art data-free distillation across image, video, and omnimodal models.

### 7. From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training

[Read Paper](https://huggingface.co/papers/2612.05163)

Embodied agents must acquire and interpret visual evidence to act reliably in changing environments. While perception and spatial tools can supply such evidence, effective use requires learning when to invoke them, how to combine their outputs, and how to respond to execution feedback. We introduce EviPilot, a VLM trained through a unified code-based harness that connects visual reasoning and environment interaction. A persistent Python workspace enables the model to compose tools, compute over their outputs, and reuse intermediate results. Training combines cold-start supervised fine-tuning with agentic reinforcement learning guided by verifiable answer rewards. Visual inputs remain fixed during training, but reasoning is interactive: the model executes code, inspects feedback, and revises its computations. The resulting policy transfers to VIGIL and EmbodiedBench without simulator rollouts during post-training. Across 12 visual benchmarks and closed-loop embodied evaluations, EviPilot improves results over the base VLM using the same harness. Trajectory analyses reveal task-dependent tool use, feedback-guided revision, and evidence acquisition from updated observations. Additional RL on VIGIL training tasks further improves performance. These results establish visual-question training as a practical route to learning evidence-use capabilities for embodied execution.

### 8. USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation

[Read Paper](https://huggingface.co/papers/2612.03411)

Simulation-ready everyday objects are essential for robot learning in simulation, where policies must handle objects that combine physically different parts. Existing generators cannot give every part of an object its own physical model. Even with the right physical models, an asset often fails to simulate stably, and prior methods repair it by simulating each object separately, so a fix found for one object does not help the next. To address these limitations, we introduce USDCraft v2, which formulates everyday-object generation as self-improving physics-typed programmatic modeling with a coding agent. We build a self-improving loop that keeps every fix for a simulation failure in the harness system, where it improves the generation of all later objects. The loop improves three modules of this system, namely stability rules that set the solver parameters of each part from its material and geometry, simulation-free validation that statically checks the physical validity of each edit, and in-simulation validation, which the loop runs on development assets under a library of everyday actions. To represent everyday objects, the agent writes an executable part program in which every part is typed as a rigid body, rod, shell or volume, and the parts are joined by couplings. We further build DailyAct, a benchmark that tests the stability and function of generated assets under everyday actions. Experiments show that USDCraft v2 generates more stable and functional objects than prior generators, and that policies trained in simulation on our generated deformable objects transfer successfully to a real robot. We also test the self-improving loop on deformable objects and liquids, and show that the improvements the agent makes by itself carry over to objects it has not seen.

### 9. Grounded Policy Learning for Computer Use Agents

[Read Paper](https://huggingface.co/papers/2612.04357)

Grounded Policy Learning uses reinforcement learning with counterfactual screen pairs to make computer-use agents ground their actions in the current screen, improving task success and screen sensitivity.

### 10. WBench-Long: Benchmarking Interactive World Models from Minute to Hour

[Read Paper](https://huggingface.co/papers/2612.05396)

A long-duration benchmark for interactive world models shows that sustained navigation control and spatial memory degrade over hour-long sessions, with many models losing turn direction and revisit success as intervals grow.
