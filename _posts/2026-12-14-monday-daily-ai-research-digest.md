---
layout: post
title: "Daily AI Research Papers - Monday, December 14, 2026"
date: 2026-12-14
---

Keywords: reinforcement learning, proactive streaming video interaction, streaming video models, duplex architecture, candidate answer generation, shared visual features, temporal notification module, request-level sequence supervision

---

### 1. Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces

[Read Paper](https://huggingface.co/papers/2612.18627)

Robot-use agents (RUAs) built on large proprietary vision-language models (VLMs) generalize beyond specialist visuomotor policies, yet remain too slow for real-time control due to remote APIs, verbose chain-of-thought (CoT) code, and growing visual histories. Compact open-weight VLMs run far faster but lag sharply on manipulation, while direct training over unconstrained coding obscures what drives generalist control. We study the action-and-feedback layer between a VLM and robot hardware, termed the Agent-Robot Interface (ARI), and uncover a bias-variance trade-off. Missing primitives or closed-loop feedback cause approximation bias, whereas redundant APIs and unconstrained coding inflate finite-data learning variance. Balancing both reveals an inverted-U effect of ARIs favoring a Minimal-Complete ARI (Min ARI) regime near expressivity saturation. Within this regime, manipulation reduces to core primitives governed by semantic-spatial grounding, 3D relative motion, and closed-loop self-correction, enabling zero-shot transfer to unseen benchmarks and physical robots. Guided by these findings, we introduce Lento 1.0, an open-weight RUA built on Qwen3.8-27B at a concrete Min ARI via pure-simulation closed-loop SFT on 6.6k trajectories without RL or real-robot data. Lento internalizes all three capabilities without explicit CoT over compact structured inputs and outputs. At runtime, RUAInfer combines cloud and cloud-edge acceleration to cut turn-to-turn latency. Across eight simulation benchmarks spanning four seen and six unseen splits, six general multimodal benchmarks, and three physical robots covering cluttered manipulation, disturbance recovery, and unseen tasks such as Sudoku, Lento outperforms open-weight RUAs and approaches GPT-6 Astra while preserving general knowledge, achieving 0.89s network-excluded real-world end-to-end latency, over 10x faster than GPT-6 Astra.

### 2. StreamJIT: Duplex inference for Timely Proactive Video Interaction

[Read Paper](https://huggingface.co/papers/2612.15490)

StreamJIT decouples answer preparation from notification delivery using a duplex architecture and temporal notification module to enable low-latency proactive streaming video monitoring, improving request fulfillment rate over a Qwen3-VL-4B-Instruct baseline.

### 3. WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models

[Read Paper](https://huggingface.co/papers/2612.18324)

WaveRL is a reinforcement learning framework that uses waveforms as a common interface to distill expressive speech generation from specialized TTS models into large audio language models without shared speech vocabularies or token alignment.

### 4. Vibrics: Evaluating, Diagnosing, and Refining Video Generation Pipelines

[Read Paper](https://huggingface.co/papers/2612.12662)

Evaluating video generation pipelines requires assessing both the quality of generated videos and how user requirements are preserved and realized across pipeline stages. Existing evaluators focus largely on final outputs, often overlooking fine-grained requirements and offering limited insight into pipeline failures. We introduce Vibrics, a unified framework that constructs request-specific rubrics from original requests and reference media and freezes them before examining candidates for scoring. A Judge Agent adaptively gathers evidence to assess criteria across rewritten prompts, available process traces, and generated videos. Video assessments yield Fulfillment (request satisfaction), Craft (visual quality), and their combined Utility. Informed by our analysis of human aesthetic preferences, the agent integrates criterion-level findings and audiovisual evidence into holistic judgments. Cross-stage assessments distinguish requirements lost during rewriting from those retained in the prompt but unrealized in the video. We construct Vibrics-Bench, crossing five prompt sources with five video generators across 240 open-ended requests covering 6,000 videos. Across 120 requests, Vibrics achieves 74.7% mean ordering accuracy against expert judgments. Human preferences extend beyond aggregate attribute ratings. Rubric-guided evaluation reduces repeated-score standard deviation from 0.48 to 0.13. Human and automatic evaluations reveal generator-dependent rewriting gains and larger average changes in Fulfillment than Craft. Finally, Vibrics-Refine uses criterion-level diagnoses to revise production plans and prompts, targeting unmet requirements while aiming to preserve successful elements. In five-way expert comparisons of regenerated videos, it achieves a first-place share of 54.4%, more than three times the 17.1% achieved by VISTA.

### 5. Harnessing Intact Semantic Representation for Discrete Visual Generation

[Read Paper](https://huggingface.co/papers/2612.03282)

Discrete diffusion for visual generation offers a promising path toward unified multimodal modeling through its compatibility with language models and efficient parallel sampling. However, its image generation quality still lags behind continuous diffusion models. Recent advances in continuous diffusion have leveraged semantic priors from pretrained visual encoders to improve generation quality, yet their potential remains underexploited in discrete diffusion. In this paper, we propose Intact Semantic Representation-Guided Discrete Diffusion (IRD), a framework that jointly generates semantic representations and reconstruction-oriented image latents, leveraging high-level semantic guidance while preserving low-level image details. We observe that vanilla joint modeling can predict meaningful semantic information even at early denoising stages, yet progressive unmasking in discrete diffusion retains only a subset of predicted tokens, preventing complete semantic information from being carried forward and hindering generation quality. To overcome the limitation of incomplete propagation, we introduce a dedicated self-conditioning mechanism, which reuses previous-step uncommitted predictions to provide intact semantic guidance throughout the denoising process. Experiments on class-conditional ImageNet 256x256 demonstrate that IRD achieves a state-of-the-art FID of 1.17 among discrete diffusion methods, delivering generation quality comparable to leading continuous diffusion models. Code will be publicly available at https://github.com/yuemingPAN/IRD.

### 6. AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization

[Read Paper](https://huggingface.co/papers/2612.12533)

AnyTool-Agent uses API specifications and sandbox execution to synthesize verified tool-use tasks and optimize policies with execution-grounded action scoring, improving adaptation to new API ecosystems.

### 7. Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps

[Read Paper](https://huggingface.co/papers/2612.18631)

Unbiased random-feature linearization of causal softmax attention incurs exponentially growing kernel-approximation errors that can degrade downstream performance without additional training.

### 8. Practice to Recover, Learn to Practice: Recursive Self-Improvement of Assembly Recovery through Real-to-Sim Practice

[Read Paper](https://huggingface.co/papers/2612.18043)

Precision assembly can leave parts tilted or partially seated even when visual observations suggest success. Learning to recover requires practice that captures these physical failures and adapts to the robot's changing capabilities. We present RePract, a real-to-sim-to-real framework that couples recovery skill learning with adaptive practice generation. Starting from a frozen nominal assembly program, RePract uses laser inspection to identify geometric deviations and collect deployment failure records. These records guide the selection of simulation models whose rollouts reproduce the observed failure classes. Executing the nominal program from perturbed layouts in the selected models generates recovery states, with practice prioritizing those the current recovery program cannot solve. Independent coding agents refine candidate recovery programs, and held-out simulation states select the program for the next round. RePract then updates the practice generator: recovery gains in simulation and reductions in corresponding deployment failures jointly guide simulation model sampling, while remaining failure frequencies determine practice allocation. This practice to recover, learn to practice loop connects recovery improvement with adaptation of the experience used for subsequent learning. Across six precision assembly tasks, RePract achieves 71.7% success in sim-to-sim evaluation from Isaac Sim to MuJoCo, compared with 52.3% for the strongest baseline. On physical robots, one round of recovery practice achieves 8/10 successes on Gear Mesh Insertion and 10/10 on Dual-Shaft Cover Assembly.

### 9. Action-Conditioned Video World Model as a Generalist Robotic Data Platform

[Read Paper](https://huggingface.co/papers/2612.18985)

An action-conditioned video world model is adapted into a robotic data platform that generates audited clips with commanded actions and provenance, improving video quality and action-following while supporting pretraining and task fine-tuning.

### 10. MolParser-2-Evolving: A Self-Evolving OCSR System without Human Annotation

[Read Paper](https://huggingface.co/papers/2612.18167)

The growing use of AI agents in scientific literature analysis increases the need for optical chemical structure recognition (OCSR) that reliably converts molecular diagrams into machine-readable representations. MolParser has enabled large-scale, low-cost, and accurate end-to-end recognition of chemical structures in real-world literature, while E-SMILES has broadened the range of representable molecules and Markush structures. Nevertheless, substantial challenges remain at the boundaries of both representation and recognition. Complex stereochemical configurations often require interpretation beyond local atom--bond extraction, and intricate Markush structures can exceed the expressive capacity of existing representations. These cases also make training data increasingly difficult to annotate because conventional chemical drawing tools impose representational constraints, and tracing a source diagram does not necessarily recover its intended stereochemistry. We present MolParser-2-Evolving (abbreviated as MolParser-2-Evo), a self-evolving OCSR system that jointly advances molecular representation, training data, and recognition without additional human annotation. The system uses large-scale inference over scientific literature to identify challenging cases, guiding the evolution of E-SMILES and the iterative refinement of training data and models. This coupled process expands the space of encodable structures while improving recognition within it. MolParser-2-Evo aims to reduce reliance on manual annotation and drawing-tool development while advancing OCSR for complex stereochemical and Markush structures. API usage is documented on https://github.com/dptech-corp/MolParser#commercial-api.
