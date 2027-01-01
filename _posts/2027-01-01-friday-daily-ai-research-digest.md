---
layout: post
title: "Daily AI Research Papers - Friday, January 01, 2027"
date: 2027-01-01
---

Keywords: world-action models, WAMs, video generation, video understanding, language grounding, multimodal understanding, self-rewarded video dreaming, test-time self-improvement

---

### 1. DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models

[Read Paper](https://huggingface.co/papers/2612.51192)

A test-time self-improvement framework uses video generation and understanding from world-action models to imagine and select successful future videos for finetuning, improving robotic action generalization to unseen tasks without extra action demonstrations.

### 2. webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?

[Read Paper](https://huggingface.co/papers/2612.44359)

A new execution-based benchmark evaluates whether large language models can reconstruct complete live applications from scratch via black-box interaction, revealing that current frontier models fall short of near-complete reconstruction.

### 3. Reflex-RUA: Fast and Cost-Effective Robot Use Agents via Co-Evolved Wrappers and Mixture-of-Policies

[Read Paper](https://huggingface.co/papers/2612.47935)

Robot Use Agents (RUAs) enable vision-language models (VLMs) to control robots through closed-loop planning, tool use, and verification, but calling a large VLM at every control step is slow and costly. Pairing a frontier VLM (System 2) with a fast action policy (System 1) promises lower runtime and cost, yet existing hierarchical RUAs still face instruction mismatch, frequent and costly VLM verification, and poor failure recovery in novel scenes. To address these issues, we present Reflex-RUA, an efficient hierarchical RUA built on three core designs. First, a fast-slow mixture-of-policies routes routine manipulation to ReflexWAM, a world-action model trained on 1.56M fine-grained subtasks, and switches to a slow VLM-driven 3D-grounded branch for error recovery, stalls, and precision-critical steps. Second, a learnable wrapper of two lightweight VLMs reduces VLM overhead during execution: an advisor supplies in-distribution subtask phrasing to prevent costly retries, while a fast judge monitors execution on the fly and wakes System 2 only when needed. Third, offline recursive co-evolution improves the system iteratively: an external agent diagnoses failures to refine harness strategies and its own diagnosis process, while data flywheels retrain both wrapper models from closed-loop rollouts. Our framework offers two modes: in Reflex-RUA-Turbo, System 2 decides when to use each branch for peak accuracy, whereas Reflex-RUA-Flash defaults to the fast branch and turns to the slow branch only upon execution errors, failures, or stalls. On RoboDojo, Reflex-RUA-Turbo achieves 80.1% success and an 83.5 progress score across all five dimensions, cutting API cost by 86.9% over RoboProbe and by 31.9% over HexaShell. Reflex-RUA-Flash reaches 71.5% success and a 77.6 progress score while cutting API cost by 69.7% and runtime by 31.6% compared to HexaShell.

### 4. MetaEnv: Learning to Build an Agent-Native World

[Read Paper](https://huggingface.co/papers/2612.39189)

While much of AI agent research asks how agents can adapt to the real world, the world is not necessarily well-suited to AI agents. We advance an alternative perspective that the world itself can be adapted to better support AI agents. We introduce Agentic World Optimization, a new optimization paradigm that adapts the interconnected ecosystem of human-oriented environments to the distinct capabilities and constraints of AI agents. As an initial step toward realizing this paradigm in existing human-oriented environments, we introduce MetaEnv, an experience-guided framework that uses shared human-centered conventions to motivate experience transfer across environments. MetaEnv draws on adaptation experience at two complementary levels: it distills general principles reflecting differences between agents and humans in their capabilities and constraints, and retrieves environment-specific experiences based on similarity to the target environment, combining experience with local exploration to construct environment-specific adapters. Theoretically, we analyze the gain from experience transfer and the expressiveness of MetaEnv adapters. We evaluate MetaEnv across a diverse set of benchmarks spanning various real-world scenarios. Compared with a range of baselines, MetaEnv consistently achieves state-of-the-art performance.

### 5. Dropout Forcing: Unbiased Historical Regularization for Minute-Scale Video Generation

[Read Paper](https://huggingface.co/papers/2612.49296)

A historical regularization method that randomly resamples masks per denoising step and applies unbiased dropout to historical values improves long-horizon autoregressive video generation by making models robust to incomplete history and enabling faster inference.

### 6. Compiling Omni-Modality via Unified Programmatic Representation

[Read Paper](https://huggingface.co/papers/2612.48314)

UniPR expresses omni-modal content as a shared executable program with declarative and realization layers, enabling training-free understanding and generation to remain semantically aligned across modalities, turns, inputs, and time.

### 7. ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design

[Read Paper](https://huggingface.co/papers/2612.49973)

Ablation studies test which components of a method are responsible for its results. Designing one requires two decisions: what to test, and how to test it with a controlled comparison that changes only the target factor. We formulate these decisions as two tasks, Ablation Objective Identification and Ablation Experiment Synthesis, and present ABForge, a post-training framework for both. ABForge reconstructs complete ablation specifications from papers, recovering the baselines and protocols that ablation sections leave out, and synthesizes reasoning traces with an audit loop: a generator that sees only the task input drafts an answer, and an auditor that sees the full paper critiques it. We train Qwen-3-8B on these traces with SFT and then GRPO with task-specific rewards, yielding ABForge-8B. To evaluate both tasks, we introduce Ablation-Eval, a benchmark of 1,000 expert-annotated instances with target-specific rubrics. On a 200-instance evaluation subset, ABForge-8B improves objective identification from 45.8 to 59.2 and experiment synthesis from 51.8 to 67.8, outperforming all evaluated open-source models released before it, including much larger ones. It also improves over the base model on the external AbGen and AblationBench benchmarks. Removing the audit loop lowers experiment synthesis by 10.3 points. These results point to paper-grounded post-training as a path toward LLMs that design reliable experiments.

### 8. It Takes Two: Learning from Replayed Robot Failures via Proactive and Reactive Takeovers

[Read Paper](https://huggingface.co/papers/2612.51119)

RoboITT improves vision-language-action policies by replaying failed trials with proactive and reactive takeovers, training on masked action and defect segments to increase success in simulated and physical tasks.

### 9. HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models

[Read Paper](https://huggingface.co/papers/2612.47860)

HiBlock learns to select block sizes through hierarchical policy optimization with Group Relative Policy Optimization, improving diffusion large language models’ cross-domain generalization.

### 10. CausalMix: Benchmarking Hybrid Causal Discovery with Language Models

[Read Paper](https://huggingface.co/papers/2612.47348)

Classical causal discovery methods infer structure from numerical data. Large language models (LLMs) can also draw on prior knowledge about variables and causal mechanisms. Does combining these sources improve graph recovery? When variable names and samples suggest the same graph, a correct prediction alone cannot reveal which source the model used. We formalize hybrid causal discovery as graph recovery from semantic information, numerical evidence, or both. To measure the contribution of each source, we introduce CausalMix, a simulation and evaluation suite that lets us vary one source while holding the other fixed.
  We benchmark seven LLMs on 31 causal graphs. Adding samples to metadata raises GPT-6-Astra's mean directed-edge F_1 from 53.32% to 62.63%, above the 59.48% achieved by GIES, the strongest data-only method evaluated on every graph. On the 21 graphs where both methods use the same full sample budget, GPT-6-Astra trails GIES with metadata alone (59.18% versus 69.61%) but outperforms it with samples (74.65%). GPT-6-Astra leads on small graphs and rivals classical methods on mid-sized graphs. Its accuracy drops sharply on large graphs, where only one of 11 full-budget prompts fits its context window.
  To understand how GPT-6-Astra uses numerical evidence, we examine its predictions when labels are hidden or misleading. With anonymous labels, interventional samples help GPT-6-Astra distinguish cause from effect. When we change causal relationships but keep variable names fixed, GPT-6-Astra rejects most obsolete edges yet recovers only 52.13% of new edges. These findings motivate four open problems in building models that can reason over large datasets and recognize when numerical evidence warrants revising prior knowledge.
