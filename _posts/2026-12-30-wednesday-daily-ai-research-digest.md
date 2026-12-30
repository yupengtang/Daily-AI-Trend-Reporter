---
layout: post
title: "Daily AI Research Papers - Wednesday, December 30, 2026"
date: 2026-12-30
---

Keywords: interactive video generation, multimodal conditioning, real-time generation, audiovisual avatar generation, synchronized speech and video, bidirectional MiniMax-H3 backbone, causal autoregressive generation, teacher forcing

---

### 1. YiMu: Direct Your Avatar in Real Time with Versatile Control

[Read Paper](https://huggingface.co/papers/2612.45409)

A family of interactive video generation models, starting with YiMu v1, enables real-time audiovisual avatar generation with synchronized speech and video controlled by text instructions.

### 2. When Agents Can Rewrite Model Weights

[Read Paper](https://huggingface.co/papers/2612.44245)

Can an LLM agent improve a model's performance by directly editing its weights? Testing coding agents without gradients, we found improving reasoning difficult: fixing a repetition bug accounted for much of a previously reported gain on MATH-500. Agents had more success controlling reply format, repairing training faults and restructuring architectures. GPT-6.3 achieved 95.6% mean compliance across five output rules, and across twelve damaged RL runs recovered 78.2% of the lost score, compared with 23.5% for a fixed script. In an 800M model, editing about a thousand weights nearly eliminated post-answer restarts. This ability emerged only in recent months: an earlier frontier model (GPT-5.6) failed almost completely without gradients. Directly editing a model's weights could now offer a third way to steer training, alongside data engineering and algorithm design. The sheer number of weights changing at each step has long put this beyond human reach; agent teams could monitor behaviours, trace failures to specific weights and repair them as the model learns.

### 3. Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement

[Read Paper](https://huggingface.co/papers/2612.43788)

Reliable evaluation is central to self-improving agents. However, evaluation noise makes it difficult to distinguish genuine improvements from random fluctuations. Existing validation strategies often rely on predefined acceptance criteria or fixed evaluation budgets. Yet evaluation noise varies widely across models and benchmarks. Even within the same setting, some candidates require far more evaluation tasks than others to reach a reliable decision. Motivated by these observations, we propose Ruler-SI, a plug-in validation framework that adaptively allocates evaluation budgets based on observed score differences and evaluation noise. Ruler-SI rejects unpromising candidates early and uses a learned gate to stop comparisons when further evaluation is unlikely to change the decision, reserving more budget for closer comparisons. Across four optimizers, four benchmarks, and two backbone models, Ruler-SI reduces evaluation tokens by 35% while achieving test-set gains comparable to those of native validation. At matched budgets, it retains more of the potential performance gains, outperforming fixed-budget evaluation by 21 percentage points and prior statistical tests by at least 31 percentage points. The project page is available at https://zmli6.github.io/project/ruler-si/.

### 4. HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors

[Read Paper](https://huggingface.co/papers/2612.45443)

HandCrafter reconstructs 3D hand motion from monocular hand-object interaction videos by generating complementary viewpoints with a geometry foundation model and video diffusion, then decoding MANO parameters from multi-view diffusion representations under mixed multi-view and monocular supervision.

### 5. HyperCLOVA X OMNI: Orchestrating Helpful and Reliable Agents for Real-World Services

[Read Paper](https://huggingface.co/papers/2612.43893)

HyperCLOVA X OMNI is a cost-efficient multimodal agent that processes text, images, video, and audio, returns text and tool calls, and performs strongly on Korean web-agent and tool-use benchmarks while improving policy adherence through system-level control.

### 6. CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis

[Read Paper](https://huggingface.co/papers/2612.45348)

CodeWorld-Bench evaluates code-to-video generation by pairing intended shot recordings with editable reference programs, measuring task satisfaction and guide fidelity across coding agents and video generators.

### 7. PixelWorld: Physically Consistent Video Generation with Pixel Programming

[Read Paper](https://huggingface.co/papers/2612.47147)

Video generators produce visually realistic videos, yet still struggle with physical consistency. To better model physics, recent hybrid approaches decouple 3D simulation from diffusion rendering, but 3D scene construction can distort geometry or materials and downstream diffusion can still alter the prescribed motion. We observe that LLMs can write code not only to model a scene and its physical dynamics, but also to directly output the resulting RGB frames. Building on this observation, we introduce PixelWorld, a simple, training-free framework for pixel programming, in which an LLM writes and executes Python code to compute scene dynamics and output raw RGB frames directly, without external physics engines, 3D renderers, or diffusion models. Across 9 benchmarks covering physical video, embodied video, and image tasks, PixelWorld with GPT-6.3-Astra outperforms all compared diffusion and hybrid baselines on primary metrics. Evaluating 14 LLMs on the physical video tasks further shows that multiple LLM backbones broadly surpass existing video generators, while PixelWorld consistently outperforms both Blender and Blender-guided diffusion in controlled comparisons with GPT-6.2-Sol. Notably, PixelWorld can achieve lower generation costs than commercial video APIs, and with GPT-6.3-Astra still outperforms video diffusion baselines even without visual tokens. Our work establishes pixel programming as a simple, general paradigm for physical world modeling with LLMs directly in pixel space.

### 8. One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering

[Read Paper](https://huggingface.co/papers/2612.43752)

A screening method for generated robot videos filters out action-incompatible examples, improving manipulation success across visual shifts and embodiments.

### 9. LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers

[Read Paper](https://huggingface.co/papers/2612.46746)

LossSlice accelerates multi-turn agent fine-tuning and policy updates by updating only supervised positions in upper layers that access context through shared key-value states, while preserving gradients and enabling low-cost depth via repeated read-only layers.

### 10. Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning

[Read Paper](https://huggingface.co/papers/2612.37570)

Training long-horizon large language model (LLM) agents with outcome-based reinforcement learning poses a credit-assignment challenge. GRPO assigns the same trajectory-level advantage to all actions, despite their different contributions to task success. Through a policy-gradient analysis, we identify two sources of mismatch between this trajectory-level advantage and the ideal action-specific credit: value shifts inherited from preceding history and stochasticity in subsequent interactions. Empirical analysis further reveals that sharp value changes are concentrated at a small fraction of actions. Motivated by these observations, we propose FocalRL, which tackles long-horizon credit assignment through local action repair. Specifically, an LLM-based locator first identifies consequential errors in failed trajectories and generates rubrics specifying the desired corrections. Then, we restore the interaction state before each identified error and sample bounded local continuations, which are evaluated against the repair rubrics. We combine these rubric-scored local groups with outcome-scored full-trajectory groups for policy optimization, providing targeted supervision that mitigates history value offsets and reduces the influence of downstream stochasticity. Experimental results show that FocalRL outperforms GRPO and most related methods under same rollout budget on representative agentic search and coding benchmarks, including BrowseComp, GAIA, and SWE-bench Verified. Notably, our deep research agent built on Qwen3.5-9B achieves 57.9% accuracy on BrowseComp, setting a new state-of-the-art among sub-10B models. Our code is available at https://github.com/microsoft/FocalRL.
