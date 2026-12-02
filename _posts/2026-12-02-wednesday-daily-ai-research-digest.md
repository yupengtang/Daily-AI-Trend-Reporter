---
layout: post
title: "Daily AI Research Papers - Wednesday, December 02, 2026"
date: 2026-12-02
---

Keywords: agent harnesses, frontier models, threshold compaction, first-party harness, model families, lower-tier models, bash-only harness, data-centric recursive self-improvement

---

### 1. Freehand: The Bitter Lesson Comes to Agent Harnesses

[Read Paper](https://huggingface.co/papers/2612.02442)

A general-purpose agent harness that gives models a shell, memory, and a meter while minimizing preset decisions outperforms first-party and other harnesses across domains and frontier models, especially as models grow stronger.

### 2. Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond

[Read Paper](https://huggingface.co/papers/2612.02428)

Computer graphics separates building a scene from rendering it into pixels, whereas early text-to-video models folded both tasks into one generator. Recent systems are separating them again: what a video contains and how it unfolds are increasingly specified upstream -- through detailed prompts, reference images and clips, or spatial proxies from artists, programs, game engines, and simulators -- leaving the video model to preserve what is specified and fill in the remaining visual detail. We call video models used this way generative renderers, and argue that video generation is shifting from open-ended content invention toward faithful conditional rendering. We organize external inputs along a specification ladder: text prompts (tier 0), subject references (tier 1), combinations of images, clips, audio, and timed text (tier 2), and externally constructed structure (tier 3), supplied as a fixed clip before generation (3a) or streamed from an evolving state (3b). Synthesizing over 340 works and comparing 72 representative systems across tiers 1-3, we examine why this shift is happening now (physics, memory, iteration cost), why completing coarse proxies generatively remains attractive where rasterization requires finished 3D assets, and what separates 2026 systems from 2023 pipelines: persistent programmatic state, native clay references in commercial models, and real-time streaming. We then review interfaces, proxy interpretation, training, streaming, adherence evaluation, and the conditions under which this separation would fold back toward end-to-end generation.

### 3. EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training

[Read Paper](https://huggingface.co/papers/2611.41901)

A framework organizes environment evolution around traceable training targets to enable data-centric recursive self-improvement for tool-using agents, improving target model performance on several benchmarks.

### 4. EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback

[Read Paper](https://huggingface.co/papers/2612.02431)

EvalOpt evolves task evaluators from human feedback with fixed base-model weights, using disagreement-based preference mining and depth-first search to better align evaluations with human preferences on open-ended outputs.

### 5. Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation

[Read Paper](https://huggingface.co/papers/2612.02084)

Sage-Interaction is an interaction omni-model that supports real-time full-duplex conversation while asynchronously delegating longer tasks to a backend, trained with a role-playing multi-agent system and asymmetric audio-video supervision.

### 6. Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem

[Read Paper](https://huggingface.co/papers/2612.02356)

Sage-Med-Harness assembles and verifies reusable medical AI agents from a standardized component ecosystem and relation graph, enabling strong performance on viral genomics and pathology tasks.

### 7. VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation

[Read Paper](https://huggingface.co/papers/2611.38151)

Verifying generated 3D scene programs through a unified 4D state enables reliable self-improvement of an LLM director for realistic code-to-video generation.

### 8. LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning

[Read Paper](https://huggingface.co/papers/2611.39353)

Visual latent reasoning uses continuous hidden states as intermediate representations and has shown promising gains on multimodal tasks. However, existing systems rely on untested assumptions about where latent states should be extracted, whether they need to change across steps, and what information the model can utilize from them. We systematically examine these assumptions across the three stages of a latent state's lifecycle: formation, evolution, and readout. Specifically, we find that (1) during formation, earlier decoder layers retain stronger visual alignment and often outperform the default final layer as state sources; (2) during evolution, cross-step state variation is not required, whereas preserving visual focus improves accuracy even as state diversity decreases; and (3) during readout, task information is retained in latent states yet underutilized for answer prediction, creating a critical bottleneck alongside visual recovery. Guided by these findings, we propose a unified training procedure that combines visually aligned layer selection, visual subspace grounding, and a staged curriculum for visual and task readout. Across nine benchmarks, two frameworks (LVR and MONET), and three backbones spanning 3B to 27B parameters, our approach improves accuracy in 51 of 54 comparisons by up to 17.35 percentage points and maintains gains after reinforcement learning.

### 9. CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models

[Read Paper](https://huggingface.co/papers/2612.02452)

A reinforcement learning post-training framework with spatial and long-horizon consistency rewards improves interactive video world models' scene preservation across viewpoint changes and revisits, supported by new benchmarks.

### 10. LeanWAM: Lean Imagination for Efficient World Action Model Training

[Read Paper](https://huggingface.co/papers/2612.02077)

World action models (WAMs) typically leverage pretrained video generation backbones to couple robot action prediction with future visual dynamics modeling, enabling policies to anticipate how the environment may evolve. Although WAMs differ in how predicted futures are used at inference, future visual prediction remains a common training objective that encourages the model to learn how the scene may evolve from the current observation. We argue that, since scene evolution is inferred from the current observation and the observation stream is already updated throughout the video backbone to support action prediction, future tokens can leverage its progressively refined representations through attention to predict future frames without being updated at every layer. However, existing WAMs largely inherit full-depth future-token processing from pretrained video generators, incurring substantial training cost. Building on this insight, we introduce LeanWAM, an efficient imagination framework that employs boundary-anchored sparse depth routing to enable asymmetric computation within a shared backbone. LeanWAM preserves the original video prediction objective and supervision while substantially reducing training cost. Experiments across three action-future coupling schemes, including joint prediction, inverse-dynamics modeling, and representation-only designs, on LIBERO, RoboTwin 2.0, and real-world robotic manipulation tasks show that LeanWAM can reduce the computational cost of training by up to 2.04times while improving task success.
