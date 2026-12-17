---
layout: post
title: "Daily AI Research Papers - Thursday, December 17, 2026"
date: 2026-12-17
---

Keywords: User Attention Prediction, large language models, LLMs, supervised fine-tuning, catastrophic forgetting, position shortcuts, long-term memory, personal agent frameworks

---

### 1. Embodied-SafeWorld: A Comprehensive Benchmark for Human-Centric Safety in Embodied AI

[Read Paper](https://huggingface.co/papers/2612.21936)

As Embodied AI advances in perception, prediction, and control, safety evaluation becomes increasingly critical before real-world deployment. Yet existing safety evaluations primarily emphasize machine-centric safety, which focuses on robotic motion and physical constraints while overlooking that physical compliance does not guarantee real-world harmlessness and that safety depends on both the task and the environment. To address these limitations, we advocate an extension toward human-centric safety, which focuses on whether robotic behaviors cause real-world harm to humans and other stakeholders. Building on this, we propose Embodied-SafeWorld, a comprehensive benchmark for human-centric safety in embodied AI. Embodied-SafeWorld first introduces a hazardous world generation pipeline that derives hazard mechanisms from broad safety concepts and leverages them to synthesize diverse hazardous scenarios. Based on this, we construct ESW-Vista for behavior generation and ESW-Arena for simulated execution, comprising 21.6K pairs of hazardous and safe tasks across 9 risk categories and 6 task dimensions. A dynamic self-evolving red teaming module further explores model-specific vulnerabilities through feedback from the target model and accumulated experience. Evaluations of 23 models across 4 model families reveal widespread human-centric safety deficiencies.

### 2. What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction

[Read Paper](https://huggingface.co/papers/2612.11568)

Anticipating the user's immediate focus within assistant replies remains difficult for current LLMs and related methods, though front-loading predicted focus can reduce dialogue turns and improve task completion.

### 3. Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation

[Read Paper](https://huggingface.co/papers/2612.25958)

We introduce PixVerse-Omni, to the best of our knowledge, the world's first video model to natively generate 90-second videos at 2K resolution. A single backbone supports generation and editing from text, images, and multimodal references without task- or modality-based routing to separate specialist models. PixVerse Omni-One, our multimodal architecture, runs on the OmniCore computational engine. For spatiotemporal contexts exceeding one million tokens, Flow-Adaptive Sparse Attention controls which tokens exchange information, while Pix-MoE selects experts for each visual token. A dual-branch design preserves local detail and global coherence at up to 99% video attention sparsity. Progressive multimodal training improves compositional control, perceptual fidelity, and preference alignment. A co-designed inference stack integrates hardware-native sparse kernels, statistically calibrated NVFP4 expert execution, and overlapped sequence parallelism, reducing serving compute cost by approximately 60% relative to the full-precision baseline while maintaining audiovisual quality. PixVerse-Omni supports up to 40 shots with sub-second temporal control and accepts up to 30 images, 5 video clips, and 5 audio clips as references. These controls combine detailed instruction following, character and product consistency, text rendering, and joint audiovisual generation with multilingual speech for cinematic and commercial creation. On the December 15, 2026 Artificial Analysis leaderboards, PixVerse-Omni, listed as PixVerse V7, ranks first in both text-to-video tracks and in the top two across all four video tracks. We introduce V-Pitfalls to evaluate physical plausibility and causal event progression. PixVerse-Omni ranks first on all six V-Pitfalls dimensions under the three-judge aggregate and achieves the highest overall score in the reported RBench comparison.

### 4. Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation

[Read Paper](https://huggingface.co/papers/2612.26075)

StreamDuo harmonizes past and present by distilling history and realtime teachers into a unified student for streaming video understanding under fixed memory.

### 5. Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses

[Read Paper](https://huggingface.co/papers/2612.21769)

Pull-Push Vector Quantization replaces auxiliary codebook and commitment losses by passing reconstruction gradients to all codes through a Gaussian kernel, improving VQ tokenizer training and autoregressive image generation.

### 6. AuraWorld: An Agent Harness for Self-Evolving Code to World

[Read Paper](https://huggingface.co/papers/2612.26709)

In code-driven world models, coding agents author a world as an executable program whose coarse proxy videos guide a video diffusion model toward realistic observations. As the creator of this world, the agent should be responsible for observing it, revising it, and making it increasingly realistic and faithful to its intended design. We introduce AuraWorld, an agent harness for self-evolving code world models in which agents leverage their coding and review capabilities to continually improve the video diffusion model that renders code-defined worlds. Specifically, placing the agent at the center of world creation, our harness optimizes a dedicated renderer for each world so that the renderer adapts to the agent's imagination. Starting from a single reference image, agents first build an executable world with validated task proxies, then train a lightweight world-specific adapter over iterative rounds. In each round, the current renderer generates proxy-video pairs, which agents review and repair to curate training data. By tackling increasingly challenging tasks guided by diagnosed weaknesses in each round, the renderer progressively realizes the world as the agent envisions it. Extensive evaluations show that AuraWorld consistently outperforms existing code-driven and interactive video world models in control fidelity, world consistency, and overall quality.

### 7. Cosmos-Latent-Policy: Video Foundation Model is Action Policy Learner in Latent Space

[Read Paper](https://huggingface.co/papers/2612.23913)

Cosmos-Latent-Policy uses a lightweight latent gateway and action expert within a frozen video world model to enable efficient robotic control without video generation, achieving strong simulated and real-world performance.

### 8. BOXBOX: Recursive Harness Self-Improvement for Long-Running Performance Optimization

[Read Paper](https://huggingface.co/papers/2611.09218)

Automated harness optimization improves agents by learning from trajectories and task feedback. Existing offline methods use reference answers to optimize harnesses for reuse on held-out tasks. However, many real-world tasks are open-ended, while long runs expose new difficulties that offline-optimized harnesses may not address. To study harness optimization in these settings, we introduce PerfRace, a benchmark for long-running performance optimization of software projects, and investigate whether agents can use task-specific experience to recursively improve their harnesses during an ongoing task. To this end, we introduce BOXBOX, which enables agent-triggered harness revision and kernel-managed hot reloading while preserving execution context. We evaluate BOXBOX on PerfRace under matched test-time budgets, comparing it with Frozen Harness, offline Harness Evolution, and Harness Scaling. BOXBOX achieves higher speedup with more efficient use of task time and model cost, reaching a Speedup@4h of 1.70x, compared with 1.54x for the strongest baseline.

### 9. VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation

[Read Paper](https://huggingface.co/papers/2612.26190)

VideoFoundry is a self-evolving agentic data engine that automates video collection and annotation using verifier feedback to improve target VideoLLM performance across diverse domains, outperforming human annotation at lower cost and faster speed.

### 10. What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models

[Read Paper](https://huggingface.co/papers/2612.23105)

For vision-language-action models, passing concise, action-relevant information that the policy cannot see or infer and matching training context to deployment context improves robotic task success.
