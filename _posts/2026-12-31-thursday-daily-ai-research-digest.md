---
layout: post
title: "Daily AI Research Papers - Thursday, December 31, 2026"
date: 2026-12-31
---

Keywords: vision-language models, robot control VLMs, open-weight VLMs, zero-shot success, Adaptive Keypose, text-based action representation, data engine, supervised robot training

---

### 1. WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations

[Read Paper](https://huggingface.co/papers/2612.47164)

A compact 9B vision-language model trained in simulation achieves high robot-control success by remembering, reasoning, and acting via Adaptive Keypose while using far less training compute than PEAR.

### 2. Omni Agents' Last Exam

[Read Paper](https://huggingface.co/papers/2612.48994)

While multimodal foundation models and autonomous agents advance rapidly in joint audio-visual perception and tool execution, their ability to independently complete real-world professional audio-visual workflows remains largely unexplored. Existing benchmarks focus mainly on audio-visual question answering, software tasks without joint audio-visual necessity, or isolated media edits, failing to capture the interdependent decisions and production standards required in practice. To bridge this gap, we introduce Omni Agents' Last Exam (OmniALE), a benchmark of 88 long-horizon professional audio-visual tasks across 8 domains, where both sound and vision are essential to delivering production-ready artifacts. All agents operate in a unified GPU environment with professional media software and 24 local specialist models. Host-side verifiers grade deliverables via integrity checks, project re-rendering, deterministic metrics, and multimodal judging. Across three rounds of 17 frontier model-harness configurations, top-ranked Claude Opus 5.6 averages only 62.34/100; 70.5% of zero scores stem from missing deliverables or failed verification gates, while perception and understanding remain the leading error source.

### 3. Reelvolve: Recursively Self-Evolving Code-Video Agents

[Read Paper](https://huggingface.co/papers/2612.45391)

Reelvolve is a recursively self-evolving code-video agent framework that uses controlled experiments and hierarchical program evolution to improve spatiotemporal control and video quality, with a new benchmark CVRSI-Bench.

### 4. Learning the dynamics of clinical trajectories during hospitalization

[Read Paper](https://huggingface.co/papers/2612.47620)

LYNIC is a medical world model pretrained on large-scale inpatient clinical event data that learns unified patient representations via self-supervised prediction of next-event timing and embeddings, enabling generalizable clinical prediction, retrieval, and search across tasks.

### 5. SkyCUA: Towards Real-Time Computer-Use Agents

[Read Paper](https://huggingface.co/papers/2612.48821)

Computer-use agents rely on vision-language models to map screenshots to actions. Generating a reasoning trace before every click delays execution. We introduce SkyCUA, a dual-speed framework that learns direct action prediction while preserving explicit reasoning on a shared frozen backbone. First, learned thinking slots and structured heads let a fast policy predict clicks in one forward pass. Second, we distill a slow teacher's pre-action hidden state into the fast action slot so the fast policy can act without generating a rationale. Third, fast-slow collaboration routes difficult steps to the frozen model to act and leave a short plan for subsequent fast steps. SkyCUA reduces response times on reactive tasks and in real-time games. Across desktop, web, and mobile web tasks, it consistently reduces inference time and outperforms native reasoning on most multi-step benchmarks.

### 6. Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use

[Read Paper](https://huggingface.co/papers/2612.48633)

We present Youtu-VL-GUI, an open GUI-only computer-use agent that uses a compact model and controls macOS, Windows, and Ubuntu through screenshots, a mouse, and a keyboard alone. Large language models are increasingly asked not only to answer questions but to operate computers, and existing efforts follow two routes: CLI-oriented agents act through shells, scripts, and command-line tools, whereas GUI-oriented agents perceive the screen and act with a mouse and keyboard. We pursue the GUI route because it requires nothing beyond the interface software already offers to humans, while placing the agent on a shared screen that the user can watch, interrupt, and correct. Open models, however, still trail closed systems under GUI-only control, and their strongest published results often rely on shells or application APIs, which leaves open how far the screen alone can take an open model. We build tasks whose outcome a program can check, and apply supervised fine-tuning to selected turns of verified demonstrations, progressing from short to long contexts. We train on live desktops with reinforcement learning and use prefix trees to assign credit to individual turns. One harness drives data collection, training, and evaluation through the same interaction loop. Under GUI-only evaluation, Youtu-VL-GUI delivers competitive performance across all three desktop platforms while activating a small fraction of the parameters used by the strongest open-source agents. On macOS, it leads the open-source models in our comparison with scores of 75.0% on MacAgentBench and 89.6% on MacArena. On Ubuntu, it records the strongest GUI-only score in that comparison on the long-horizon workflows of OSWorld2.1 (56.1%), and on Windows it reaches 67.5% on Windows Agent Arena, remaining competitive with open-source models an order of magnitude larger.

### 7. PreciseGen: Enabling Precise Image Generation and Editing in Unified Multimodal Models

[Read Paper](https://huggingface.co/papers/2612.47191)

Existing unified multimodal models (UMMs) struggle with fine-grained image generation and editing, such as multi-object composition and precise spatial manipulation. This limitation mainly stems from an internal capability disconnect: although the understanding tower exhibits strong visual grounding and planning, UMMs lack an effective mechanism to transfer these priors to the generation tower for precise synthesis. To bridge this gap, we propose PreciseGen, a Plan-and-Execute framework where the understanding tower constructs an explicit object-level plan of bounding box coordinates and captions to guide visual token generation. Since the generation tower struggles to directly interpret and follow textual coordinates, we introduce two coarse-to-fine designs to faithfully execute this plan. First, Region-Aware Routing Attention routes each object caption solely to visual tokens within its planned box during joint attention, enabling token-level localization. Second, since visual tokens are downsampled patches, boundary tokens mix inside and outside pixels, leaving exact box edges ambiguous under token-level routing. Boundary-Aligned RoPE therefore shifts the RoPE position indices of these boundary tokens to the box edges when attending to their corresponding object caption, injecting precise boundary information for sub-token alignment. Notably, both designs require no additional trainable parameters or modules. Furthermore, we construct PreciseGen360K, a high-quality dataset providing bounding boxes and descriptions for individual objects in generation and target objects in editing. Extensive experiments demonstrate that PreciseGen significantly boosts fine-grained visual synthesis in UMMs, paving the way for highly controllable and interactive generation systems. Code and dataset are available on our project page: https://luo0207.github.io/PreciseGen/

### 8. VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout

[Read Paper](https://huggingface.co/papers/2612.46430)

A scalable framework synthesizes audio-visual full-duplex dialogue from real-world videos, and a benchmark with fine-tuned MiniCPM-o 4.5 shows improved visually grounded intent tracking and self-revision.

### 9. R-DiT: Recursive Diffusion Transformers

[Read Paper](https://huggingface.co/papers/2612.48479)

Recursive Diffusion Transformer adds recursion depth as a compute-scaling axis through shared Transformer blocks and time-adaptive recursion, improving quality-compute-parameter trade-offs across image, language, and molecular diffusion.

### 10. Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?

[Read Paper](https://huggingface.co/papers/2612.45939)

Parameter reuse in looped Transformers does not itself improve accuracy or shorten chain-of-thought; the reported gains arise from compute scaling, with looping serving as a memory-efficient mechanism.
