---
layout: post
title: "Daily AI Research Papers - Friday, December 25, 2026"
date: 2026-12-25
---

Keywords: foundation models, prompted agents, multi-agent systems, agent organization, Organizational AGI, organizational work levels, maturity framework, organizational autonomy

---

### 1. 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements

[Read Paper](https://huggingface.co/papers/2612.41291)

Coding agents can now turn natural language descriptions into playable 3D games. Over many turns of dialogue, users add new requirements and revise or withdraw earlier ones. Testing the latest request can miss a broken feature. Reusing every earlier test can penalize a change the user requested. We introduce 3DGameAgentBench, a benchmark that follows 65 browser-based 3D games through 529 user requests. For each saved build, the request history determines which behaviors to test and what each test should expect. We rank agents on the delivered games and replay selected tests across builds to determine when failures first appear and whether requested changes persist. Among 25 agent configurations, the top two switched places when we added tests for earlier requirements still in force. We evaluated 1,525 builds with both earlier and final-turn tests. Of the 53 that passed every final-turn test, 25 failed at least one earlier test. In a separate study of 19 rule changes, 72 of 76 runs met the new rule when it took effect. All 72 met it at every subsequent check through delivery.

### 2. Organizational AGI: From Autonomous Agents to Self-Evolving Organizations

[Read Paper](https://huggingface.co/papers/2612.31967)

General intelligence is reframed as a persistent, self-evolving organization of foundation-model agents that adapts roles, communication, shared memory, and safety rules, with evidence of gains over fixed pipelines and remaining challenges on complex tasks.

### 3. ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM

[Read Paper](https://huggingface.co/papers/2612.32186)

Hybrid language models interleave fixed-size linear recurrence with softmax attention to bound long-context KV-cache memory during serving. Yet evicting historical KV entries while retaining valid recurrent states drives hybrid models into severe repetition loops, whereas pure-attention controls remain stable. Across nine hybrid families, we find that a zero initial linear state maps any boundary word to a shared sink key and a non-zero sink value. Carrying either short-convolution or recurrent state across an eviction seam erases this trigger and strips the boundary sink across layers. Because downstream recurrent layers also depend on that non-zero sink value, zero-value virtual sinks that work on pure Transformers still induce state drift in hybrid models. This diagnosis leads directly to ReSink, a training-free rule that evaluates only the boundary token from a zero linear state while passing prefix states to all subsequent tokens. ReSink uses no extra KV slots or special tokens, avoids RoPE drift on pinned sinks, and adds under 0.7% latency overhead. Across seven KV eviction policies, three sparse routers, long-video QA, and mid-CoT reasoning, ReSink consistently outperforms prior sink remedies without extra KV slots. It maintains stable perplexity and loop-free generation up to 1M tokens, and integrates directly into unmodified vLLM and SGLang to substantially improve valid goodput.

### 4. Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate

[Read Paper](https://huggingface.co/papers/2612.39353)

We present Multivac-RSI, a platform for general recursive self-improvement aimed at evolving arbitrary objects toward diverse objectives. Acting as a mediated bridge between improvement algorithms and experimental environments, the platform pairs a Unified Loop with a Unified Gate. The Unified Loop supports flexible composition and dynamic rewriting of evolutionary algorithms. Its self-similar recursive nesting further enables agents to iterate on their own improvement methods. The Unified Gate provides controlled access to heterogeneous devices and operating environments. This standardized boundary guarantees safe execution and reliable evaluation across diverse tasks. We validate Multivac-RSI across multimodal channels (text, image, video, and audio) and heterogeneous devices (CPUs, GPUs, KVM desktops, containers, and 3D simulators). Experiments spanning scientific discovery, computer use, embodied manipulation, and network optimization demonstrate both live self-adjustment of evolutionary algorithms and seamless integration of diverse scenarios.

### 5. WorldVerse: Any Views To Compose, One World To Traverse

[Read Paper](https://huggingface.co/papers/2612.39578)

Generative world modeling transforms limited observations into a coherent 3D world for traversal across sparse views, continuous trajectories, and multiple routes. View-based models synthesize separated views without guaranteeing trajectory smoothness, whereas trajectory-based video models waste computation on transition frames and weaken consistency across routes and revisits. We introduce WorldVerse, a versatile video-diffusion world model unifying precise camera control, flexible view organization, and consistent cross-view synthesis through three designs. First, frame-wise VAE latents and bidirectional joint attention decouple views from sequential clips to compose discrete, continuous, and hybrid layouts in one pass. Second, Rank-Based Rotary Positional Encoding (RankRoPE) replaces frame indices with pose ranks for trajectory smoothness, permutation invariance, and spatial memory across revisits. Third, unified 3D rendering guidance injects point-cloud or 3D Gaussian Splatting (3DGS) priors alongside Plücker rays and camera-only training to preserve generative priors across unobserved and corrupted regions. We further adapt WorldVerse into a 4-step autoregressive variant for streaming, long-horizon exploration. Experiments show that WorldVerse excels in single-image exploration with precise camera control and spatial memory, sparse-view novel view synthesis, and 3DGS enhancement. Our project page is available at https://world-verse.github.io.

### 6. Omni-Agent: Harnessing Agents for Any Modality

[Read Paper](https://huggingface.co/papers/2612.35524)

The data that people and instruments produce extend far beyond text, images, audio and video: medical volumes, physiological and seismic signals, radar, 3D scans, and their combinations. Native omni-modal models ingest only 15 of the 126 modalities in the atlas we compile, and coding agents open almost any file yet often misread its content. We present Omni-Agent, an open-source agent harness that lets any LLM perceive, understand and reason over arbitrary modalities without training. It builds on one observation: modalities form an open set, whereas the data forms that carry them are closed. Its Sense layer attaches perception operators to eleven such forms; they verify on the bytes how a file is decoded and read its content from coarse to fine. Its Mind layer solves each question along independent trajectories and, wherever these disagree, measures the files again. We score perception and answers separately on ten backbones, three GPT models and seven open-weight models from 9B to 552B parameters. Over a tools-only agent, Omni-Agent improves perception on hard tasks by 10.1 points and overall answer accuracy by 8.8 points on average, with gains on every backbone. With GPT-6.2-sol it reaches 98.1% perception accuracy and surpasses Claude Code with Claude Opus 5 by 12.5 points on hard tasks.

### 7. RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents

[Read Paper](https://huggingface.co/papers/2612.41368)

Reliable execution of long-horizon LLM agents in complex tool-use environments depends decisively on the surrounding agent harness - the scaffold governing prompts, planning, tools, memory, and context engineering. We address this in RSI-Galaxy (Evolve, Scale and Internalize Harness for General Agents), a recursive self-improvement framework unifying three coupled stages. First, Evolve pins invariant mechanics in a plug-and-play Fixed Main Loop and optimizes five selectively activated modules - Prompt, Plan, Tool, Memory, and Compact - per task via a bounded Generate to Analyze to Evolve loop. Second, Scale aggregates 1,000+ open-source Model Context Protocol (MCP) services into the verifiable RSI-Task Galaxy (10,000+ tasks) and grows a combinatorially diverse RSI-Harness Galaxy. Third, Internalize performs train-time harness distillation, converting diverse, high-efficiency passing traces - including hard cases unreachable by static retries - into one general agent via supervised fine-tuning. At test time on DeepSeek-V4.1-Flash-1017, plug-and-play evolution atop ReAct lifts AutomationBench (+6.33 pp), MCPMark Verified (+5.51 pp), and SkillsBench (+4.79 pp), and reproduces gains on Codex (avg. +4.48 pp), concentrated on non-Easy tasks. At collection scale, bounded evolution lifts training-pool coverage from 52.4% at h_0 to 79.5% (+27.1 pp across h_1--h_5, vs. 47.8% for static harness pass@4; 65.4% on 0/4 hard cases), cutting median turns 1.67times (40 to 24) and SFT length (155.9k to 126.6k). Internalized into Qwen3.6-27B, task-by-harness scaling beats Static Pass@4 across all three benchmarks - MCPMark 79.53 (vs. 73.23), AutomationBench 52.33 (vs. 47.17), and SkillsBench 62.92 (vs. 49.26; avg. 64.93 vs. 56.55) - under native harnesses.

### 8. LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence

[Read Paper](https://huggingface.co/papers/2612.38897)

LLaVA-OneVision-2.5 unifies offline and streaming video understanding using codec-based tokenization and a fork-and-commit duplex inference architecture, enabling efficient full-frame-rate perception and competitive multimodal benchmark results.

### 9. RSIBench: Can AI Agents Improve Their Own Harnesses?

[Read Paper](https://huggingface.co/papers/2612.41450)

A benchmark tests whether language-model agents can recursively revise their own harnesses and whether those improvements generalize to held-out tasks, revealing model-dependent and uneven transfer.

### 10. PixRenderer: VAE-Free Streaming Generative Reference Rendering

[Read Paper](https://huggingface.co/papers/2612.41443)

PixRenderer is a VAE-free streaming generative renderer that uses structure conditioning and direct feature-to-pixel decoding to achieve faster, lower-memory, controllable photorealistic rendering without sacrificing quality.
