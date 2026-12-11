---
layout: post
title: "Daily AI Research Papers - Friday, December 11, 2026"
date: 2026-12-11
---

Keywords: large foundation models, latent knowledge, parametric knowledge, implicit knowledge, dark knowledge, distillation, behavioral comparisons, probes

---

### 1. Object Anchor:Scaling Instance-Centric Generative Video Rendering

[Read Paper](https://huggingface.co/papers/2612.14777)

Generative rendering transforms coarse 3D renderings into photorealistic videos, combining the precise spatial and motion control of 3D graphics with the realism of video generation model. However, geometric conditioning controls where objects appear but does not explicitly establish correspondence across views and time, leading to inconsistent object appearances under motion and scene revisits. We argue that each object should have a persistent spatial anchor, providing a shared reference for relating its observations. Based on this insight, we introduce Object Anchor, an instance-centric framework for generative rendering. At its core, InstRoPE extends conventional rotary position embeddings with instance identity and the 6-DoF camera-to-anchor transform. By defining a fixed anchor for each object in world coordinates, InstRoPE enables attention to reason about observations in consistent object-centric reference coordinates. To support training and evaluation for generative rendering, we construct HyperScene, a dataset of real artist-modeled indoor scenes with complete instance-level meshes and annotations. It includes short (5--15 s) and long (1--2 min) rendered videos featuring static and dynamic objects, with physically simulated object motion. We verify our design on MiniMax-H3 and Wan2.1-I2V-14B. Object Anchor achieves state-of-the-art object consistency and camera following among open-source models on PROWBench. Project page: https://genuxtech.com/research/object-anchor/

### 2. PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent

[Read Paper](https://huggingface.co/papers/2612.17172)

Robot-use agents must reconcile two seemingly competing objectives: real-time execution and open-world generalization. We observe that the need for explicit reasoning is intrinsically tied to text-based action representation. Things become different when it comes to code-based action representation. While conventional end-effector (EEF) actions encode isolated motions, executable code inherently captures spatial relationships, temporal dependencies, and compositional logic, making much of the explicit chain-of-thought redundant. This motivates Residual Contextual Reasoning (RCR), which replaces standalone reasoning with line-level semantic annotations that preserve task-relevant context beyond what executable code expresses. By unifying direct EEF control and high-level function calls with residual contextual semantics, code becomes a shared representation for action, reasoning, and memory. Building on this principle, we introduce PyRUA-Coder 1.0, an open 27B robot-use agent trained exclusively in simulation through Residual Context Distillation and reinforcement learning. Across five simulation benchmarks, PyRUA-Coder outperforms an equally sized reasoning agent with 18-45x lower token consumption and achieves approximately 1 s per inference turn. RCR further improves zero-shot task success over code-only generation by 6.6 and 12.1 percentage points on two unseen benchmarks. On RoboTwin 2.0, involving an unseen robot and physics engine, PyRUA-Coder achieves 57.1% success, 3.8x that of the strongest evaluated vision-language-action or world action model. The same policy operates zero-shot and in real time on an unseen physical dual-arm robot. These results suggest that effective open-world robot use requires not more explicit reasoning, but a more expressive action representation complemented by task-relevant residual context.

### 3. Understanding and Harnessing Latent Knowledge in Large Foundation Models

[Read Paper](https://huggingface.co/papers/2612.17246)

Latent knowledge in large foundation models is defined and examined through behavioral comparisons, probes, interventions, and reuse tests to determine when models access, use, or acquire information.

### 4. JoyAI-Retail-VL: E-Commerce Native Multimodal Foundation Models

[Read Paper](https://huggingface.co/papers/2612.16321)

JoyAI-Retail-VL is a family of retail-focused multimodal language models in 27B dense, 35B-A3B mixture-of-experts, and 4B dense sizes that combines e-commerce domain data, progressive training, and efficient infrastructure to deliver strong general and retail performance under latency and cost constraints.

### 5. 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications

[Read Paper](https://huggingface.co/papers/2612.17181)

3D coding unifies programmatic representations of spatial and dynamic content, surveys generation and evaluation methods, and outlines applications and open challenges for editable, simulatable, and manufacturable 3D content.

### 6. Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation

[Read Paper](https://huggingface.co/papers/2612.15631)

Language conveys meaning through characters, images and videos capture appearance and motion in pixels, and audio records sound as a waveform. Of these representations, only language has explicit semantics at the level of words and phrases. Multimodal models typically compress visual and acoustic signals into latent representations and then learn to align them with language. To bridge this semantic gap in different representations, we propose executable code as a shared representation. Its elements specify what to render and expose the parameters that control the result. Building on this insight, we introduce Qwen-SVG, which unifies vision, language, and audio generation in a single code generation problem. CodeLanguage represents multilingual text as typeset characters or calligraphic outlines. CodeImage describes objects with paths and gradients, and CodeVideo specifies how those objects move. To bring speech, sound effects, and music into the same code document, we introduce CodeAudio, a compact representation based on the modified discrete cosine transform. A JavaScript renderer synthesizes the waveform from quantized cosine coefficients, adjustable gains, and band energies stored in the code. Across nine tasks, we demonstrate how a common code-generation formulation supports unified multimodal generation. The homepage link is https://github.com/QwenLM/Qwen-SVG

### 7. Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval

[Read Paper](https://huggingface.co/papers/2612.17335)

Streaming feed-forward 3D Gaussian Splatting (3DGS) processes a stream of input images, enabling scalable reconstruction of long sequences and scene updates as new observations arrive. However, existing methods predict pixel-aligned Gaussians and therefore generate redundant Gaussians in overlapping regions, which make the representation heavy and expensive, accumulate misalignment across chunks, and interfere with one another, corrupting the renderings of other chunks. In this paper, we present ReMemSplat (Retrieval from Token Memory for Gaussian Splatting), which extends query-based feed-forward 3DGS with two memories from which each chunk retrieves information of previous chunks, by rendering and by token selection. Since reconstructed regions need not be generated again, ReMemSplat retrieves previous Gaussians from a 3D Gaussian spatial memory by rendering them into the current views, and initializes queries only in newly observed or poorly reconstructed regions. To better recover these regions, the decoder retrieves relevant tokens from a token memory retrieval. A streaming token refiner further retrieves the existing tokens affected by the current chunk and refines them with the new ones, preventing each chunk from degrading the renderings of the others. Across five datasets, ReMemSplat outperforms offline and streaming baselines, scales to sequence lengths at which offline methods run out of memory, and supports continual scene updates.

### 8. Can Coding Agents Build Search Engines?

[Read Paper](https://huggingface.co/papers/2612.16984)

A benchmark of 47 realistic tasks evaluates coding agents on building and optimizing search engines, revealing limitations in task adaptation, quality-latency trade-offs, validation feedback use, and generalization to unseen queries.

### 9. Code as Pixels: Language Model Programs for Better Image Diffusion

[Read Paper](https://huggingface.co/papers/2612.17346)

A training-free framework uses language model programs to edit pixels at an intermediate diffusion step, enabling precise text-to-image generation and drift-free multi-turn editing without fine-tuning.

### 10. MobileRUA: An Agent Framework for Household Mobile Manipulation

[Read Paper](https://huggingface.co/papers/2612.14377)

Household mobile manipulation alternates between cross-room search and bimanual manipulation. Driving this loop with one multimodal large language model (M-LLM) faces three obstacles: constrained workspaces obscure reachability in egocentric views, slow inference precludes high-frequency control, and local views lose room context. We present MobileRUA, a generalist robot-use agent (RUA) framework coupling spatial prompts, offline language priors, and two-tier primitives. MobileRUA projects single-arm reachability masks onto the head view for stance and arm choice, builds a truncated signed distance field (TSDF) map online via simultaneous localization and mapping (SLAM), and pairs goal-level and motion-level primitives to reduce queries while preserving low-level control. Without per-task training or routing, MobileRUA (GPT-6.2-sol) achieves a 0.5485 Q-score and 42.00% success rate on 100 BEHAVIOR-1K tasks, exceeding RoboHarness V2 (0.4572, 26.00%), and reaches a 70.5 five-dimension average on 37 RobotAgentBench tasks, surpassing Codex / Astra 6.2 (62.3).
