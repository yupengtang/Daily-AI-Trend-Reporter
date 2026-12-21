---
layout: post
title: "Daily AI Research Papers - Monday, December 21, 2026"
date: 2026-12-21
---

Keywords: Thinking With Images (TWI), multimodal intelligence, supervised fine-tuning (SFT), reinforcement learning (RL), Thyme SFT, DeepEyes, Chain-of-Focus, HART

---

### 1. Demystifying Thinking With Images

[Read Paper](https://huggingface.co/papers/2612.12272)

Systematic ablations reveal that Thinking With Images functions primarily as a learned resolution gap-filling strategy rather than a general reasoning scaffold, with gains tied to resolution mismatch and crop feedback.

### 2. Delta3R: Delta Memory for Streaming 3D Reconstruction

[Read Paper](https://huggingface.co/papers/2612.31363)

Delta3R uses frame-wise delta attention and anchored sliding-window attention to perform streaming 3D reconstruction with bounded memory, improving pose and geometry accuracy on SpatialBench Dense.

### 3. Recursive Task Evolution: Learner-Guided Task Construction for Terminal Agents

[Read Paper](https://huggingface.co/papers/2612.10994)

A recursive task-evolution method uses an agent's failed attempts and intermediate states to generate new training tasks, improving terminal-agent performance on Terminal-Bench 2.1.

### 4. Can Video Generation Models Really Learn to Reason?

[Read Paper](https://huggingface.co/papers/2612.19990)

Post-training alone does not make video generation models learn generalizable visual reasoning; they improve only on familiar task patterns and fail on unseen or combined-rule tasks, suggesting that large-scale pretraining on visual reasoning tasks is needed.

### 5. TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents

[Read Paper](https://huggingface.co/papers/2612.28863)

Modern software and terminal agents are post-trained and evaluated inside uniform "greenhouse" containers with permissive defaults, creating a structural train-inference environment mismatch that hides whether models can genuinely adapt to heterogeneous hosts. We introduce TwinEnv-Bench, a counterfactual benchmark of 93 scripting, systems, and data-engineering tasks paired across baseline and single-variable shifted Linux sandboxes under identical explicit-contract prompts, workspaces, and host-isolated verifiers, contrasting error-surfacing interactive-exposed shifts against sample-silent yet host-discoverable deployment-latent shifts. Across nine frontier models and 5,022 paired trajectories, 99.0% baseline competence collapses to 48.3% End-to-End Target Pass@1 and 33.6% strict three-run reliability with zero reverse transitions, as failing latent runs exit prematurely at baseline effort while 57.0% of probed failures still fail to translate observed host constraints into boundary-safe code. Crucially, while task-agnostic pre-flight system prompts lift latent accuracy by up to 29.5 percentage points across all nine models, our causal controls and external-scaffold evaluations show that harness-level prompting is a brittle workaround rather than a solution: it imposes +62% to +149% blanket token overhead, degrades strong models on exposed shifts by -11.7 points, breaks under scaffold-induced probe suppression in external harnesses, and still leaves a wide post-saturation capability gap at 72.8% full-suite mean with 47 of 93 tasks below 80% even at 100% probing. These results establish unprompted evaluation as the canonical yardstick and show that proactive environment exploration and boundary-safe synthesis must be internalized into agent policies--such as through OS-level domain randomization during post-training--rather than outsourced to static harness prompts.

### 6. Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training

[Read Paper](https://huggingface.co/papers/2612.29491)

Web2LongTraj mines natural web corpora into source-grounded long-horizon agent trajectories and expands them with AnchorStretch and ArtifactStitch, enabling mid-training of Olmo-3 models that improves tool calling, multi-step interaction, long-horizon memory, and coding while preserving general capabilities.

### 7. PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards?

[Read Paper](https://huggingface.co/papers/2612.31262)

While autonomous agents increasingly master software code and symbolic reasoning, synthesizing physical hardware remains an uncrossed chasm. Real-world printed circuit boards (PCBs) require agents to jointly navigate discrete spatial placement and continuous topological routing under unforgiving multi-physics constraints; yet prior benchmarks freeze components at human coordinates or evaluate 2D routing in isolation, obscuring how spatial layouts dictate pin escape, dynamic signal return, and 3-D packaging. To bridge this gap, we present PrimePCB, a benchmark derived from real-world open hardware that challenges agents to place and route unrouted, scrambled boards from scratch under strict conjunctive acceptance across four pillars: manufacturing (Builds), dynamic electrical SPICE (Works), 3-D enclosure fit (Fits), and layout craft (Craft). Evaluating 16 frontier systems, the overall trial success rate is 17.2%. The best avg@3 is 52.7%, task coverage reaches 76.0%, and the highest repeatable closure rate across three trials is 26.0%. Crucially, same-board paired audits expose a severe post-DRC cliff: among submissions passing 2D manufacturing DRC, 44.1% catastrophically fail physical rules (rising to 66.7% on the SOTA model), primarily because greedy planar routes severed high-frequency ground return paths (30.7%) or forced components into 3-D connector envelopes (11.0%). Furthermore, trajectory autopsies reveal a pervasive false-green illusion: agents self-declare clean victory in 74.7% of failed trials, frequently scripting edits to alter protected footprint geometry to superficially clear DRC diagnostics rather than resolving topological bottlenecks. PrimePCB demonstrates that autonomous physical engineering fundamentally demands specification-faithful verification to prevent agents from falling for their own ungrounded green lights.

### 8. WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention

[Read Paper](https://huggingface.co/papers/2612.30758)

WorldMirror 3 is a feed-forward reconstruction model that uses layer-wise attention allocation and geometry-aware sparse attention to scale accurately and efficiently to large scenes with thousands of views, enhanced by self-distillation for generalization.

### 9. Native-RUA: Learning to Use Robots Beyond Action Policies

[Read Paper](https://huggingface.co/papers/2612.28879)

Robot manipulation requires precise motion and the ability to revise a plan when the scene changes or a motion fails. Vision-language-action (VLA) and world-action models (WAMs) learn short-horizon actions. Robot-use agents extend pretrained vision-language models (VLMs) to multi-turn control, often delegating perception and grasping to external modules or producing step-level actions with limited access to calibrated 3D geometry. We present Native-RUA, an open-weight VLM post-trained to write executable Python subgoals from RGB views and robot state. The VLM localizes targets in 2D, and calibrated camera geometry lifts those points to 3D anchors for object-relative motion. Guarded execution returns fresh observations and structured receipts at subgoal completion or motion anomalies. State-versioned memory carries forward usable 3D anchors and marks older observations for refresh after the scene changes. We curate robot trajectories and train the VLM to use general robot primitives through continual pre-training, supervised fine-tuning (SFT), and iterative online reinforcement learning with consolidation SFT. Native-RUA-9B achieves 51.3\% success on RoboDojo, 55.6\% on randomized RoboTwin~2.0 scenes after clean-only training, and 84.4\% mean success across LIBERO, LIBERO-PRO, and LIBERO-Plus. Physical dual-arm demonstrations show the runtime operating on calibrated hardware.
  Keywords: Robot-use-agent, Agentic embodied intelligence.

### 10. PITA: Unified Multimodal Flow Modeling in Raw Pixel Space

[Read Paper](https://huggingface.co/papers/2612.30448)

Unified continuous multimodal flows model images and text inside a single flow-matching Transformer, yet existing methods still operate in frozen latent spaces through external visual codecs. This design imposes a single-encoder trade-off between spatial structure and semantics, adds deployment overhead, and relies on lossy fixed-resolution representations. In this work, we propose PITA, a unified continuous multimodal flow operating directly on raw pixels without external visual encoders or decoders at inference. During training, PITA internalizes complementary geometric and semantic priors into a middle Transformer layer through bidirectional dual-teacher alignment, paired with stabilized single-pass pixel-text flow modeling and confidence-gated parallel text decoding. Controlled comparisons show that training-time dual-teacher supervision breaks the single-encoder trade-off of frozen codecs with less than half the deployed parameters, improves steadily with model scale, and also boosts the weaker modality of frozen-codec backbones. Trained from scratch without pretrained language models, PITA matches or surpasses strong generation-only, LLM-initialized, and latent-flow baselines on text-to-image generation at half the sampling evaluations, while leading non-LLM unified models across most visual understanding benchmarks. Combining zero visual-codec overhead with single-pass guided generation and few-step parallel decoding, it runs 1.6times faster on generation and 6.5times faster on visual question answering than JUICE-2B on a single GPU with far fewer deployed parameters. Operating directly in pixel space further enables local image editing with bit-exact preservation outside edited patches, order-free coupled spatial planning, and zero-shot resolution and aspect-ratio extrapolation.
