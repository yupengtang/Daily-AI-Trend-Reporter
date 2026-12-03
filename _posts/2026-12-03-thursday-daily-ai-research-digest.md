---
layout: post
title: "Daily AI Research Papers - Thursday, December 03, 2026"
date: 2026-12-03
---

Keywords: Vision-Language Models (VLMs), Unified Multimodal Models (UMMs), diffusion backbones, VAE representations, end-to-end UMM, visual encoder, language backbone, multimodal computation

---

### 1. EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments

[Read Paper](https://huggingface.co/papers/2612.04362)

Existing benchmarks for physical AI remain concentrated on a narrow range of robotic platforms and activities, limiting their ability to assess unfamiliar embodiment use in unexpected conditions. We introduce EmbodiVerse, the first large-scale benchmark focused on open-world embodiments and task scenarios. It comprises 1,000 tasks spanning 143 embodiments, derived from real-world scenarios and constructed through a comprehensive real-to-sim pipeline. Beyond ideal operating conditions, EmbodiVerse incorporates disruptions encountered in practical deployment, evaluating adaptation to missing configuration information, sensor faults, and actuator faults. Extensive experiments reveal emerging embodiment awareness and online identification as frontier foundation models perform manipulation and locomotion across diverse morphologies. Yet translating this understanding into reliable, safe action remains challenging for precise contact control and continuous dynamic stabilization. By open-sourcing EmbodiVerse, we provide a shared platform for advancing physical AI in the open world.

### 2. Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model

[Read Paper](https://huggingface.co/papers/2612.03216)

Beers is an end-to-end unified multimodal model that preserves a pretrained vision-language model's visual encoder and language backbone to share computation across understanding, generation, and editing, using a dimension bottleneck and progressive training to achieve strong generation while retaining understanding.

### 3. Seeing Motion from the Right Perspective: Improving MLLMs with Question-Aligned Relative Trajectories for 4D Understanding

[Read Paper](https://huggingface.co/papers/2612.04349)

Quartet4D improves 4D question answering in multimodal large language models by constructing and using question-aligned relative trajectories instead of world coordinate trajectories.

### 4. DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models

[Read Paper](https://huggingface.co/papers/2612.03900)

DiffusionPOND is an online reinforcement learning framework that trains few-step generative models by matching rollout distributions using black-box rewards, removing reliance on pretrained teachers, reward gradients, or explicit likelihoods.

### 5. 3AGameFactory-GameBench: A Benchmark for Evaluating LLMs' Real-World Game Development Capabilities

[Read Paper](https://huggingface.co/papers/2612.01413)

A new full-cycle game-production benchmark evaluates large language models and multimodal generative systems across construction, asset generation, and playtesting, showing that current models cannot reliably produce complete complex games.

### 6. Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning

[Read Paper](https://huggingface.co/papers/2612.02557)

We introduce Neso, a family of open-weight robot-use agent (RUA) with 4B and 27B variants for closed-loop robot manipulation. Both models issue end-effector commands directly from task instructions, visual observa- tions, and robot state. We train Neso-27B through simulated interaction on LIBERO-Spatial tasks, without expert demonstrations or external action policies. To facilitate efficient reinforcement learning (RL) for Neso-27B, we devise Neso-RL that uses a tree-structured curriculum to accelerate exploration on full tasks, verifiable task progress to address sparse rewards, and staged context annealing to reduce the cost of long rollouts. We further distill the successful RL rollouts of Neso-27B into Neso-4B and refine it with RL to enable local deployment of RUA. On LIBERO-Spatial, post-training raises the success rate of Neso-27B from 0.2% to 70.6%, and the 4B model even reaches 71.6%. In addition, Neso-27B shows strong robustness to various task perturbations, obtaining 67.8% and 68.2% success rates on the Spatial subsets of LIBERO-Plus and LIBERO-PRO, respectively. More surprisingly, although trained only on a single-arm Franka in simulation, it achieves 60.0% zero-shot success rate on the general-pickup task of RoboDojo (dual-arm ARX-X5 in simulation) and succeeds in 12 of 40 trials on four unseen real-robot tasks (OpenARM). This study provides an efficient approach for robot-use agent training, showing promising potential for scaling and generalizing to demanding real-world tasks

### 7. WAMderer: Spatially Grounded World-Action Model for Coherent Traversals

[Read Paper](https://huggingface.co/papers/2612.04359)

Imagining traversals from sparse egocentric observations and a goal image requires predicting where to move and what to see. Yet joint generation can produce camera trajectories that disagree with viewpoint changes in the video. We introduce WAMderer, a spatially grounded world-action generation framework that jointly models camera motion and visual observations using image-aligned camera-ray tokens and shared spatiotemporal positional encoding. To capture 3D scene structure, we further introduce an auxiliary depth branch predicting depth from shared features. We incorporate goal-relative supervision to encourage movement toward the destination, and develop a geometry-guided residual consistency loss to promote coherent visual predictions across viewpoints. We construct a CARLA traversal dataset with aligned RGB, depth, and camera poses, and evaluate video-action coherence by comparing predicted trajectories with motion recovered from generated videos. Experiments on synthetic and unseen real-world benchmarks demonstrate superior performance across most metrics. Our code will be publicly released.

### 8. DriveBlox: Driving Video Generation from Code-Defined Blocks World with Instance-Level Memory

[Read Paper](https://huggingface.co/papers/2612.04169)

DriveBlox is a driving video diffusion model conditioned on a code-defined blocks world that enables precise instance and ego-motion control and long-rollout consistency through instance-level KV caching.

### 9. PrevisWorld: Benchmarking Agentic Video Creation through Multi-Level 3D Previsualization

[Read Paper](https://huggingface.co/papers/2612.02018)

A benchmark with three proxy levels evaluates how code agents and omni-reference video models interact in agentic 3D previsualization for controllable video generation.

### 10. MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution

[Read Paper](https://huggingface.co/papers/2611.36706)

Effective memory management enables personalized agents to use historical interactions and adapt to evolving user needs, and recent advances in reinforcement learning (RL) have opened new opportunities for learning memory management policies. However, memory policy learning typically relies on a harness designed in advance. As the policy improves, its remaining failure modes and learning needs change, while a fixed harness continues to organize interaction, feedback, and optimization according to its original design, which can limit further improvement. To address this challenge, this paper introduces MemRSI, a framework for learning self-improving personal memory agents through recursive policy-harness evolution. MemRSI builds a multimodal Memory Environment with a structured Memory Bank, validated operations, source evidence, and outcome feedback; initializes the manager through Memory Policy Learning with SFT and State-Conditioned GRPO (SC-GRPO); and applies Recursive Policy-Harness Evolution, in which the manager diagnoses its own failures, revises the harness, and keeps a revision only when further learning improves memory utility. On three main multimodal long-term conversational memory benchmarks, MemRSI raises the average judge score by 8.6 points over the strongest controlled baseline. A policy trained only on Mem-Gallery also improves over its untrained manager in all seven unseen evaluation settings without adaptation, by up to 11.3 points. The benefits hold across 4B, 9B, and 27B memory managers and extend to diverse answer models, including proprietary LLMs such as GPT and Claude.
