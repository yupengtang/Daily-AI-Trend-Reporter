---
layout: post
title: "Daily AI Research Papers - Tuesday, December 08, 2026"
date: 2026-12-08
---

Keywords: mixture-of-experts backbone, streaming video model, character interaction, video editing, code-driven gaming, Vidu S3-Avatar, Vidu S3-Editing, Vidu S3-Game

---

### 1. Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming

[Read Paper](https://huggingface.co/papers/2612.05429)

Vidu S3 is a family of real-time 1080p video models for character interaction, video editing, and code-driven gaming, built on mixture-of-experts backbones and supporting synchronized stereo views for spatial interaction.

### 2. Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots

[Read Paper](https://huggingface.co/papers/2612.05701)

A six-level framework for embodied intelligence evaluates how deployed systems retain and improve capabilities, and an audit of 24 systems finds no public evidence meeting full criteria for sustained autonomous improvement due to short physical runs and missing matched controls.

### 3. CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting

[Read Paper](https://huggingface.co/papers/2612.05662)

CoReSplat is a coverage-aware scaffold refinement framework that improves query-based feed-forward 3D Gaussian reconstruction by sampling angular coverage and using scene-ray geometric attention to refine positions and aggregate multi-view evidence under a fixed primitive budget.

### 4. ReGIC: Reciprocal Geometry Guidance with Image-Layer Coupling for Physically Stable Single-Image Amodal Scene Reconstruction

[Read Paper](https://huggingface.co/papers/2612.07983)

Single-image amodal scene reconstruction requires complete object shapes that remain faithful to the observation and compatible with their surroundings. Independently generated shapes can exhibit geometric incompatibilities that pose and scale alignment alone cannot resolve, while monocular estimates can misrepresent the relative structure of partially occluded objects. We introduce ReGIC, a training-free framework that combines complementary priors from pretrained 3D object generation and monocular geometry estimation models. Reciprocal Geometry Guidance (RGG) uses object-relative depth to optimize the image features of a frozen scene refiner, and the refined geometry guides object regeneration in its scene context. Token Routing for Image-Layer Coupling (TRIC) reduces geometric disagreement across same-view images with different occlusion configurations. It routes corresponding tokens within a frozen encoder according to surface persistence, followed by one scalar alignment per image. Homography-based Rectification with adaptive framing aligns scene crops with the pixel-aligned generator's object-centered camera and accommodates observed geometry within its generation volume. On 80 3D-FRONT scenes, ReGIC improves geometric accuracy and achieves 97.31% source-view IoU and 84.48% stability. Across three AI-generated scenes and two captured SPIn-NeRF scenes, ReGIC also achieves the highest mean source-view IoU and physical stability among the seven methods evaluated on each set.

### 5. UniGaussianGPT: Unified Autoregressive Understanding and Generation of Composable 3D Gaussian Scenes

[Read Paper](https://huggingface.co/papers/2612.07585)

Recent 3D generative models mostly refine whole scenes through diffusion. Autoregressive models offer a complementary paradigm that builds Gaussian scenes step by step from what already exists. Yet the resulting scenes are neither recognizable nor complete, as they carry no semantics and rendering-driven fitting leaves occluded surfaces hollow. We introduce UniGaussianGPT, a unified autoregressive framework that recognizes content as it builds composable 3D Gaussian scenes. Because each cell holds an object fragment, naming it requires the same object-level context that decides what comes next. A per-cell readout therefore predicts categories after each feature token in the shared causal state, adding no tokens. To prevent hollow objects, complete targets and 3D attribute supervision preserve surfaces rendering rarely sees. On 3D-FRONT, UniGaussianGPT achieves state-of-the-art semantic segmentation, visual fidelity, and layout coherence, surpassing dedicated 3D and multi-view segmenters. Ablations further confirm that semantic supervision improves generated layouts.

### 6. LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents

[Read Paper](https://huggingface.co/papers/2612.04831)

LongMemOS is a deterministic Rust memory operating system for enterprise AI agents that avoids LLM and learned-embedding inference at write time while maintaining long-horizon memory through encrypted append-only storage, graph indexing, and conflict tracking.

### 7. Structuring Robotic Harnesses Through Adversarial and Collaborative Play

[Read Paper](https://huggingface.co/papers/2611.37676)

Robotic harnesses let foundation models solve physical tasks through generated code policies. However, these policies still struggle to remain robust to variations in objects and their locations, camera views, or backgrounds, and to generalize across tasks. In this paper, we argue that refining a code policy only on the given task and scenes leaves failures in new scenes or tasks undetected until deployment. Inspired by how coaches rally with players to expose weaknesses and teach new skills, we introduce RALLY, a harness-agnostic framework that structures policy refinement as a two-player game. Alice is an additional agent that reads the policy of an existing harness (Bob) and proposes environment variations or related tasks on which Bob refines it. We consider two settings. To improve policy robustness, Alice acts as an adversary and proposes task-preserving variations (e.g., camera views or object positions) meant to break the current policy. To help the policy generalize across tasks, Alice acts as a collaborator and proposes related tasks (e.g., manipulating a different object), and Bob extends the same policy to solve each new task. We refine all policies on LIBERO. With Alice as an adversary, RALLY raises zero-shot success for ASPIRE (+19.9%), RHO (+15.0%), and GaP (+13.7%) on LIBERO-Pro, LIBERO-Plus, and LIBERO-MAX. With Alice as a collaborator, policies refined on one task of a suite reach 62.8% average success on the suite's other tasks, compared with 11.7% without Alice. Notably, RALLY enables Sonnet 5.5 to outperform Fable 5.2 at a third of its cost, and our simulation-refined policies succeed in 92.5% of real-robot trials on new tasks.
