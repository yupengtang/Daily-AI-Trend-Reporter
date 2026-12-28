---
layout: post
title: "Daily AI Research Papers - Monday, December 28, 2026"
date: 2026-12-28
---

Keywords: multimodal large language models (MLLMs), 3D reconstruction, streaming spatial reasoning, prediction heads, dense depth, camera pose, hidden states, causal pass

---

### 1. One Native MLLM to Unify Streaming Spatial Reasoning and Reconstruction

[Read Paper](https://huggingface.co/papers/2612.41456)

Uspace is a native multimodal large language model that unifies streaming spatial reasoning and 3D reconstruction by decoding per-frame depth and camera pose from hidden states while answering spatial questions and deciding when to respond, aided by a temporal vision encoder called StreamLink.

### 2. Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule

[Read Paper](https://huggingface.co/papers/2612.34357)

Angle-Scheduled Muon replaces Muon's implicit step decay with an explicit angular-step schedule that scales updates relative to current weight norms, improving language modeling and image classification with minimal overhead.

### 3. Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent

[Read Paper](https://huggingface.co/papers/2612.37610)

Talk2Switch and SHINE let robots respond to spoken task revisions without resetting the environment, using shared scene memory and self-improvement to raise instruction and interaction success.

### 4. Don't Just Flag Errors, Show Models a Way Forward - SteerGen: Steering LLM agents with data-temporal policies

[Read Paper](https://huggingface.co/papers/2612.39241)

A declarative temporal policy language with precomputed checks and corrective feedback steers LLM agents toward policy-compliant task completion, improving accuracy on benchmarks.

### 5. NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale

[Read Paper](https://huggingface.co/papers/2612.41334)

Moving large language models between existing GPU and NPU stacks can change their predictions and parameter updates. For AI infrastructure engineers, reproducing, diagnosing, and fixing these discrepancies across software versions can be time-consuming. Users with limited NPU experience may be unsure what to change when their results differ from a GPU baseline. We introduce NumericBridge, an open-source framework for diagnosing and mitigating numerical discrepancies across inference, supervised fine-tuning, and reinforcement learning. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments, identify the cause, implement and verify a fix, and draft an upstream pull request. We also establish an open community where developers extend shared cases with new measurements, tests, and fixes that agents can reuse in later investigations. By December 2026, the NumericBridge community had documented 1,109 cases, 677 issues, and 279 validated repairs. Contributors had also submitted 45 pull and merge requests to 21 upstream projects, with three already merged.

### 6. Skydive Duo: Bridge, Don't Swallow -- Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech

[Read Paper](https://huggingface.co/papers/2612.27098)

Bridging modalities matters. It determines how a large language model (LLM) perceives, reasons over, and acts upon continuous sensory streams without sacrificing post-trained intelligence. Yet prevailing designs either force the LLM to swallow raw tokens via brute-force alignment that degrades reasoning, or chain frozen models through discrete text harnesses that strip paralinguistic cues, sever gradients, and enforce turn-by-turn waiting. Observing that frozen linear layers backpropagate exact input-activation gradients while concurrent listening and speaking share one linguistic-acoustic prior across separate causal histories, we introduce Skydive Duo, a differentiable latent bridging framework. Skydive Duo couples a frozen LLM with a lightweight speech tower via layer-wise low-rank additive projections, and reuses that single frozen LLM and shared speech tower across four state-isolated lockstep streams trained on natural two-track dialogues with non-destructive silence gating. Across frozen 27B and 313B Mixture-of-Experts (MoE) backbones, it updates under 1% of parameters with zero text-path drift for 4.30x real-time unified speech understanding and synthesis, while full-duplex weight symmetry cuts trainable parameters by 44.7% and delivers 160 ms first-audible responses. Even with listening-stream text emission shut off, where text relays fail, latent bridging answers unseen spoken queries, composes frozen speech experts to surpass the 130B monolith Chimera-130B, and couples frozen Wan2.1 video diffusion with a 100% frozen pi0.5 policy (15.0% lower LIBERO error), showing that foundation models need not swallow every modality when differentiable latent bridging can grow specialist organs around drift-free anchors.

### 7. Obs2Act: Co-Evolving Reusable Tools and Task Experience from Structured Execution Feedback

[Read Paper](https://huggingface.co/papers/2612.40783)

Obs2Act co-evolves text-based strategic memory with self-checking executable perception tools via a shared Blackboard, improving long-horizon embodied manipulation success and efficiency without parameter updates.

### 8. Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training

[Read Paper](https://huggingface.co/papers/2612.37545)

Basil 1B is a compute-efficient block diffusion language model that matches larger diffusion models and outperforms same-size autoregressive models on reasoning tasks while generating tokens rapidly.

### 9. Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait

[Read Paper](https://huggingface.co/papers/2612.40074)

Language models can encode the meaning of traits like animal weight in internal representations that influence seemingly unrelated numerical outputs, with the effect shaped by existing knowledge and architecture.

### 10. UniVA-Skill: A Full-Stack Agent Harness for Video Production Automation

[Read Paper](https://huggingface.co/papers/2612.37753)

Video models can now render shots that hold up in an advertisement or a short film. A single prompt still rarely yields a film that a client would accept. Commercial work must follow the brief, keep production craft consistent across shots, and remain accountable and editable after delivery. We present UniVA-Skill, an open-source full-stack harness that equips the UniVA Plan-Act agent for this kind of production. The harness packages production knowledge as 99 Skills and seven Pipelines over 33 media tools. One protocol serves coding agents, a resumable service, and a Web timeline editor. Two mechanisms carry a creator's decisions from brief to film. Skill-to-Workflow Planning turns the brief into a storyboard for review, an execution contract with frozen prompts, and checks for the output. Approval-Bound Execution lets a media call run only if it matches the plan version that a person approved. In two paired Seedance 2.5 examples, the planned films meet 16 of 16 brief criteria and direct generations meet 11 of 16. Only the planned films show the pursuit across cuts and the camera entering a noodle bar. The same records also locate a failure. At 12.75 s, the chase film cuts within a camera move that the plan and the request both specify as continuous.
