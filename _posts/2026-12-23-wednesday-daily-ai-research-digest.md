---
layout: post
title: "Daily AI Research Papers - Wednesday, December 23, 2026"
date: 2026-12-23
---

Keywords: desktop agents, on-device models, cloud inference, long-horizon tasks, hybrid inference, cloud-only inference, model-specific working contexts, shared execution history

---

### 1. WorkX: A Privacy-first and Cost-efficient AI Assistant

[Read Paper](https://huggingface.co/papers/2612.36899)

WorkX combines on-device and cloud inference for desktop agents, selecting models per turn and using shared context and device optimizations to cut cloud usage and speed decoding while preserving moderate task performance.

### 2. MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction

[Read Paper](https://huggingface.co/papers/2612.35593)

Computer-use agents (CUAs) are moving toward real-time human-AI desktop collaboration. However, existing open-source CUAs remain turn-based and rely on heavyweight reasoning, failing to meet real-time requirements, whereas emerging full-duplex multimodal models (e.g., MiniCPM-o 4.5) are designed primarily for spoken dialogue and fall short on desktop tasks. This paper presents MiniSkydive, a training-free full-duplex agent for real-time computer use and interaction. MiniSkydive is based on three core designs. First, we decouple continuous audio-visual perception from action execution, allowing the agent to act proactively as the user speaks and respond immediately to interruptions. Second, we unify fast execution (System 1) and slow reasoning (System 2) over a shared context, combining low-latency GUI control with on-demand deliberate planning. Third, we pair a compact rolling context with on-demand recall of raw interaction history, bounding context length without losing memory details. Coupling these designs enables responsive desktop collaboration and reliable long-horizon computer use. We conduct experiments to validate the effectiveness of MiniSkydive. On desktop tasks, MiniSkydive matches deliberative CUAs on OSWorld-Verified with 18.4% fewer steps while surpassing the real-time CUA Freefall by 28.1%. On our controlled real-time benchmark Skydive-Arena, we reveal a clear gap between current open-source agents and closed-source Skydive, yet MiniSkydive still surpasses the real-time CUA Open-Skydive by 22.6% in normalized score. For streaming interaction on OmniInteract, it outperforms all full-duplex and omni-modal baselines (e.g., Gemini 2.5 Flash Live and MiniCPM-o 4.5) by at least 12.9% in Global IA-QTF1, delivering a more responsive and reliable user experience.

### 3. Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots

[Read Paper](https://huggingface.co/papers/2612.35514)

We study agentic humanoid robot learning through self-improving motion synthesis, leveraging coding agents' reasoning, tool use, and continual learning. Our approach rests on three insights: (1) high-DoF whole-body motion can be produced by editable code, (2) comparing kinematic references with physical execution reveals kinematic-dynamic mismatches, and (3) language-only recursive self-improvement distills verified reflections, tools, and skills into transferable context without weight updates. We present SIMON, built on code as self-improving motion synthesis: it writes 50 Hz whole-body motion programs, executes them via a physical verifier (our odometry-aware global tracker HERO-S), diagnoses failures, and distills skills. From scratch, with language specifications and no motion priors or walking policy, SIMON solves 98.4% of 1,856 simulated scenes in one session/group (100.0% across eight), beating a learned-walking agent (76.5%) and a local tracker (56.6%). Transferred context lifts first-attempt manipulation success from 34.7% to 77.3% (vs. 20.7% isolated). On public benchmarks with onboard vision, zero demos, and zero weight updates, SIMON solves 89/90 SIMPLE layouts agent-free over HERO-S (90/90 online, vs. 87/90 ATLAS, 84/90 best 100-demo policy) and reaches 48.3% on 40-task HumanoidDojo under disclosed low-level control (vs. 30.8% best 50-demo policy; 48.8% vs. 4.8% GPT-6-Astra on default starts). Beyond simulation, SIMON enables three applications: compiling skills into an agent-free generator yields ~600K episodes for agentic sim-to-real (53/60 real trials); running on hardware without simulation enables test-time RGB-D learning across six two-stage tasks (60.0% over 10 trials/task; 54.0% on five unseen tasks without task priors); and rollout revision improves agentic motion retargeting by +2.1% to +4.8%.

### 4. AstraBrain-Agent: Real-Time Agentic Robotics for Concurrent Human Interaction and Standing Roles

[Read Paper](https://huggingface.co/papers/2612.30173)

Agentic robotics pairs foundation models with structured runtime harnesses to plan, invoke skills, and recover from failures without task-specific retraining. Existing systems typically target single-episode, object-centric manipulation with fixed goals and allow execution to pause during deliberation. Robots with proactive standing roles in open spaces shared with people must operate continuously as people come and go. Such roles include engaging passersby, welcoming customers at storefronts, and guiding visitors. The environment continues to change while the robot deliberates, and people may interrupt or revise their requests during execution. The robot must maintain autonomy across successive interactions. We present AstraBrain-Agent, a real-time agentic robotics architecture with a fault-isolated, dual-rate runtime harness governed by five explicit invariants. System~1 handles live spoken interaction and safety stops, while System~2 manages the role asynchronously. The runtime combines bounded event-sourced memory, causal ownership of outputs to prevent stale decisions from taking effect, and declarative skills with enforced guardrails. Its design is independent of the skill executor and supports reuse across robot embodiments. It also allows for future extensions, including manipulation policies and gated self-improvement. We hold the foundation models fixed across comparisons to isolate the effects of the architecture. In extended on-robot runs, AstraBrain-Agent operates stably, with no observed increase in foreground interaction latency during concurrent reasoning. We also conduct controlled ablations of self-action provenance and task guidance. Finally, we present a reproducible evaluation protocol that keeps the environment active during deliberation and uses a minimal-pair benchmark for proactive social interaction.

### 5. Looping Can Improve LLM Self-Assessment

[Read Paper](https://huggingface.co/papers/2612.36998)

Increasing recurrent computation in looped large language models improves confidence calibration and discrimination more cost-effectively than extending explicit reasoning, although overconfidence remains.

### 6. Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE

[Read Paper](https://huggingface.co/papers/2612.37744)

Mixture-of-experts (MoE) models activate few experts per token yet keep all routed experts in memory, so one fixed checkpoint cannot serve diverse memory budgets. Training separate checkpoints per tier multiplies storage, whereas width-sliced supernets distort pretrained projections, one-shot pruners break reasoning closure, and conventional joint distillation can disrupt correct predictions at smaller budgets. We present Nested-MoE, a lightweight two-stage framework that adapts one pretrained MoE into a strictly nested family of intact-expert sub-models across memory budgets. First, recalibrated backward expert ordering removes intact experts across memory boundaries using signed cross-expert interactions, refreshed layer inputs, and ending-position retention to preserve reasoning closure. Second, verifier-protected joint distillation trains pairs of sub-models on the same offline teacher responses. When the smaller sub-model passes verification, we block the larger sub-model's direct weight gradients on their overlapping routed experts for that prompt. Across seven multimodal MoE backbones (Qwen, GLM, and DeepSeek) and nine benchmarks, Nested-MoE achieves higher average accuracy than static expert pruning baselines before recovery, exceeds width-sliced supernets by 10 to 36 points after recovery, and surpasses Sandwich KD on six models. For example, at half capacity, Qwen3.5-35B-A3B retains 97.1% of teacher accuracy with 45.9% less BF16 weight memory, and DeepSeek-V4.1-Flash retains 98.4% with 134.5 GiB (28.8%) less memory. Our code is publicly available at https://github.com/Transl9/Nested-MoE and our models at https://huggingface.co/collections/Transl/nested-moe.

### 7. BeyondDRC: Stress-Testing LLM Agents Against Human Experts in Analog IC Layout

[Read Paper](https://huggingface.co/papers/2612.35410)

A new benchmark evaluates LLM-generated analog circuit layouts beyond basic verification, showing that most passing layouts still degrade under physical stress tests, while concise guidelines reduce these losses more effectively than visual feedback or in-loop diagnostics.

### 8. AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation

[Read Paper](https://huggingface.co/papers/2612.37602)

We introduce AlienLab, a benchmark for evaluating whether AI agents can discover new scientific laws through their own experiments. AlienLab consists of 116 ray-traced 3D laboratories built from university-level experiments in physics, chemistry, biology and earth science, with three instances each and 348 in total. Compared to prior benchmarks, AlienLab features three key advancements. First, each instance replaces one to three real-world laws with alien laws that are new to the agent yet known to the evaluator. Second, agents discover laws as in a real laboratory, operating its instruments and observing in images every outcome that an alien law affects. Finally, AlienLab evaluates discovery beyond prediction: a law counts as grounded only when the agent's hypothesis predicts held-out tests and the agent's own experiments support it. Our evaluation of 20 models highlights a significant performance gap between the best proprietary and open-weight models. An attempt is complete when the agent grounds every alien law and claims no change that the laboratory does not have. GPT-6.3-Astra completes 80.2% of instances, while the best open-weight model (i.e., DeepSeek-V4.1-Flash-1214) completes 14.7%. Error analysis and control experiments show that open-weight models often misread their images and claim changes that the laboratory does not have. Test-time scaling shows that more reasoning effort helps every model we test. These findings offer insights for developing AI scientists that discover new laws through their own experiments.

### 9. RwR: Reconstructing High-Resolution Features without Reconstruction Loss

[Read Paper](https://huggingface.co/papers/2612.36271)

Directly supervising predicted upsampling kernels with oracle kernels derived from high-resolution–low-resolution feature affinity produces transferable universal feature upsamplers that prioritize semantic coherence over low-level shortcuts.

### 10. AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning

[Read Paper](https://huggingface.co/papers/2612.31345)

A robot-use agent trained with a complementary toolset and reflection-guided self-training generalizes from simulation to unseen real-world objects and tasks while achieving high success rates and faster execution.
