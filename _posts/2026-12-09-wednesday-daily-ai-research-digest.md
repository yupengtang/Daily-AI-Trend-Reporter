---
layout: post
title: "Daily AI Research Papers - Wednesday, December 09, 2026"
date: 2026-12-09
---

Keywords: AI research, machine learning, deep learning

---

### 1. LoopViM: Looped Visual Memory Transformer

[Read Paper](https://huggingface.co/papers/2612.11715)

Looped transformers reuse parameters for iterative reasoning, but full attention incurs costs linear in recurrent depth and quadratic in input token count. We introduce LoopViM, a looped visual memory transformer that supports recurrent visual reasoning through a compact working memory while retaining dense features for fine-grained prediction. Initialized from sampled input features, the memory persists across recurrent iterations and is updated jointly with the dense features. At each iteration, it gathers evidence from the dense context and redistributes the resulting information to guide subsequent feature updates. Training a single model across memory capacities and recurrent depths enables both quantities to be adjusted at inference time. Experiments on multi-view 3D reconstruction show comparable quality to the full-attention recurrent baseline (DVLT) with 4.7x less computation, or a 37.8% higher mean task score at comparable compute. Runtime profiling at 1,000 views across five presets shows approximately 3x-12x speedups. These results position compact working memory as a practical interface for efficient iterative spatial reasoning.

### 2. Code Any Shape: Feedforward 3D Program Generation from a Single Image

[Read Paper](https://huggingface.co/papers/2612.11712)

Most 3D shapes are represented as meshes or other dense formats, which are unstructured and difficult to edit. Code offers a compelling alternative: programs express shapes as structured, editable compositions of parametric operations and can be generated autoregressively by leveraging the priors of large language models. However, existing image-to-program methods are either restricted to mechanical CAD models or rely on iterative render-and-compare agents that incur high inference costs. To bridge this gap, we present Code-Any-Shape, a vision-language model that generates image-aligned 3D programs in a single forward pass. Specifically, we introduce GeoFunc, a unified general-purpose geometry language, and construct CAS-600K, a large-scale corpus of 617K image-3D-code triplets spanning 19.8K categories across five domains, alongside the CAS-Bench evaluation benchmark. Trained on this data via supervised fine-tuning and reinforcement learning with hierarchical execution-grounded rewards, Code-Any-Shape demonstrates strong visual-geometric alignment. Extensive experiments show that it surpasses frontier proprietary models in geometric accuracy, matches agent-based methods at roughly 200x lower cost, and achieves state-of-the-art performance on CAS-Bench and three external benchmarks.

### 3. Action Decision Models for Computer Use

[Read Paper](https://huggingface.co/papers/2612.11711)

Action Decision Models learn reusable action preferences from privileged teacher lookahead to improve computer-use task success and support test-time scaling and actor learning.

### 4. How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies

[Read Paper](https://huggingface.co/papers/2612.11710)

Test-time scaling is increasingly used to improve visual generation, yet it remains unclear how best to select and combine scaling strategies given their tradeoffs in accuracy, latency, throughput, compute cost, and visual quality. We study this question by systematically evaluating test-time strategies including sampler-depth scaling, breadth-oriented parallel sampling, step-by-step construction, iterative refinement, and hybrid breadth-depth policies for compositional text-to-image generation. Our results show that the preferred strategy depends on prompt complexity and cost assumptions: parallel sampling remains competitive for simpler prompts and high-throughput settings, while iterative refinement becomes increasingly useful as prompts require more object, spatial, numeric, and relational bindings. Surprisingly, step-by-step generation does not consistently inherit the benefits of step-by-step reasoning in language models, since early visual decisions about field of view, layout, scale, and resolution can constrain later edits. Across fixed budgets, our proposed hybrid policies often provide the strongest accuracy-cost tradeoff through combinations of exploration, construction, and refinement. With only an 8-step Qwen-Image-2.1-Turbo and Inkling 2 Mini, our best hybrid policy beats GPT-Image-2.6 (flare) in prompt adherence on GenEval2 and T2I-CoReBench, and matches Nano Banana 2 and Pro on the latter, at lower cost per prompt. Finally, we show that refinement-based scaling is bottlenecked by verifier and editor reliability, and that adaptive routing can recover much of the benefit of fixed hybrid policies at lower average cost in a proof-of-concept study on Qwen-Image. Together, our findings provide practical guidance for scaling test-time compute in visual generative models.

### 5. WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild

[Read Paper](https://huggingface.co/papers/2612.11709)

Driven by large-scale, multi-domain 3D data, recent monocular 3D detectors generalize across novel categories, scenes, and cameras. However, most only support simple, direct prompts (e.g., category names, points, boxes) to identify targets. Natural requests, by contrast, often specify targets implicitly: they describe objects by appearance and spatial relations, indicate them through intent, or compose multiple constraints that current detectors struggle to handle. To fill this gap, we present WorldGround3D, an any-prompt monocular 3D grounding system in-the-wild: given an image and a free-form language query, we identify all intended objects and predict their metric 3D boxes. To this end, we develop WorldGround3D-Engine to convert 3D detection annotations into referring and reasoning queries with verified target sets, constructing WorldGround3D-1M (over 1M training queries) and WorldGround3D-Bench, a 17K-query human-reviewed benchmark spanning appearance, spatial referring, intent, and compositional reasoning. Finally, we train WorldGround3D, a VLM-based model that interprets visual and language prompts and decodes the complete target set in parallel. WorldGround3D achieves leading results on WorldGround3D-Bench, outperforming the strongest baseline by 11.0 ODS. Notably, it also generalizes to conventional 3D detection: WorldGround3D remains on par with the state-of-the-art WildDet3D on Omni3D, while surpassing it on WildDet3D-Bench and in zero-shot transfer to unseen Argoverse 2 and ScanNet.

### 6. WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling

[Read Paper](https://huggingface.co/papers/2612.11702)

Recent advances in LLM-based 3D modeling have made it possible to pair agent-built coarse proxies with video diffusion renderers, enabling a hybrid generation paradigm for interactive video world models. Scaling this paradigm requires models to handle diverse proxy types and varying levels of detail while maintaining consistent appearance across long trajectories and repeated visits. However, existing datasets are limited in scale and cover a narrow range of proxy fidelities and modalities, with short trajectories that lack sufficient loop closures for learning long-term consistency. To address these limitations, we introduce WorldRender, a comprehensive dataset for proxy-conditioned world modeling. It pairs RGB videos with colored and white-box proxies at three levels of detail, covering diverse local revisits and long traversals in both first- and third-person views. Each sequence also includes aligned ground-truth depth, normals, optical flow, and material buffers. To improve long-horizon consistency, we also develop a geometry-guided memory mechanism that retrieves complementary historical views as references for subsequent generation. Trained on WorldRender, the resulting model produces high-quality videos and surpasses state-of-the-art closed-source models in revisit consistency. Finally, we introduce a benchmark to evaluate appearance memory across scenes and revisit intervals, enabling systematic comparisons of how well models retain generated content under proxy control.

### 7. Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with Sparse Edit Maps

[Read Paper](https://huggingface.co/papers/2612.11698)

A sparse editing method updates only the latent tokens corresponding to a local edit, preserving unedited content and reducing diffusion transformer computation while enabling map-guided and drift-free multi-turn editing.

### 8. Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own

[Read Paper](https://huggingface.co/papers/2612.11691)

When one model learns from another, what crosses between them? Correct answers cannot say, because an imported answer looks like one the student already knew. A teacher's mistakes can: each is a tracer with a known owner. We follow teachers' natural mistakes through three routes of post-training (distilling the teacher's reasoning, fine-tuning on the student's own samples that reach the teacher's answers, and reinforcement learning rewarded by those answers) and test each mistake on new versions of its training problem, against a randomized twin whose label is correct. One quantity organizes the results: the probability p with which the student already gives a label. We prove that imitation pulls a label with weight 1-p, hardest where the student never gives it, while every learner that selects among the student's own samples pulls with a weight that vanishes at p=0. Distillation therefore imports mistakes the student never made. Selection cannot import. It entrenches the mistakes a student shares with its teacher, by blocking the correction the rest of the data would deliver, while accuracy holds or rises. Auditing the labels a student partly agrees with removes 79% of the extra wrong labels it keeps on training problems, against 21% for auditing where it disagrees, and cuts +5.0 points more on new problems under RL. Across GSM8K, MATH and code, distillation imports without a sample, while selection acts only on what the student samples.

### 9. MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding

[Read Paper](https://huggingface.co/papers/2612.11687)

MedNav combines a large language model agent with a rule-enforcing knowledge graph to generate CPT codes from operative notes, improving coding accuracy and compliance while enabling targeted surgeon input.

### 10. WorldBind: Explicit Correspondence Makes 4D Composition Easy

[Read Paper](https://huggingface.co/papers/2612.11686)

WorldBind is a single model for 4D composition that uses paired RGB and XYZ inputs to explicitly link guidance videos to reference images and is trained on monocular videos with cross-time reprojection.
