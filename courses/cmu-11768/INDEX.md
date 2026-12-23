# 11-768: AI Agents

- **Institution:** Carnegie Mellon University
- **Term:** Fall 2026
- **Instructors:** Graham Neubig, Daniel Fried
- **Course URL:** https://www.cmu-agents.com/#/schedule

## Lectures

| ID | Title | Date | Tags |
|---|---|---|---|
| L01 | [Course Overview: What Is an Agent?](lectures/01_course_overview_what_is_an_agent.md) | Tue, Aug 25 | ai-agents, agent-harness, react-loop, tool-use, reinforcement-learning, llm-systems |
| L02 | [Agent Capabilities 1: Tool Use](lectures/02_agent_capabilities_1_tool_use.md) | Thu, Aug 27 | tool-use, constrained-decoding, codeact, mcp, parallel-tool-calling, agent-evaluation |
| L03 | [Agent Capabilities 2: Context Management for Long-Context Agents](lectures/03_agent_capabilities_2_context_management_for_long_context_age.md) | Tue, Sep 1 | long-context, kv-caching, context-compaction, linear-attention, sparse-attention, positional-encoding |
| L04 | [Agent Capabilities 3: Skills and Memory](lectures/04_agent_capabilities_3_skills_and_memory.md) | Thu, Sep 3 | agent-memory, agent-skills, progressive-disclosure, skill-induction, workflow-memory, memory-consolidation |
| L05 | [Agent Capabilities 4: Planning, Task Decomposition, and Multi-Agent Coordination](lectures/05_agent_capabilities_4_planning_task_decomposition_and_multi_a.md) | Tue, Sep 8 | agent-planning, task-decomposition, multi-agent-coordination, replanning, long-horizon-agents, plan-and-execute |
| L06 | [Domains 1: Coding Agents](lectures/06_domains_1_coding_agents.md) | Thu, Sep 10 | coding-agents, code-models, agent-evaluation, swe-bench, reinforcement-learning, code-world-models |
| L07 | [Computer Use Agents](lectures/07_computer_use_agents.md) | Tue, Sep 15 | computer-use-agents, gui-agents, vision-language-models, agent-evaluation, simulated-environments, reinforcement-learning |
| L08 | [Training 1: Supervised Fine-Tuning (SFT)](lectures/08_training_1_supervised_fine_tuning_sft.md) | Thu, Sep 17 | supervised-fine-tuning, agent-training, trajectory-distillation, loss-masking, agent-data-protocol, rl-cold-start |
| L09 | [Training 2: Reinforcement Learning Basics](lectures/09_training_2_reinforcement_learning_basics.md) | Tue, Sep 22 | reinforcement-learning, policy-gradient, reinforce, rest-em, grpo, dr-grpo |
| L10 | [Domains 3: Deep Research Agents](lectures/10_domains_3_deep_research_agents.md) | Thu, Sep 24 | deep-research-agents, rubric-evaluation, reinforcement-learning, evolving-rubrics, reasoning-aware-retrieval, citation-verification |
| L11 | [Training 3: Advanced RL Algorithms](lectures/11_training_3_advanced_rl_algorithms.md) | Tue, Sep 29 | reinforcement-learning, credit-assignment, async-rl, importance-sampling, reward-shaping, on-policy-distillation |
| L12 | [Training 4: RL Systems](lectures/12_training_4_rl_systems.md) | Thu, Oct 1 | rl-systems, distributed-training, inference-optimization, async-rl, token-in-token-out, multi-lora |
| L13 | [Safety 1: Agent Safety](lectures/13_safety_1_agent_safety.md) | Tue, Oct 6 | agent-safety, threat-modeling, red-teaming, sandboxing, least-privilege, runtime-monitoring |
| L14 | [Frameworks 1: OpenHands](lectures/14_frameworks_1_openhands.md) | Thu, Oct 8 | openhands, agent-frameworks, software-agent-sdk, coding-agents, agent-automations, skill-refinement |
| L15 | [Frameworks 2: Orchestration and Monitoring](lectures/15_frameworks_2_orchestration_and_monitoring.md) | Tue, Oct 20 | workflow-orchestration, langgraph, agent-monitoring, execution-traces, trajectory-analysis, behavioral-clustering |
| L16 | [Agents and the Future of Work](lectures/16_agents_and_the_future_of_work.md) | Tue, Oct 27 | future-of-work, agent-evaluation, human-agent-collaboration, rubric-evaluation, benchmark-design, agent-safety |
| L17 | [Interaction 1: Multi-Agent Interaction](lectures/17_interaction_1_multi_agent_interaction.md) | Thu, Oct 29 | multi-agent-systems, agent-coordination, test-time-compute, user-simulators, emergent-communication, scalable-oversight |
| L18 | [Interaction 2: Human-Agent Interaction](lectures/18_interaction_2_human_agent_interaction.md) | Tue, Nov 10 | human-agent-interaction, mixed-initiative, user-mental-modeling, prediction-powered-inference, rubric-critic, code-comprehension |
| L19 | [Search 1: Reranking and Critic Models](lectures/19_search_1_reranking_and_critic_models.md) | Thu, Nov 12 | test-time-compute, repeated-sampling, best-of-n, self-consistency, iterative-refinement, harness-optimization |
| L20 | [Search 2: Tree Search](lectures/20_search_2_tree_search.md) | Tue, Nov 17 | tree-search, mcts, world-models, test-time-compute, task-decomposition, multi-agent-planning |
| L21 | [How to Trust Your AI Agents](lectures/21_how_to_trust_your_ai_agents.md) | Thu, Nov 19 | agent-evaluation, reliability, calibrated-trust, benchmarks, verification, earned-autonomy |

## Assignments

| ID | Title | Tags |
|---|---|---|
| A1 | [Assignment 1 · Harness](assignments/a1_assignment_1_harness.md) | agent-harness, react-loop, tool-calling, context-compaction, agent-skills, programmatic-tool-calling |
| A2 | [Assignment 2 · Eval](assignments/a2_assignment_2_eval.md) | agent-evaluation, vlm-judge, trajectory-validation, data-visualization, harbor-benchmarks, matthews-correlation-coefficient |
| A3 | [Assignment 3 · Training](assignments/a3_assignment_3_training.md) | reinforcement-learning, grpo, async-rl, importance-weighting, sequence-extension, tinker-api |

## Recommended Papers

| Paper | Year | Referenced In | Tags |
|---|---|---|---|
| [ReAct: Synergizing Reasoning and Acting in Language Models](../../papers/2210.03629_react_synergizing_reasoning_and_acting_in_lan.md) | 2022 | L02 | react, reasoning-and-acting, llm-agents, tool-use, chain-of-thought, interactive-decision-making |
| [Toolformer: Language Models Can Teach Themselves to Use Tools](../../papers/2302.04761_toolformer_language_models_can_teach_themselv.md) | 2023 | L01, L02 | tool-use, self-supervised-learning, llm-agents, api-calling, in-context-learning, gpt-j |
| [WebArena: A Realistic Web Environment for Building Autonomous Agents](../../papers/2307.13854_webarena_a_realistic_web_environment_for_buil.md) | 2023 | L04, L07, L16, L20, L21 | webarena, web-agents, computer-use, agent-evaluation, benchmark-design, accessibility-tree |
| [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](../../papers/2310.06770_swe_bench_can_language_models_resolve_real_wo.md) | 2023 | L06, L14, L16, L21 | swe-bench, coding-agents, agent-evaluation, program-repair, benchmark-design, long-context |
| [VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks](../../papers/2401.13649_visualwebarena_evaluating_multimodal_agents_o.md) | 2024 | L07, L19, L20, L21 | visualwebarena, multimodal-agents, web-agents, set-of-marks, agent-evaluation, benchmark-design |
| [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](../../papers/2402.03300_deepseekmath_pushing_the_limits_of_mathematic.md) | 2024 | L09, L10, L11 | grpo, reinforcement-learning, mathematical-reasoning, math-pretraining, policy-optimization, process-supervision |
| [Tree Search for Language Model Agents](../../papers/2407.01476_tree_search_for_language_model_agents.md) | 2024 | L19, L20 | tree-search, best-first-search, inference-time-compute, web-agents, value-functions, test-time-scaling |
| [Recursive Agent Optimization](../../papers/2605.06639_recursive_agent_optimization.md) | 2026 | L05, L12, L17, L20, A3 | recursive-agents, reinforcement-learning, multi-agent-systems, inference-time-scaling, long-context, credit-assignment |
| [Multi-Agent Computer Use](../../papers/2606.01533_multi_agent_computer_use.md) | 2026 | L05, L07, L15, L17, L20 | multi-agent-systems, computer-use-agents, dag-planning, dynamic-replanning, vm-isolation, long-horizon-agents |
