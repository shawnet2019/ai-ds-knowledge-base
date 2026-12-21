---
course_id: "cmu-11768"
item_id: "A1"
title: "Assignment 1 · Harness"
repo_url: "https://github.com/cmu-agents/assignment-1"
tags: [agent-harness, react-loop, tool-calling, context-compaction, agent-skills, programmatic-tool-calling]
---

# A1: Assignment 1 · Harness

> **Source Note:** Synthesized strictly from `README.md`, `ASSIGNMENT.md`, and item metadata for CMU 11-768 Assignment 1 (`https://github.com/cmu-agents/assignment-1`, authored by Weiwei Sun and Saujas Vaduguru with feedback from 11-768 course staff).

## Objective & System Architecture

Assignment 1 builds a domain-agnostic **ReAct agent harness** (`Agent` in `src/assignment/agent/base.py`) that lets an LLM observe and act in remote sandboxed environments via interleaved environment observations, chain-of-thought reasoning, and tool actions, and then instantiates that same base harness across two concrete domains:

1. **`CodeAgent` (`src/assignment/agent/code_agent.py`)** — operates inside a cloud **Modal** terminal sandbox (`/testbed`) to reproduce, fix, verify, and submit patches for software engineering issues, first repairing a pinned buggy `chess_app` and then solving a longer-horizon vendored SWE-bench issue (`django__django-15368`) with model-driven context compaction.
2. **`ChessAgent`** — reuses the exact shared ReAct and compaction loop from Parts 1–2 to play White against the repaired chess server's deterministic Black bot, progressing from direct move tool calls to stateless lookahead simulation, sandboxed Python programmatic tool calling, and skill-guided search.

### End-to-End Component Flow

```text
                SWE-Bench issue (django__django-15368)
                      |
                      v
buggy chess app -> CodeAgent -> fix.patch -> repaired chess server (Modal HTTPS)
                      |                                  ^
                      | (shared base Agent:              | (play_move, simulate_move,
                      |  ReAct loop + compaction +       |  run_python -> sandbox_python.py,
                      |  progressive-disclosure skills)  |  invoke_skill)
                      +------------------------------> ChessAgent
```

### Runtime & Infrastructure Architecture
- **Environment & Dependencies:** Managed via `uv` and `make setup` (which also verifies the pinned `chess_app` source commit); pre-flight checks run via `make doctor` without launching sandboxes or spending tokens.
- **LLM Client:** OpenAI-compatible Chat Completions interface configured via `.env` (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL=deepseek/deepseek-v4-flash-0731`, `OPENAI_MAX_RETRIES=5`), with `Agent.query_language_model` handling tool registration, inference parameters, step counting, retries, and grading request logs (`api_prompt`, `api_responses`).
- **Cloud Sandboxing:** All agent-generated shell commands and Python snippets execute inside remote **Modal** containers (`Environment.execute`, `CHESS_TIMEOUT=1800` for chess sessions), isolated from the local agent process; stale containers can be inspected/terminated with `modal container list` and `modal container stop <container ID>`.

---

## Core Implementation Requirements

### Part 1: Base ReAct Harness, Coding Agent, Skills & Chess App Repair

1. **Domain-Agnostic Prompt Construction (`TODO(1.1.a)` — `Agent.build_prompt`):**
   - Maintain interaction state across turns and emit a Chat Completions message sequence (`system`, `user`, `assistant`, `tool`) usable by any subclass.
   - Follow standard role ordering: one leading `system` message, a `user` task message before assistant turns, and every `assistant` message followed by linked `tool` observation messages (or a `user` message).
   - Preserve prior reasoning, actions, and observations without modifying `Agent.query_language_model` or its grading logs.

2. **Coding Agent Prompts (`TODO(1.1.b)` — `CodeAgent`):**
   - Build `CodeAgent`'s system and task prompts for `Agent.build_prompt`.
   - Embed the environment's host metadata verbatim in the system message:
     ```text
     <system_information>
     {
       "machine": <machine>,
       "release": <release>,
       "system": <system>,
       "version": <version>
     }
     </system_information>
     ```

3. **Shared ReAct Loop (`TODO(1.2)` — `Agent.run`):**
   - Orchestrate the full loop in the base `Agent` (never duplicated in subclasses): query the LLM for reasoning/actions, extract tool calls, execute them to append linked observations, detect completion by setting `Agent.finished`, handle text-only recovery and cleanup, and raise `StepLimitError` when `step_limit` is exceeded.

4. **Coding Tool Dispatch (`TODO(1.3)` — `CodeAgent.execute_tool_calls`):**
   - Expose `execute` and `send_message` (defined in `src/assignment/agent/tools.py`), routing `execute` through `Environment.execute` on the Modal sandbox while permitting model overrides of optional parameters.
   - Return one `{"role": "tool", "tool_call_id": str, "content": str}` message per tool call (supporting multiple calls per assistant response).
   - Match observations to tool calls within the same assistant action (provider IDs like `call_0` may repeat across turns and must not be assumed globally unique).
   - Convert malformed JSON arguments and unknown tool names into recoverable `tool` observations rather than raising unhandled exceptions.

5. **Progressive-Disclosure Agent Skills (`TODO(1.4)`):**
   - Implement the minimal [Agent Skills protocol](https://agentskills.io/home) over `Agent.skills_path` (e.g., `tasks/code-skills/submit-task`, which teaches the agent to save its final diff to `patch.txt`).
   - Validate `skills_path`, discover one `SKILL.md` per child directory, parse YAML frontmatter between `---` fences, and map each skill `name` to concise catalog `metadata` (for the system prompt) plus complete `content` (returned when the model calls `invoke_skill`).
   - Raise a clear `ValueError` on duplicate skill names or missing/malformed frontmatter.
   - Enforce strict gating: when `skills_path` is `None` (no skills loaded), the system prompt must not mention `patch.txt` or submission instructions.

6. **Chess App Bug Repair (`make run-code-agent` / `make check-part1`):**
   - Run `CodeAgent` (`deepseek/deepseek-v4-flash-0731`) on `tasks/chess-terminal-move/problem_statement.md` inside `/testbed` to emit `artifacts/fix.patch` and `artifacts/part1-trajectory.json`, without editing `chess_app/` directly.

### Part 2: Model-Generated Context Compaction

7. **Working-Memory Summarization (`TODO(2.1)` — `Agent.compact_context`):**
   - Implement model-generated context compaction inside shared `Agent` (no provider-specific compaction endpoints).
   - Prompt the model for concise factual working memory preserving: objective, constraints, files, commands, edits, concrete results, failed approaches, tests, blockers, and next action.
   - Summarize only an older prefix of the history while keeping the original `system`/`user` task messages verbatim and preserving at least the latest complete assistant action together with all its linked `tool` observations.
   - Ensure `build_prompt` reflects the compacted history with reduced active prompt length, while leaving `api_prompt` and `api_responses` untouched.

8. **Threshold-Triggered Compaction Hook (`TODO(2.2)`):**
   - Call `maybe_compact_context()` before each new action request in `Agent.run` (the helper estimates active tokens, checks the threshold, and logs compaction events).

9. **SWE-bench Evaluation & Token-Usage Study (`django__django-15368`):**
   - Run the vendored `django__django-15368` instance with `COMPACT_THRESHOLD=6000` (`artifacts/django__django-15368.patch`, `artifacts/django__django-15368-trajectory.json`) and a full-context baseline with `COMPACT_THRESHOLD=0`.
   - Confirm the compacted run triggers at least one compaction, materially reduces active context, and passes `make check-swebench INSTANCE=django__django-15368`.
   - Document token-usage trends and context tradeoffs across both runs in `artifacts/token-usage-analysis.md`.

### Part 3: `ChessAgent`, Interface Ablation & Programmatic Tool Calling

10. **Live Move Tool (`TODO(3.1.a)` & `TODO(3.1.b)` — `play_move` & `_play_move`):**
    - Define the OpenAI function-tool schema `play_move` accepting exactly one required string parameter `move` in UCI notation (e.g., `e2e4`, `e7e8q`) with extra arguments rejected (`additionalProperties: false`).
    - Implement `_play_move` in `src/assignment/agent/chess_tools.py` (isolated so the remote sandbox can import the same tool definitions) to `POST {"move": <uci>}` to `/api/move` and return serialized JSON.
    - Catch malformed JSON, non-object arguments, missing/non-string fields, server-rejected moves/positions, and transport failures, returning `<chess_error>...</chess_error>`.
    - Update `last_state`, format observations via `format_state` (which already includes board, Black's reply, and next legal moves), set `finished` from `game_over`, and execute **at most one move** when parallel `play_move` calls appear in a single turn (rejecting subsequent parallel calls recoverably because board state mutated).

11. **Observation Interface A/B Experiment:**
    - Run 4 preconfigured Make targets (`make run-obs-deepseek-no-legal`, `make run-obs-deepseek-legal`, `make run-obs-gpt-oss-no-legal`, `make run-obs-gpt-oss-legal`) comparing board-only vs. board-plus-legal-moves observations across two models.
    - Record total `play_move` calls, illegal-move rejections, invalid-move rate, and whether `game_over: true` was reached in `artifacts/observation-experiment.md`.

12. **Stateless Lookahead Simulation (`TODO(3.3.a)` & `TODO(3.3.b)` — `SIMULATE_MOVE_TOOL` & `_simulate_move`):**
    - Define `simulate_move(fen, move=None)` calling `POST /api/simulate` via `ChessAgent.chess_client` without mutating live game state.
    - A six-field FEN alone returns that position and its legal moves; a FEN plus UCI move returns the state after one ply for either side (`fen`, `squares`, `turn`, `legal_moves`, and terminal-result fields), with validation and transport errors wrapped in `<chess_error>...</chess_error>`.

13. **Sandboxed Programmatic Tool Calling (`TODO(3.4)` — `RUN_PYTHON_TOOL` & `_run_python`):**
    - Execute model-written Python strictly inside the Modal sandbox (never locally) by base64-encoding `code` and invoking via `env.execute`:
      ```text
      python /opt/assignment/sandbox_python.py <port> <base64-code>
      ```
    - Inside the sandbox, snippets call `simulate_move` and `play_move` as ordinary synchronous Python functions.
    - Return the runner's single JSON object (`stdout`, `stderr`, `error`) verbatim; treat a snippet's Python exception as a normal runner result inside `error`, and convert a non-zero sandbox command exit code (via `exception_info` or `stderr`) or argument-parsing failures into `<chess_error>...</chess_error>`.
    - After every snippet executes, **re-read the live board**, update `last_state` and `finished`, and append the formatted live state to the observation so the model does not replay an already-committed move.

14. **Skill-Guided Programmatic Play (`TODO(3.5)` — `_invoke_skill` & `select-move`):**
    - Implement `_invoke_skill(skills, arguments)` for `ChessAgent`, registering `INVOKE_SKILL_TOOL` only when `--skills-path` is provided (`tasks/chess-skills`, containing `select-move`), returning `<chess_error>...</chess_error>` on lookup/argument errors.
    - Run `uv run assignment-play-chess --programmatic-tools --skills-path tasks/chess-skills --trajectory artifacts/part3-python-skill-trajectory.json` and produce a trajectory that combines `invoke_skill`, `run_python` calling `simulate_move` to search, and a single `play_move` to commit.

---

## Evaluation & Grading Criteria

### Test Suites, Constraints & Verification
- **Public vs. Private Tests:** `make test` runs fast, offline, non-billable unit tests covering prompt construction, truncation, step limits, malformed/unknown tools, and patch submission. Private tests additionally evaluate cleanup on failure, duplicate/malformed skills, parallel chess tool calls, transport errors, artifact consistency, patch replay in fresh testbeds, and real Modal integration.
- **Replay-Based Grading:** The autograder replays submitted patches and JSON trajectories without making new LLM API calls. Each rubric row is graded independently so one failed stochastic run does not erase unrelated implementation credit.
- **Hard Rules:** Never edit `tests/`, `tasks/`, or `chess_app/`; never modify provided logging/cleanup or duplicate the ReAct loop in subclasses; never hard-code task solutions; never expose or commit `.env`/API credentials; only use the intended tool set per agent configuration.

### 100-Point Grading Rubric

| Part | Criterion | Points | Verification Evidence |
| :---: | :--- | :---: | :--- |
| 1 | Prompt construction and valid action/observation history | 6 | Private unit tests |
| 1 | ReAct lifecycle, text-only recovery, step limit, cleanup, trajectory | 6 | Private unit tests |
| 1 | Coding-tool dispatch, recoverable errors, patch submission | 6 | Private unit tests |
| 1 | Chess patch applies and passes private/regression tests | 8 | Patch replay in fresh testbed |
| 1 | Skill discovery and `invoke_skill` behavior | 4 | Private tests |
| 2 | Compaction trigger and model-generated summary | 6 | Private tests and trajectory |
| 2 | Original instructions and complete recent tool step remain valid | 6 | Private tests and trajectory |
| 2 | Auditable compaction materially reduces active context | 4 | Compaction events and usage |
| 2 | Full context vs. compaction token usage analysis report | 4 | `artifacts/token-usage-analysis.md` |
| 2 | SWE-bench patch passes `FAIL_TO_PASS` and `PASS_TO_PASS` | 8 | Patch replay (`check-swebench`) |
| 3 | `play_move` schema and registration | 4 | Private tests |
| 3 | `play_move` state updates and recoverable errors | 6 | Private tests |
| 3 | Basic chess trajectory reaches a terminal state | 4 | Trajectory and `game-result.json` |
| 3 | Four-run observation A/B experiment is complete | 4 | Four trajectories + four results |
| 3 | Observation A/B experiment report | 4 | `artifacts/observation-experiment.md` |
| 3 | `simulate_move` stateless behavior and errors | 6 | Private unit/integration tests |
| 3 | `run_python` sandbox execution, state refresh, errors | 6 | Private tests with sandbox stand-in |
| 3 | Skill trajectory combines skill, programmatic search, and live move | 6 | Trajectory replay |
| — | Complete, parseable, rule-compliant submission | 2 | Archive validation (`src/`, `artifacts/`, `AI_USAGE.md`) |
| | **Total** | **100** | |

### Required Submission Deliverables
A single ZIP containing modified files under `src/assignment/agent/` (plus `src/assignment/prompts.py` only if changed), `AI_USAGE.md`, and 17 artifacts:
- **Part 1:** `artifacts/fix.patch`, `artifacts/part1-trajectory.json`
- **Part 2:** `artifacts/django__django-15368.patch`, `artifacts/django__django-15368-trajectory.json`, `artifacts/token-usage-analysis.md`
- **Part 3:** `artifacts/part3-trajectory.json`, `artifacts/game-result.json`, 8 observation A/B files (`part3-{no-legal-moves,legal-moves}-{deepseek,gpt-oss}{,-result}.json`), `artifacts/observation-experiment.md`, and `artifacts/part3-python-skill-trajectory.json`.

---

## Reusable Patterns for a Data Science Agent

1. **Domain-Agnostic Base ReAct Loop with Clean Subclass Hooks:** Centralizing prompt assembly, step limits, compaction triggers, retries, and trajectory logging in a base `Agent` lets the same execution harness power SQL/Python coding agents, notebook debugging agents, and API-driven decision agents without duplicating control-flow bugs.
2. **Recoverable Tool Error Envelopes (`<chess_error>` / Tool Observations):** Turning schema violations, malformed JSON, unknown tool names, domain rejections, and network timeouts into structured `tool` observations—rather than crashing the orchestrator—lets data science agents self-correct bad SQL queries, malformed plotting specs, or flaky warehouse calls mid-trajectory.
3. **Scoped Tool-Call Correlation & State-Mutating Parallelism Guards:** Matching `tool_call_id` strictly within the current assistant turn (avoiding global-uniqueness assumptions on IDs like `call_0`) and capping state-mutating parallel tool calls to at most one execution per turn prevents silent corruption when an agent issues competing mutations (e.g., concurrent schema migrations or table overwrites).
4. **Prefix-Only Working-Memory Compaction with Separate Audit Logs:** Compacting only older history prefixes into a structured checklist (objective, files, commands, edits, failed approaches, tests, blockers, next action) while pinning the original system/task prompt and the latest complete assistant-plus-tool turn keeps long-running EDA and modeling sessions within context budgets without breaking tool-call pairing or polluting raw evaluation logs (`api_prompt`/`api_responses`).
5. **Progressive-Disclosure Skills (`SKILL.md` Frontmatter Catalog + `invoke_skill`):** Advertising only skill names and brief descriptions in the system prompt and loading full procedural instructions on demand keeps prompts lean when equipping a DS agent with dozens of workflows (e.g., feature validation, experiment tracking, report publishing), while strict validation catches duplicate/malformed skill definitions early.
6. **Sandboxed Programmatic Tool Calling with Post-Execution State Reconciliation:** Passing base64-encoded Python into an isolated container (`sandbox_python.py`) where tools are exposed as synchronous functions enables tight multi-step search/analysis loops (e.g., hyperparameter sweeps or candidate query evaluation) in one LLM turn; separating snippet exceptions (`error` JSON field) from container crashes and re-reading live state afterward prevents stale-world hallucinations.
7. **Actionable Observation Design (Affordances in Observations):** As tested in the legal-moves A/B experiment, surfacing valid action affordances alongside state observations (such as valid schema columns, available metric keys, or allowed pipeline transitions) directly reduces invalid-call rates compared to forcing the model to infer legality from raw state alone.
