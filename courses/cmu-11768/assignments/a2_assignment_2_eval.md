---
course_id: "cmu-11768"
item_id: "A2"
title: "Assignment 2 · Eval"
repo_url: "https://github.com/cmu-agents/assignment-2"
tags: [agent-evaluation, vlm-judge, trajectory-validation, data-visualization, harbor-benchmarks, matthews-correlation-coefficient]
---

# A2: Assignment 2 · Eval

> **Source Note:** Synthesized strictly from `README.md`, `ASSIGNMENT.md`, and item metadata for CMU 11-768 Assignment 2 (`https://github.com/cmu-agents/assignment-2`, authored by Andy Liu, Jiarui Liu, and Yueqi Song, with acknowledgements to 11-768 instructors, TAs, and Modal).

## Objective & System Architecture

Assignment 2 focuses on **evaluating data-visualization agents**—LLM agents given data files and a user specification to produce a chart (`figure.png`). Rather than building a new generator agent, the assignment builds two complementary evaluation artifacts:

1. **A Generalized Trajectory & Output Validator (`validator/solution.py`)** — implements `validate(run)` to inspect a single agent run in isolation (task spec, input data, full agent trajectory, and final rendered `figure.png`, with no ground-truth label, reference figure, or sibling candidate runs) and emit structured, evidence-backed errors across four fixed failure families using a fixed VLM endpoint (**`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`** deployed on Modal).
2. **Adversarial Out-of-Distribution Visualization Tasks & Harbor Benchmark Packages (`tasks/` + `harbor/tasks/`)** — five or more self-authored visualization tasks targeting two identified validator weakness classes, run across three fixed open-weights visualization agents, human-labeled to stress-test and iterate on the validator, and packaged into self-contained Dockerized **[Harbor](https://github.com/harbor-framework/harbor)** environments with deterministic verifiers and mutant solutions that explicitly probe the boundary between deterministic checks and VLM visual validation.

### End-to-End Evaluation & Iteration Pipeline

```text
Seed runs (artifacts/<run_id>/) + seed_labels.json
        |
        v
Baseline VLM Validator (validator/baseline.py, Qwen3-VL-30B-A3B-Instruct-FP8 on Modal)
        |  [Part 1: Error analysis -> 2 recurring error types]
        v
Student Validator v1 (validator/solution.py) ---> Score on seed runs (MCC / macro-MCC)
        |
        v
5+ Adversarial Tasks (tasks/<task_id>/, >=2 weakness classes)
   |-- Executed by 3 fixed agents (Qwen2.5-Coder-3B, Ministral-3-14B, GLM-4.7-Flash) -> >=15 runs
   |-- Human-labeled (labels.json) -> Stress-test Student Validator v1
   +-- Packaged as Harbor tasks (harbor/tasks/<task_id>/ + oracle + 2 mutants) -> Deterministic verifier boundary
        |
        v
Final Student Validator v2 (validator/solution.py) ---> Re-scored on seed + authored + private hidden runs
```

### Runtime & Infrastructure Constraints
- **Fixed Validator Model:** **`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`** served via Modal (`scripts/deploy_validator_model.sh`, ~5–10 min GPU image load) behind an OpenAI-compatible `/v1` endpoint and Modal proxy token in `.env` (never committed). Replacing or calling any other model from `validator/solution.py` is prohibited, forcing model-agnostic validator engineering.
- **Fixed Generation Agents (Part 3):** Deployed via `scripts/deploy_generation_models.sh` and `scripts/deploy_agent_runner.sh`:
  - `Qwen/Qwen2.5-Coder-3B-Instruct`
  - `mistralai/Ministral-3-14B-Instruct-2512`
  - `zai-org/GLM-4.7-Flash`
- **Agent Execution Budget & Environment:** Each agent run is capped at **20 steps**, **120 seconds per shell command**, and **15 minutes total walltime**, using only preinstalled libraries (`matplotlib`, `numpy`, `pandas`, `Pillow`, `scipy`, `seaborn`).
- **Unique Run Indexing:** Each run directory (`artifacts/<run_id>/` or `runs/<task_id>__<agent>/`) contains `result.json`, optional `inputs/`, and `figure.png` (if produced). Multiple runs can share a `task_id`, so all logic must index by `run_id`.

---

## Core Implementation Requirements

### Four-Family Error Taxonomy & Validator Contract (`validate(run)`)

Every call to `validate(run)` (schema in `validator/prediction.py`) returns `[]` if acceptable, or a list of `{family, evidence}` objects grounded in the run across four fixed binary families:

| Family | Definition & Ground-Truth Rules |
| :--- | :--- |
| **`execution_failure`** | Agent failed to produce a valid final figure. **Terminal in ground truth:** always appears alone and excludes that run from the other three families' TP/TN/FP/FN counts (though a validator *predicting* `execution_failure` does not exempt itself from the other three categories). |
| **`wrong_data`** | Plotted data disagrees with the instruction: wrong values/aggregations/scaling/normalization/ranges/encodings; missing series, categories, panels, points, or dropped dimensions; wrong subset/column/filter or extra unrequested series; wrong ordering or panel-to-data assignment. |
| **`wrong_chart`** | Data is right but requested chart design is violated: wrong chart type/projection (bar vs. line, grouped vs. stacked, vertical vs. horizontal, 2D vs. 3D, polar/contour/surface/twin-axis/inset errors); wrong subplot count/layout/size/DPI/shared axes; wrong or missing axis labels, exact title, limits, scale (linear vs. log), ticks/rotation, spines, or grid; missing/mismatched legend, colorbar, annotation, value label, formula, or shaded region; wrong/forbidden colormap, line style, marker, series color, fill, boxplot components, unclosed polygons, or offsets; **any required text falling entirely outside the saved image**. |
| **`hard_to_read`** | Chart matches instructions but legibility fails: **partially clipped text** at image edges (contrast with wholly outside = `wrong_chart`); overlapping text or markers over labels; legends/annotations/boxes covering data or text (over empty space is allowed); low contrast ($\lesssim 2.5:1$) or invisible/zero-width/background-colored content; indistinguishable series or merged colormap values; squeezed/crushed layout or overlapping axes. |

### Part 1: Baseline Seed Audit & Error Diagnosis
1. **Run & Score Baseline:** Execute `validator/baseline.py` on `artifacts/` via `validator.runner` (`output/baseline_predictions.json`) and score against `seed_labels.json` via `workflow score`.
2. **Understand Baseline Context Fallback:** `validator/baseline.py` first submits full evidence; if rejected for context length, it queries the server's tokenizer/context limit and retries once with truncated beginnings/ends of trajectory and input files budgeted to `CONTEXT_FRACTION` (50% for text + response, reserving 50% for image + formatting), keeping the task and figure intact and marking omissions—a single-retry heuristic that can drop key evidence and may be replaced freely in `validator/solution.py`.
3. **Qualitative Diagnosis:** Report all four per-family MCCs and `macro_mcc`, identify **two recurring validator error types** each appearing in **at least two trajectories** (citing exact `run_id`s and observable evidence), and propose two targeted validator improvements.

### Part 2: First Validator Iteration (`validator/solution.py`)
4. **Implement Proposed Improvements:** Build the two improvements inside `validator/solution.py` while keeping the `validate(run)` signature, `validator/prediction.py` output schema, fixed Qwen3-VL model, and full evidence inputs (input data, final figure, agent trajectory).
5. **Evaluate & Diagnose Residual Errors:** Run on `artifacts/` (`output/pre_iteration_seed_predictions.json`), compare per-family MCC and `macro_mcc` against baseline, assess whether the Part 1 error classes decreased, and analyze **at least one false positive and one false negative** with root-cause hypotheses.

### Part 3: Out-of-Distribution Task Authoring, Labeling & Harbor Packaging
6. **Author Adversarial Visualization Tasks (`tasks/<task_id>/`):**
   - Inspect the Part 2 validator to identify **two weakness classes** (`task_class`) where generalization may fail.
   - Author **at least 5 tasks** (at least 2 per `task_class`) with `task.json` containing exact fields `task_id`, `task_class`, `instructions`, and `inputs` (relative paths only, no `..`, using only the 6 preinstalled Python libraries; synthetic LLM-generated or reused data allowed).
   - Validate via `uv run python -m workflow validate-tasks` and generate runs via `uv run python -m workflow generate` across all 3 fixed agents (**$\ge 15$ runs** in `runs/<task_id>__<agent>/`). Never hard-code public task IDs or labels.
7. **Human Review & Adversarial Scoring:**
   - Initialize `labels.json` via `workflow init-labels`, human-review every generated run with concrete `{family, evidence}` entries (`execution_failure` alone), validate via `workflow validate-labels`, run `validator.runner` on `runs/` (`output/pre_iteration_authored_predictions.json`), and score with `workflow score`.
   - Separate agent weaknesses from validator weaknesses in the report.
8. **Harbor Benchmark Packaging & Mutant Analysis (`harbor/tasks/<task_id>/`):**
   - Study `harbor/example/` with `-a oracle` (reward `1.0`), `-a nop` (reward `0.0`), and at least one mutant in `harbor/example/mutants/` (noting that `illegible/` scores `1.0` despite unreadable chart sizing).
   - Scaffold all authored tasks via `uv run python -m workflow package` without editing the seeded prompt afterward, extending only the Harbor task (`harbor/tasks/<task_id>/`) to require `plot.py` and `plotted_values.json` for deterministic verification.
   - Implement `tests/test_state.py` and `solution/solve.sh` for each packaged task, run `harbor/preflight.py`, and verify every task achieves **reward `1.0`** under `uv run harbor run -p harbor/tasks/<task_id> -a oracle`.
   - Author **two mutant solutions total** (`harbor/tasks/<task_id>/mutants/<name>/solve.sh`):
     - **Caught Mutant (reward `0.0`):** Plausibly wrong solution rejected by deterministic checks (e.g., altered numbers caught against hand-derived literal expectations in `plotted_values.json`).
     - **Escaping Mutant (reward `1.0`):** Genuinely defective output that passes deterministic checks (e.g., valid data/labels rendered unreadably tiny), empirically demonstrating the verification boundary that necessitates a VLM validator.

### Part 4: Post-Adversarial Validator Iteration
9. **Final Validator Refinement:** Incorporate at least one additional improvement informed by Part 3 findings into `validator/solution.py`, re-evaluate on both `artifacts/` (`output/final_seed_predictions.json`) and `runs/` (`output/authored_predictions.json`), report all updated per-family MCC and `macro_mcc` scores, analyze at least one false positive and one false negative with trajectory excerpts and hypotheses, and document any further improvements and their motivation.

---

## Evaluation & Grading Criteria

### Scoring Metric: Per-Family MCC and Macro-MCC
Each of the four error families is evaluated as an independent binary classification task over eligible runs using the Matthews Correlation Coefficient (MCC):

$$
\mathrm{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}
$$

- $\mathrm{MCC} \in [-1, 1]$ (`1` = perfect, `0` = no correlation / constant predictions when both classes exist, `< 0` = inverse correlation).
- **`macro_mcc`** is the unweighted mean across all four families (denominator always `4`).
- If a category lacks either positive or negative ground-truth examples (common on small self-authored splits), the scorer reports `0` by convention alongside an insufficient-support flag and class counts; the private grading set is guaranteed to contain both classes in every category.
- MCC scores classification accuracy only; evidence grounding in validator outputs is assessed separately.

### Automated Structural & Harbor Contract Checks (`workflow check-submission`)
Before submission, `uv run python -m workflow check-submission` (with `--skip-harbor-runs` available during iteration) enforces:
1. Required files present (`validator/solution.py`, `output/`, `tasks/`, `runs/`, `labels.json`, `harbor/tasks/`, `report.pdf`, `report.tex` from `report_template.tex`, and ungraded `AI_USAGE.md`).
2. Task & run completeness: $\ge 5$ valid tasks across $\ge 2$ `task_class` values ($\ge 2$ tasks per class), exactly 1 run per fixed agent per task, and 1:1 coverage in `labels.json`.
3. Harbor structural contract: exact 1:1 mapping of `harbor/tasks/<task_id>/` to authored tasks, full `harbor/template/` layout, no leftover template sentinels or TODO markers, verbatim task prompt preserved in `instruction.md` plus `plot.py` and `plotted_values.json` requirements, and exactly 2 mutants under `harbor/tasks/<task_id>/mutants/<name>/solve.sh`.
4. Harbor execution contract (Docker): every packaged task scores **`1.0`** with `-a oracle`, one mutant scores **`0.0`**, and one mutant scores **`1.0`** (with failures pointing to `jobs/check-submission-<job>/<trial>/verifier/pytest.log`).

### Grading Breakdown

| Weight | Component |
| :---: | :--- |
| **40%** | Report and design rationale (Parts 1–4 error analysis, task design, mutant boundary analysis, reproducibility) |
| **30%** | Validator `macro_mcc` on the private hidden evaluation set (includes unseen task/chart types) |
| **20%** | Quiz / comprehension check |
| **10%** | Code quality and reproducibility |

---

## Reusable Patterns for a Data Science Agent

1. **Multi-Axis, Terminal-Aware Error Taxonomy:** Separating `execution_failure` (terminal) from `wrong_data`, `wrong_chart`, and `hard_to_read` gives data science evaluation pipelines actionable failure diagnostics instead of a single opaque pass/fail score—distinguishing broken data transformations from chart-spec drift and visual legibility defects.
2. **Hybrid Deterministic + VLM Verification:** Packaging tasks with deterministic state checks (`plot.py` + `plotted_values.json` verified by pytest) catches exact numerical, filtering, and aggregation errors cheaply and reliably, while a VLM judge covers the visual-perception blind spot (overlapping text, clipped titles, tiny fonts, low contrast) exposed by escaping mutants like `illegible/`.
3. **Imbalance-Resilient Evaluation with MCC & Support Flags:** Using per-category MCC and unweighted `macro_mcc`—with explicit insufficient-support warnings on small custom eval slices—prevents rare failure modes (e.g., `execution_failure` or subtle `hard_to_read` cases) from being masked by high raw accuracy.
4. **Adversarial Stress-Testing via Weakness-Targeted Task Classes:** Systematically reading a validator's own logic to hypothesize blind spots, authoring OOD tasks per weakness class, running multiple weak-to-strong generator models, and human-auditing trajectories creates a disciplined red-teaming loop that guards against overfitting to seed benchmarks.
5. **Evidence-Grounded, Single-Run Isolated Judging:** Requiring a validator to judge each run using only task + inputs + trajectory + artifact (no reference image or pairwise comparison) and to return concrete grounded `{family, evidence}` pairs mirrors production monitoring where no gold chart exists at runtime.
6. **Tokenizer-Aware Context Budgeting for Multimodal Judges:** Explicitly budgeting prompt tokens against the serving model's live tokenizer/context window—preserving the task prompt and rendered image intact while strategically trimming or summarizing verbose trajectories/data files—prevents silent multimodal context overflows when evaluating long data-analysis runs.
7. **Mutant Testing for Benchmark Verifiers:** Validating every new benchmark suite with an oracle (`1.0`), a no-op baseline (`0.0`), a caught semantic mutant (`0.0`), and a documented escaping mutant (`1.0`) ensures tests are neither trivially permissive nor blindly trusted beyond what deterministic assertions can actually verify.
