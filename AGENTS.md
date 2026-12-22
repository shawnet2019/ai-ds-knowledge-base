# Agent Instructions — AI & Data Science Knowledge Base

## 1. Repository & Tracking
- **Repo:** `shawnet2019/ai-ds-knowledge-base` (WSL2 Ubuntu, Python via `uv`).
- **GitHub Progress Tracker:** Issue **#3** (`https://github.com/shawnet2019/ai-ds-knowledge-base/issues/3`) — *CMU 11-768 Knowledge Base Progress Tracker*.
- **Quota Guardrail (Google AI Pro):** Max **3 items per batch**, with **>= 5 hours** between batches.

## 2. Context Budget & Anti-Crash Rule (Mandatory)
- **One PDF per thread:** Synthesize **STRICTLY ONE PDF** (`slides.pdf` or `paper.pdf`) per conversation thread.
- **Always remind the user to run `/clear`** before starting the next lecture or paper so PDFs never stack and crash context summarization.
- **Overflow fallback:** If a single PDF overflows context on its own, extract its text to `/tmp/<item>_slides.txt` via Python instead of opening the raw PDF directly.

## 3. Synthesis & Formatting Standard
Match `courses/cmu-11768/lectures/04_agent_capabilities_3_skills_and_memory.md` and `docs/METADATA_SCHEMA.md`:
- **Strict grounding:** Ground strictly in the current item's `raw/` sources (`gemini_prompt.md` + that item's files only). Never allow cross-lecture bleed.
- **YAML frontmatter:**
  - Always double-quote `title:` whenever it contains a colon (`:`).
  - Course notes require `course_id`, `item_id`, `title`, and `tags`.
  - Use compact lowercase `kebab-case` YAML list for `tags: [...]`.
  - Use `slides_url` for actual lecture slides and `primary_paper_url` / `reference_urls` for companion papers or technical reports—never overload `slide_url` with a paper PDF.
- **Markdown & LaTeX:**
  - Never wrap the output file in an outer ```` ```markdown ```` fence.
  - Use GitHub-compatible LaTeX only (`$...$` inline and `$$...$$` display).
  - Leave a blank line above and below every `$$...$$` block.
  - No Unicode math symbols inside math expressions.
  - Escape angle brackets inside math (e.g., `\text{\lt API\gt}`).

## 4. Verification, Bundling & Publishing Workflow
After synthesizing items in a batch, run all checks before committing:

```bash
uv run python -m scripts.validate_notes
uv run python -m unittest discover -s tests -v
uv run python -m scripts.build_bundles
uv run python -m scripts.build_bundles
uv run python -m scripts.prep_synthesis --course cmu-11768
```

- Confirm `validate_notes` and all unit tests pass.
- Run `scripts.build_bundles` **twice** and confirm idempotent, clean output (`Canonical Markdown sources were not modified.`).
- Confirm `prep_synthesis` marks synthesized course items as `[DONE]`.
- Commit and push via local `git` (keeps large `llms-full.txt` diffs fast and clean):
  ```bash
  git add courses/ papers/ playbooks/ llms.txt llms-full.txt
  git commit -m "Add CMU 11-768 <ITEM_IDS> notes and refresh bundles"
  git push
  ```
- Use **GitHub MCP** on Issue **#3**:
  1. Check off completed items in the issue body (`issue_write`, `method: "update"`).
  2. Post a short batch summary comment (`add_issue_comment`) with the commit hash, tags, and total bundled doc count.

## 5. Remaining Paced Schedule & Source Notes
- **Current Baseline:** `29` bundled canonical docs (`24/24` CMU 11-768 + `2/27` CMU 11-711 + `3` pillar papers).
- **Completed:**
  - **CMU 11-768 (`24/24`):** `L01–L21` (`L01–L14` from `slides.pdf` + `transcript.md`; `L15–L21` from `slides.pdf` only, refresh later when lecture recordings post) and `A1–A3` (`README.md` + `ASSIGNMENT.md`).
  - **CMU 11-711 (`2/27`):** `L01–L02`.
  - **Pillar Papers (`3`):** `Toolformer (2302.04761)`, `ReAct (2210.03629)`, `DeepSeekMath (2402.03300)`.
- **Batch 6 (Complete):** `L19`, `L20`, `L21` *(done, `slides.pdf` only; refresh later when videos post)*.
- **Batch 7 (Complete):** `A1`, `A2`, `A3` *(done, `README.md` + `ASSIGNMENT.md`)*.
- **Batch 8 (In Progress):** `ReAct (2210.03629)` (`fb01051`) and `DeepSeekMath (2402.03300)` (`722a87e`) done; `4–6` remaining recurring pillar papers (e.g., `SWE-bench`, `WebArena`, etc.) across mini-batches of 3 via `scripts.ingest_paper`.
- **Other Active Tracks:** `CMU 11-711` (`L03` onward, `2/27` complete).
- **Stage 2:** `playbooks/` synthesis + DuckDB FTS index.
