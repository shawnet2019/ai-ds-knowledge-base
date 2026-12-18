# AI & Data Science Knowledge Base — Operations Runbook

## 1. System Overview

This repository separates **local raw collection** (WSL2, gitignored) from **published, citation-backed knowledge** (GitHub):

1. **Course Adapter (`adapters/<course>.py`)**: Scrapes a course site into `raw/<course>/manifest.json`.
2. **Course Collector (`scripts/ingest.py`)**: Downloads `slides.pdf`, timestamped YouTube `transcript.md`, and GitHub assignment docs into `raw/<course>/`.
3. **Paper Collector (`scripts/ingest_paper.py`)**: Downloads ArXiv metadata + `paper.pdf` into `raw/papers/` and builds a tailored synthesis prompt.
4. **Prompt Prep (`scripts/prep_synthesis.py`)**: Generates `gemini_prompt.md` per lecture/assignment and tracks `[TODO]` vs `[DONE]`.
5. **LLM Synthesis (NotebookLM Scratchpad)**: Upload only the current item's raw files, paste `gemini_prompt.md`, save the Markdown output, and delete the sources from the scratchpad when done.
6. **Publisher (`scripts/build_bundles.py`) & Validator (`scripts/validate_notes.py`)**: Reads canonical Markdown read-only (never rewrites source notes), normalizes `\(...\)` / `\[...\]` math in generated bundles, preserves YAML frontmatter in `llms-full.txt`, and compiles `courses/`, `papers/`, and `playbooks/` into per-course `INDEX.md`, `llms.txt`, and `llms-full.txt`.

---

## 2. Check Progress Anytime

List all remaining `[TODO]` items, attachment requirements, and target save paths:

```bash
uv run python -m scripts.prep_synthesis --course cmu-11768
```

---

## 3. Lecture & Assignment Loop (NotebookLM Scratchpad)

Replace `<slug>` with the folder name shown by `prep_synthesis.py` (for assignments, replace `lectures/` with `assignments/`).

### Step A — Copy Prompt & Open Raw Folder (WSL2 -> Windows)
```bash
clip.exe < raw/cmu-11768/lectures/<slug>/gemini_prompt.md
explorer.exe "$(wslpath -w raw/cmu-11768/lectures/<slug>)"
```

### Step B — Synthesize in NotebookLM
1. Open `cmu-11-768notebook` and confirm **Sources** is empty (delete any previous item's files first).
2. Upload the required files for this item:
   - **`L02`–`L14`:** `slides.pdf` + `transcript.md` (`2 sources`)
   - **`L15`:** `slides.pdf` + YouTube URL (`[https://www.youtube.com/watch?v=87DyyMV0kCY](https://www.youtube.com/watch?v=87DyyMV0kCY)`) (`2 sources`)
   - **`L16`–`L21`:** `slides.pdf` only (`1 source`)
   - **`A1`–`A3`:** `README.md` + `ASSIGNMENT.md` (`2 sources`)
3. Switch to **Chat**, press **`Ctrl + V`** to paste `gemini_prompt.md`, and run it.
4. Copy the generated Markdown and save it in VS Code:
   ```bash
   code courses/cmu-11768/lectures/<slug>.md
   ```
5. Delete the uploaded files from NotebookLM **Sources** so the scratchpad is clean for the next item.

---

## 4. Recommended Papers Loop (Top-Level `papers/`)

Only promote foundational papers that recur across lectures or directly inform engineering/modeling decisions.

### Step A — Download Paper & Generate Prompt
```bash
uv run python -m scripts.ingest_paper https://arxiv.org/abs/<arxiv_id> \
  --recommended-by cmu-11768:L02 cmu-11768:L05
```
*(If a future course also recommends an existing paper, append `"new-course:L03"` to `recommended_by:` in its `papers/*.md` frontmatter—no re-synthesis needed.)*

### Step B — Synthesize & Save
1. Run the `clip.exe` and `explorer.exe` commands printed by `ingest_paper.py`.
2. In your empty NotebookLM scratchpad, upload `paper.pdf` (`1 source`), paste the prompt in **Chat**, and run it.
3. Save the output to the `papers/<arxiv_id>_<slug>.md` path printed by the script.
4. Delete `paper.pdf` from NotebookLM **Sources**.

---

## 5. Validate, Rebuild Bundles & Push to GitHub

Run after each daily batch (2–3 items). `build_bundles.py` is **non-destructive** (canonical Markdown files in `courses/`, `papers/`, and `playbooks/` are never rewritten), so save notes cleanly without outer ```` ```markdown ```` fences and using GitHub-compatible `$...$` / `$$...$$` math.

```bash
uv run python -m scripts.validate_notes
uv run python -m scripts.build_bundles
uv run python -m unittest discover -s tests -v
git add courses/ papers/ playbooks/ llms.txt llms-full.txt
git commit -m "Add CMU 11-768 <ITEM_IDS> notes and refresh bundles"
git push
```

---

## 6. CMU 11-768 Completion Schedule (Dec 13 – Dec 24, 2026)

| Day | Date | Target Items | Notes |
|---|---|---|---|
| **Day 1** | Sun, Dec 13 | `L02`, `L03` + 1 pillar paper | Standard (`slides.pdf` + `transcript.md`) |
| **Day 2** | Mon, Dec 14 | `L04`, `L05` + `A1` | Assignments use `README.md` + `ASSIGNMENT.md` |
| **Day 3** | Tue, Dec 15 | `L06`, `L07` + 1–2 pillar papers | Standard lectures + key readings |
| **Day 4** | Wed, Dec 16 | `L08`, `L09` + 1 pillar paper | Standard lectures |
| **Day 5** | Thu, Dec 17 | `L10`, `L11` + `A2` | Standard lectures + Assignment 2 |
| **Day 6** | Fri, Dec 18 | `L12`, `L13` + 1–2 pillar papers | Standard lectures + key readings |
| **Day 7** | Sat, Dec 19 | **Buffer & Quality Audit** | Catch up; spot-check GitHub math & `INDEX.md` |
| **Day 8** | Sun, Dec 20 | `L14`, `L15` + 1 pillar paper | `L15` uses `slides.pdf` + YouTube URL |
| **Day 9** | Mon, Dec 21 | `L16`, `L17`, `L18` | Slides-only lectures |
| **Day 10** | Tue, Dec 22 | `L19`, `L20`, `L21` + `A3` | Final slides-only lectures + Assignment 3 |
| **Day 11** | Wed, Dec 23 | Remaining 2–3 pillar papers | Cross-check `recommended_by` tags & rebuild |
| **Day 12** | Thu, Dec 24 | **Stage 2 Kickoff** | First `playbooks/` guide & DuckDB FTS index |

---

## 7. Refreshing Later Lectures (`L16`–`L21`) When Videos Are Posted

Already-downloaded PDFs and transcripts are cached and skipped automatically:

```bash
uv run python -m adapters.cmu_11768
uv run python -m scripts.ingest --course cmu-11768
uv run python -m scripts.prep_synthesis --course cmu-11768
```