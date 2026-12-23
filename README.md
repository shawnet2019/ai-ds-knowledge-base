# AI & Data Science Knowledge Base

A structured, citation-backed knowledge base synthesized from public AI, ML, and Data Science university courses.

## Structure
- `adapters/` — Per-course ingestion plugins outputting a unified schema.
- `scripts/` — Pipeline scripts for ingestion, synthesis prep, note validation, and bundle generation.
- `courses/` — Canonical, citation-backed Markdown notes per course.
- `papers/` — Canonical notes for recurring foundational/pillar papers cross-linked by course lectures.
- `playbooks/` — Living Data Science decision guides synthesized across courses.
- `docs/` — Schema and metadata documentation (`docs/METADATA_SCHEMA.md`).
- `llms.txt` / `llms-full.txt` — Generated index and full-text LLM retrieval bundles.

## Courses & Papers

- [CMU 11-768: AI Agents](courses/cmu-11768/) (`21/21` lectures, `3/3` assignments)
- [CMU 11-711: Advanced Natural Language Processing](courses/cmu-11711/) (`2/27` items)
- [Pillar Papers](papers/) (`9` papers: Toolformer, ReAct, DeepSeekMath, SWE-bench, WebArena, VisualWebArena, Tree Search for LM Agents, MACU, RAO)

## Course ingestion

Course adapters create a local manifest under the ignored `raw/` directory. For example:

```bash
uv run python -m adapters.cmu_11711
uv run python -m scripts.ingest --course cmu-11711
```

Raw slides and source pages remain local. Curated, source-grounded notes are published under the corresponding course directory after review.
