# AI & Data Science Knowledge Base

A structured, citation-backed knowledge base synthesized from public AI, ML, and Data Science university courses.

## Structure
- `adapters/` — Per-course ingestion plugins outputting a unified schema.
- `scripts/` — Pipeline scripts for ingestion, Gemini Notebook synthesis prep, and bundle generation.
- `courses/` — Canonical, timestamp-cited Markdown notes per course.
- `playbooks/` — Living Data Science decision guides synthesized across courses.

## Courses

- [CMU 11-768: AI Agents](courses/cmu-11768/)
- [CMU 11-711: Advanced Natural Language Processing](courses/cmu-11711/)

## Course ingestion

Course adapters create a local manifest under the ignored `raw/` directory. For example:

```bash
uv run python -m adapters.cmu_11711
uv run python -m scripts.ingest --course cmu-11711
```

Raw slides and source pages remain local. Curated, source-grounded notes are published under the corresponding course directory after review.
