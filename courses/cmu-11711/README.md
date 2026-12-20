# CMU 11-711: Advanced Natural Language Processing

Course materials and canonical, citation-backed study notes for Carnegie Mellon University's Spring 2026 Advanced Natural Language Processing course.

## Course information

- **Instructor:** Sean Welleck
- **Teaching assistants:** Dareen Alharthi, Daniel Chechelnitsky, Weihua Du, Ibrahim Aldarmaki, Andy Liu, Zhen Wu, Arnav Yayavaram, Siddharth Yayavaram
- **Official course site:** https://cmu-l3.github.io/anlp-spring2026/
- **Course code:** https://github.com/cmu-l3/anlp-spring2026-code
- **Lecture playlist:** https://www.youtube.com/playlist?list=PLqC25OT8ZpD15emhQhNjRLym77-sp2kAx

## Repository organization

- `INDEX.md` — curated lecture, assignment, and paper catalogue.
- `lectures/` — reviewed lecture notes, with source citations and engineering takeaways.
- `assignments/` — assignment notes and implementation references as they are curated.
- `raw/cmu-11711/` — generated local manifest and downloaded source materials; intentionally not committed.

## Refresh course materials

From the repository root:

```bash
uv run python -m adapters.cmu_11711
uv run python -m scripts.ingest --course cmu-11711
```

To ingest selected items after refreshing the manifest:

```bash
uv run python -m scripts.ingest --course cmu-11711 --items L01 A1
```

The adapter reads the official schedule, extracts lecture slides, code links, readings, and assignment pages, and associates lecture recordings using the course's explicit video mapping. The ingestion pipeline downloads slides and transcripts and caches additional resources under each item's `resources/` directory.

## Note status and quality

A manifest entry means that a source item was discovered; it does not mean that a canonical note exists. Notes are added to `INDEX.md` only after synthesis and review. Each lecture note should preserve traceability to the official slides, lecture recording, and relevant code or papers, and distinguish course claims from engineering interpretation.

## Cross-course connections

11-711 provides the NLP and language-model foundations that connect naturally to [CMU 11-768: AI Agents](../cmu-11768/). Shared themes include language-model training, inference, retrieval, tool use, reinforcement learning, evaluation, and efficient deployment.
