# 11-711: Advanced Natural Language Processing

This course is a citation-backed knowledge-base collection for Carnegie Mellon University LTI 11-711, Advanced Natural Language Processing, Spring 2026.

The official course page provides lecture slides, main and additional readings, per-lecture code walkthroughs, and assignment pages. The course also has a public lecture-video playlist with timestamped YouTube transcripts. Raw downloaded materials are kept locally under `raw/cmu-11711/` and are intentionally excluded from Git. Curated lecture and assignment notes will be added under `lectures/` and `assignments/` after source-grounded synthesis.

Primary sources:

- Course page: https://cmu-l3.github.io/anlp-spring2026/
- Code repository: https://github.com/cmu-l3/anlp-spring2026-code
- Lecture videos: https://www.youtube.com/playlist?list=PLqC25OT8ZpD15emhQhNjRLym77-sp2kAx

## Extraction workflow

The knowledge-extraction workflow uses the official video transcripts as the primary text source. Slides are downloaded for visual and equation reference, but no local `pdftotext` conversion is required. The ingestion command caches timestamped transcripts as ignored raw files:

```bash
uv run python -m adapters.cmu_11711
uv run python -m scripts.ingest --course cmu-11711
```

The final Markdown notes should synthesize the transcript, slides, official code, and assigned readings. Full transcripts and downloaded slides remain local; the repository publishes concise, cited learning notes and links to the official sources.
