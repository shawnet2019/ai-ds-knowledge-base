# Knowledge Base Quality and Retrieval Roadmap

## Completed quality & audit items
- Bundle generation reads canonical Markdown without rewriting source files.
- YAML frontmatter is retained in `llms-full.txt`, and bundles/indexes are regenerated with the updated pipeline.
- Course indexes are generated from canonical lecture, assignment, and recommended-paper metadata.
- Metadata and source URL conventions are documented (`docs/METADATA_SCHEMA.md`).
- First-pass frontmatter validator, unit tests, and GitHub Actions CI are enabled.
- Fixed `adapters/cmu_11768.py` so external paper/report PDFs and secondary YouTube references no longer overwrite `slide_url` or recording `video_url` (fixing L03, L08, L09, L11, L13, L14, and L16).
- Audited `L11` equations against the primary lecture transcript: clarified undiscounted ($\gamma = 1$) vs. general discounted TD error and GAE formulas, and distinguished $\mathcal{O}(T)$ variance growth from $\mathcal{O}(\sqrt{T})$ standard-deviation growth for summed IID log importance weights.
- Audited `L03`, `L08`, `L09`, `L11`, and `L13` metadata and citations so companion technical reports/papers are stored under `primary_paper_url` / `reference_urls` rather than overloaded into `slide_url` / `[Slide N]`.
- Hardened `normalize_latex()` in `scripts/build_bundles.py` to leave existing `$$...$$` display math blocks (such as `\\[6pt]` line breaks) untouched.

## Remaining manual audit
- Enrich published `L15–L21` notes with `video_url` and timestamped spoken insights from the newly cached `transcript.md` files (official YouTube recordings wired via `FALLBACK_VIDEO_URLS` in `adapters/cmu_11768.py`).
- Optionally cross-check `L03`, `L08`, `L09`, `L11`, and `L13` against their refreshed local `cmu-agents.com/slides/*.pdf` decks if any slide-only figures were omitted when those notes were originally synthesized from transcripts + companion papers.

## Next engineering increments
1. Add URL reachability checks with retries, caching, and offline mode.
2. Validate course manifests and document-type-specific schemas.
3. Add deterministic bundle build check to CI.
4. Add SQLite FTS5 or DuckDB full-text retrieval, then embeddings and hybrid search.
5. Create a golden retrieval set with expected source documents and citation requirements.
6. Add cross-course concept pages only when supported by multiple canonical sources.
