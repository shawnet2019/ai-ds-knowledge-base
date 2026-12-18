# Knowledge Base Quality and Retrieval Roadmap

## Implemented in this branch
- Bundle generation reads canonical Markdown without rewriting source files.
- YAML frontmatter is retained in the full bundle.
- Course indexes are generated from canonical lecture and assignment metadata.
- Metadata and source URL conventions are documented.
- A first-pass frontmatter validator and unit tests are included.

## Required manual source audit
- Verify every equation in L11 against the original slides/transcript.
- Confirm whether its TD-error definition assumes gamma = 1; otherwise include the discount factor.
- Verify the GAE expression includes conventional (gamma × lambda)^l weighting.
- Distinguish variance (typically linear in sequence length under independent increments) from standard deviation (typically square-root growth).
- Confirm L11 and L13 source URLs identify the correct source type; a technical report must not be labelled as lecture slides.

## Next engineering increments
1. Add URL reachability checks with retries, caching, and offline mode.
2. Validate course manifests and document-type-specific schemas.
3. Add CI for tests, note validation, and deterministic bundle builds.
4. Add SQLite FTS5 or DuckDB full-text retrieval, then embeddings and hybrid search.
5. Create a golden retrieval set with expected source documents and citation requirements.
6. Add cross-course concept pages only when supported by multiple canonical sources.
