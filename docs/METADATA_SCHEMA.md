# Canonical Metadata Schema

Published Markdown documents use YAML frontmatter as their machine-readable contract.

Common recommended fields: `schema_version`, `document_id`, `document_type`, `title`, `tags`, `topics`, `concepts`, and `status`. Course notes also require `course_id` and `item_id`. Use stable IDs such as `cmu-11768:L01`.

```yaml
schema_version: 1
document_id: cmu-11768:L01
document_type: lecture
course_id: cmu-11768
item_id: L01
title: "Course Overview: What Is an Agent?"
date: "2026-08-25"
tags: [ai-agents, tool-use]
topics: [agent-architecture]
concepts: [agent-loop, tool-calling]
status: reviewed
```

## Source fields

Do not overload a generic `slide_url` with a paper or technical report. Use `slides_url` for actual lecture slides, `transcript_url` and `video_url` for lecture media, `primary_paper_url` for the main paper/report, `reference_urls` for supporting references, and `source_urls` for the complete source set. Omit unavailable fields; never guess.

Link transcript-derived claims to timestamps and slide-derived claims to slide numbers. Distinguish lecture statements, paper results, and author synthesis. Verify equations against primary materials before marking a note reviewed.
