# Canonical Metadata Schema

Published Markdown documents use YAML frontmatter as their machine-readable contract.

## Required Fields by Document Type

All published documents require `title` and a non-empty list of string `tags`.

- **Lectures (`courses/<course_id>/lectures/*.md`)**: `title`, `tags`, `course_id`, `item_id`, and at least one of `slides_url`, `video_url`, or `source_urls`.
- **Assignments (`courses/<course_id>/assignments/*.md`)**: `title`, `tags`, `course_id`, `item_id`.
- **Papers (`papers/*.md`)**: `title`, `tags`, `paper_id`, `authors`, `year`, `url`.
- **Playbooks (`playbooks/*.md`)**: `title`, `tags`.

Common recommended fields: `schema_version`, `document_id`, `document_type`, `topics`, `concepts`, and `status`. Use stable IDs such as `cmu-11768:L01`.

```yaml
schema_version: 1
document_id: cmu-11768:L01
document_type: lecture
course_id: cmu-11768
item_id: L01
title: "Course Overview: What Is an Agent?"
date: "2026-08-25"
slides_url: "https://www.cmu-agents.com/slides/lecture-01-agents.pdf"
video_url: "https://www.youtube.com/watch?v=UwfjzyLnvMg"
tags: [ai-agents, tool-use]
topics: [agent-architecture]
concepts: [agent-loop, tool-calling]
status: reviewed
```

## Source Fields

Use `slides_url` (never `slide_url`) for actual lecture slides, `transcript_url` and `video_url` for lecture media, `primary_paper_url` for a companion paper or technical report, `reference_urls` for supporting references, and `source_urls` for the complete source set. Do not overload `slides_url` with a paper or technical report. Omit unavailable fields; never guess.

Link transcript-derived claims to timestamps and slide-derived claims to slide numbers. Distinguish lecture statements, paper results, and author synthesis. Verify equations against primary materials before marking a note reviewed.
