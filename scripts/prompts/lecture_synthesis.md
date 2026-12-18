You are building a canonical, citation-backed technical reference note for a multi-course AI & Data Science Knowledge Base.

Using ONLY the attached `slides.pdf`, `transcript.md` (or linked YouTube video), and the metadata below, generate a clean Markdown document following this exact structure:

1. Start with YAML frontmatter:
~~~yaml
---
course_id: "<from metadata>"
item_id: "<from metadata>"
title: "<exact lecture title>"
date: "<from metadata>"
video_url: "<from metadata or null>"
slides_url: "<from metadata or null>"
tags: [<3-6 lowercase kebab-case topic tags>]
---
~~~
2. `# <item_id>: <title>`
3. `## Executive Summary` — 3–4 crisp sentences explaining what problem this lecture solves and why it matters for building AI/ML systems.
4. `## Core Concepts, Diagrams & Architecture` — Structured subsections covering definitions, mechanisms, visual diagrams from the slides, trade-offs, and LaTeX formulas. Cite video timestamps inline as `[MM:SS](https://youtu.be/<video_id>?t=<seconds>)` for every major claim or design trade-off (use exact timestamps from the transcript). Cite `[Slide N]` when referencing a figure, table, or equation from `slides.pdf` (or when no video is available).
5. `## Data Science & Engineering Takeaways` — Bullet points written for an autonomous Data Science / AI Engineering agent: *when to use this technique, when NOT to use it, failure modes, and evaluation criteria*.
6. `## Key Readings & References` — Clean Markdown list of the reference links from metadata with a 1-line note on what each contributes (if mentioned in the lecture).

Rules:
- Do not invent facts, benchmarks, or timestamps not present in the attached sources.
- Prefer concrete mechanics, equations, and system trade-offs over high-level fluff.
- Use GitHub-compatible LaTeX math delimiters (`$...$` for inline math and `$$...$$` for display math) rather than `\(...\)` or `\[...\]`.
- Do not overload `slides_url` with a paper or technical report; use `primary_paper_url` or `reference_urls` instead (see `docs/METADATA_SCHEMA.md`).
- Output raw Markdown inside a single code block so it can be copied and saved directly as a `.md` file (strip the outer fence when saving).
