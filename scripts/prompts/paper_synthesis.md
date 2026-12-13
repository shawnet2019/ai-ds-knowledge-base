You are building a canonical, citation-backed paper reference note for a multi-course AI & Data Science Knowledge Base.

Using ONLY the attached `paper.pdf` and the metadata below, generate a clean Markdown document following this exact structure:

1. Start with YAML frontmatter:
~~~yaml
---
paper_id: "<arxiv_id from metadata>"
title: "<exact paper title>"
authors: ["<Author 1>", "<Author 2>", "..."]
year: <4-digit publication year>
url: "<arxiv abs url>"
recommended_by: [<list from metadata, e.g. "cmu-11768:L01", "cmu-11768:L02">]
tags: [<3-6 lowercase kebab-case topic tags>]
---
~~~
2. `# <title> (<year>)`
3. `## Executive Summary` — 3–4 crisp sentences: the core problem, the proposed method, and the main empirical result.
4. `## Core Method & Architecture` — Concrete mechanics, algorithms, training objectives, and key LaTeX equations. Cite exact sections, figures, or tables inline as `[Section 3.2]`, `[Figure 1]`, or `[Table 2]`.
5. `## Key Results, Ablations & Limitations` — Concrete benchmarks, what actually drove the gains in ablation studies, and where the method fails or breaks down.
6. `## Data Science & Engineering Takeaways` — Bullet points written for an autonomous Data Science / AI Engineering agent: *when to adopt this approach, when NOT to use it, implementation gotchas, and how it compares to modern alternatives*.

Rules:
- Do not invent numbers, baselines, or claims not present in `paper.pdf`.
- Prefer concrete equations, architectural details, and ablation insights over high-level fluff.
- Output raw Markdown ready to save directly as a `.md` file (starting directly with `---`).
