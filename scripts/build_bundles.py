from __future__ import annotations
from pathlib import Path
import re
import yaml

RAW = "https://raw.githubusercontent.com/shawnet2019/ai-ds-knowledge-base/main"
COURSES, PAPERS, PLAYBOOKS = Path("courses"), Path("papers"), Path("playbooks")


def parse_markdown(path: Path):
    text = path.read_text(encoding="utf-8")
    if text.startswith("---\n"):
        parts = text.split("---", 2)
        if len(parts) != 3:
            raise ValueError(f"Malformed frontmatter: {path}")
        raw = parts[1].strip()
        meta = yaml.safe_load(raw) or {}
        if not isinstance(meta, dict):
            raise ValueError(f"Frontmatter must be a mapping: {path}")
        return meta, raw, parts[2].strip()
    return {}, "", text.strip()


def normalize_latex(body: str) -> str:
    # Transform bundle text only; canonical Markdown is never rewritten.
    chunks = re.split(r"(```.*?```|`[^`\n]+`|\$\$.*?\$\$)", body, flags=re.DOTALL)
    for i in range(0, len(chunks), 2):
        chunks[i] = re.sub(
            r"(?<!\\)\\\[(.*?)(?<!\\)\\\]",
            lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n",
            chunks[i],
            flags=re.DOTALL,
        )
        chunks[i] = re.sub(
            r"(?<!\\)\\\((.*?)(?<!\\)\\\)",
            lambda m: "$" + m.group(1).strip() + "$",
            chunks[i],
            flags=re.DOTALL,
        )
    return re.sub(r"\n{3,}", "\n\n", "".join(chunks)).strip()


def collect(directory: Path):
    if not directory.exists():
        return []
    rows = []
    for p in sorted(directory.glob("*.md")):
        if p.name in {"README.md", "INDEX.md"}:
            continue
        meta, fm, body = parse_markdown(p)
        rows.append((p, meta, fm, normalize_latex(body)))
    return rows


def main():
    index = ["# AI & Data Science Knowledge Base", "", "> Multi-course, citation-backed technical notes, papers, and playbooks.", ""]
    full = ["# AI & Data Science Knowledge Base (Full Bundle)", ""]
    papers = collect(PAPERS)
    count = 0
    for course in sorted(p for p in COURSES.iterdir() if p.is_dir()):
        manifest = course / "course.yaml"
        if not manifest.exists():
            continue
        cm = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        cid = cm.get("course_id", course.name)
        lectures, assignments = collect(course / "lectures"), collect(course / "assignments")
        cpapers = []
        for row in papers:
            refs = row[1].get("recommended_by") or []
            if isinstance(refs, str):
                refs = [refs]
            hits = [r.split(":", 1)[1] if r.startswith(cid + ":") else "Course" for r in refs if isinstance(r, str) and (r == cid or r.startswith(cid + ":"))]
            if hits:
                cpapers.append((row, hits))
        lines = [
            f"# {cm.get('title', course.name)}",
            "",
            f"- **Institution:** {cm.get('institution', '')}",
            f"- **Term:** {cm.get('term', '')}",
            f"- **Instructors:** {', '.join(cm.get('instructors', []))}",
        ]
        if cm.get("teaching_assistants"):
            lines.append(f"- **Teaching assistants:** {', '.join(cm['teaching_assistants'])}")
        lines.append(f"- **Course URL:** {cm.get('url', '')}")
        if cm.get("code_url"):
            lines.append(f"- **Code repository:** {cm['code_url']}")
        if cm.get("playlist_url"):
            lines.append(f"- **Lecture playlist:** {cm['playlist_url']}")
        lines += ["", "## Lectures", "", "| ID | Title | Date | Tags |", "|---|---|---|---|"]
        for p, m, _, _ in lectures:
            lines.append(f"| {m.get('item_id', '-')} | [{m.get('title', p.stem)}](lectures/{p.name}) | {m.get('date', '-')} | {', '.join(m.get('tags', []))} |")
        lines += ["", "## Assignments", "", "| ID | Title | Tags |", "|---|---|---|"]
        for p, m, _, _ in assignments:
            lines.append(f"| {m.get('item_id', '-')} | [{m.get('title', p.stem)}](assignments/{p.name}) | {', '.join(m.get('tags', []))} |")
        lines += ["", "## Recommended Papers", "", "| Paper | Year | Referenced In | Tags |", "|---|---|---|---|"]
        for (p, m, _, _), refs in cpapers:
            lines.append(f"| [{m.get('title', p.stem)}](../../papers/{p.name}) | {m.get('year', '-')} | {', '.join(refs)} | {', '.join(m.get('tags', []))} |")
        (course / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        items = lectures + assignments
        if items:
            index += [f"## {cm.get('title', course.name)} ({cid})", ""]
            for p, m, fm, body in items:
                rel = p.as_posix()
                index.append(f"- [{m.get('item_id', '')}: {m.get('title', p.stem)}]({RAW}/{rel}) — tags: {', '.join(m.get('tags', []))}")
                full += ["---", "", f"<!-- source: {rel} -->", "", (f"---\n{fm}\n---\n\n" if fm else "") + body, ""]
                count += 1
            index.append("")
    if papers:
        index += ["## Recommended Papers", ""]
        for p, m, fm, body in papers:
            rel = p.as_posix()
            refs = m.get("recommended_by") or []
            if isinstance(refs, str):
                refs = [refs]
            tags = ", ".join(m.get("tags", []))
            tag_suffix = f" | tags: {tags}" if tags else ""
            index.append(f"- [{m.get('title', p.stem)} ({m.get('year', '')})]({RAW}/{rel}) — recommended by: {', '.join(refs)}{tag_suffix}")
            full += ["---", "", f"<!-- source: {rel} -->", "", (f"---\n{fm}\n---\n\n" if fm else "") + body, ""]
            count += 1
        index.append("")
    playbooks = collect(PLAYBOOKS)
    if playbooks:
        index += ["## Playbooks", ""]
        for p, m, fm, body in playbooks:
            rel = p.as_posix()
            index.append(f"- [{m.get('title', p.stem)}]({RAW}/{rel})")
            full += ["---", "", f"<!-- source: {rel} -->", "", (f"---\n{fm}\n---\n\n" if fm else "") + body, ""]
            count += 1
    Path("llms.txt").write_text("\n".join(index).rstrip() + "\n", encoding="utf-8")
    Path("llms-full.txt").write_text("\n".join(full).rstrip() + "\n", encoding="utf-8")
    print(f"Built {count} documents. Canonical Markdown sources were not modified.")


if __name__ == "__main__":
    main()
