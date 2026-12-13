from __future__ import annotations

import re
from pathlib import Path
import yaml

REPO_RAW_BASE = (
    "https://"
    "raw.githubusercontent.com/shawnet2019/ai-ds-knowledge-base/main"
)
COURSES_DIR = Path("courses")
PAPERS_DIR = Path("papers")
PLAYBOOKS_DIR = Path("playbooks")


def normalize_latex(body: str) -> str:
    parts = re.split(r"(```.*?```|`[^`\n]+`)", body, flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        chunk = parts[i]
        chunk = re.sub(
            r"\\\\?\[(.*?)\\\\?\]",
            lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n",
            chunk,
            flags=re.DOTALL,
        )
        chunk = re.sub(
            r"\\\\?\((.*?)\\\\?\)",
            lambda m: f"${m.group(1).strip()}$",
            chunk,
            flags=re.DOTALL,
        )
        parts[i] = chunk
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def clean_markdown_file(path: Path) -> bool:
    original = path.read_text(encoding="utf-8")
    lines = original.strip().splitlines()

    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    text = "\n".join(lines).strip()

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            fm = parts[1].strip()
            body = normalize_latex(parts[2].strip())
            cleaned = f"---\n{fm}\n---\n\n{body}\n"
        else:
            cleaned = normalize_latex(text) + "\n"
    else:
        cleaned = normalize_latex(text) + "\n"

    if cleaned != original:
        path.write_text(cleaned, encoding="utf-8")
        return True
    return False


def parse_frontmatter(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            return meta, parts[2].strip()
    return {}, text


def collect_markdown(directory: Path, cleaned_files: list[Path]) -> list[tuple[Path, dict, str]]:
    if not directory.exists():
        return []
    entries = []
    for p in sorted(directory.glob("*.md")):
        if clean_markdown_file(p):
            cleaned_files.append(p)
        entries.append((p, *parse_frontmatter(p)))
    return entries


def filter_course_papers(course_id: str, papers: list[tuple[Path, dict, str]]) -> list[tuple[Path, dict, list[str]]]:
    matched = []
    for path, meta, _ in papers:
        recs = meta.get("recommended_by") or []
        course_refs = []
        for r in recs:
            if r == course_id:
                course_refs.append("Course")
            elif isinstance(r, str) and r.startswith(f"{course_id}:"):
                course_refs.append(r.split(":", 1)[1])
        if course_refs:
            matched.append((path, meta, course_refs))
    return matched


def build_course_index(
    course_dir: Path,
    course_meta: dict,
    lectures: list,
    assignments: list,
    course_papers: list,
) -> None:
    lines = [
        f"# {course_meta.get('title', course_dir.name)}",
        "",
        f"- **Institution:** {course_meta.get('institution', '')}",
        f"- **Term:** {course_meta.get('term', '')}",
        f"- **Course URL:** {course_meta.get('url', '')}",
        "",
        "## Lectures",
        "",
        "| ID | Title | Date | Tags |",
        "|---|---|---|---|",
    ]
    for path, meta, _ in lectures:
        tags = ", ".join(meta.get("tags", []))
        lines.append(
            f"| {meta.get('item_id', '-')} | [{meta.get('title', path.stem)}](lectures/{path.name}) | {meta.get('date', '-')} | {tags} |"
        )

    lines.extend(["", "## Assignments", "", "| ID | Title | Tags |", "|---|---|---|"])
    for path, meta, _ in assignments:
        tags = ", ".join(meta.get("tags", []))
        lines.append(
            f"| {meta.get('item_id', '-')} | [{meta.get('title', path.stem)}](assignments/{path.name}) | {tags} |"
        )

    lines.extend(["", "## Recommended Papers", "", "| Paper | Year | Referenced In | Tags |", "|---|---|---|---|"])
    for path, meta, refs in course_papers:
        tags = ", ".join(meta.get("tags", []))
        lines.append(
            f"| [{meta.get('title', path.stem)}](../../papers/{path.name}) | {meta.get('year', '-')} | {', '.join(refs)} | {tags} |"
        )

    (course_dir / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    llms_index = [
        "# AI & Data Science Knowledge Base",
        "",
        "> Multi-course, citation-backed technical notes, foundational papers, and living Data Science playbooks.",
        "",
    ]
    full_chunks = ["# AI & Data Science Knowledge Base (Full Bundle)\n"]
    total_docs = 0
    cleaned_files: list[Path] = []

    papers = collect_markdown(PAPERS_DIR, cleaned_files)

    for course_dir in sorted(p for p in COURSES_DIR.iterdir() if p.is_dir()):
        course_yaml = course_dir / "course.yaml"
        if not course_yaml.exists():
            continue
        course_meta = yaml.safe_load(course_yaml.read_text(encoding="utf-8")) or {}
        course_id = course_meta.get("course_id", course_dir.name)
        lectures = collect_markdown(course_dir / "lectures", cleaned_files)
        assignments = collect_markdown(course_dir / "assignments", cleaned_files)
        course_papers = filter_course_papers(course_id, papers)

        build_course_index(course_dir, course_meta, lectures, assignments, course_papers)

        llms_index.extend([f"## {course_meta.get('title', course_dir.name)} (`{course_id}`)", ""])
        for path, meta, body in lectures + assignments:
            rel = path.as_posix()
            tags = ", ".join(meta.get("tags", []))
            llms_index.append(
                f"- [{meta.get('item_id', '')}: {meta.get('title', path.stem)}]({REPO_RAW_BASE}/{rel}) — tags: {tags}"
            )
            full_chunks.append(f"\n---\n\n<!-- source: {rel} -->\n\n{body}\n")
            total_docs += 1
        llms_index.append("")

    if papers:
        llms_index.extend(["## Recommended Papers", ""])
        for path, meta, body in papers:
            rel = path.as_posix()
            recs = ", ".join(meta.get("recommended_by", []))
            tags = ", ".join(meta.get("tags", []))
            llms_index.append(
                f"- [{meta.get('title', path.stem)} ({meta.get('year', '')})]({REPO_RAW_BASE}/{rel}) — recommended by: {recs} | tags: {tags}"
            )
            full_chunks.append(f"\n---\n\n<!-- source: {rel} -->\n\n{body}\n")
            total_docs += 1
        llms_index.append("")

    playbooks = collect_markdown(PLAYBOOKS_DIR, cleaned_files)
    if playbooks:
        llms_index.extend(["## Living Data Science Playbooks", ""])
        for path, meta, body in playbooks:
            rel = path.as_posix()
            llms_index.append(f"- [{meta.get('title', path.stem)}]({REPO_RAW_BASE}/{rel})")
            full_chunks.append(f"\n---\n\n<!-- source: {rel} -->\n\n{body}\n")
            total_docs += 1
        llms_index.append("")

    Path("llms.txt").write_text("\n".join(llms_index).strip() + "\n", encoding="utf-8")
    Path("llms-full.txt").write_text("\n".join(full_chunks).strip() + "\n", encoding="utf-8")
    if cleaned_files:
        print(f"Auto-cleaned {len(cleaned_files)} file(s): {', '.join(p.name for p in cleaned_files)}")
    print(f"Built bundles from {total_docs} document(s): INDEX.md, llms.txt, llms-full.txt")


if __name__ == "__main__":
    main()