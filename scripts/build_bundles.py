from __future__ import annotations

from pathlib import Path
import yaml

REPO_RAW_BASE = "https://raw.githubusercontent.com/shawnet2019/ai-ds-knowledge-base/main"
COURSES_DIR = Path("courses")
PLAYBOOKS_DIR = Path("playbooks")


def parse_frontmatter(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            return meta, parts[2].strip()
    return {}, text


def collect_markdown(directory: Path) -> list[tuple[Path, dict, str]]:
    if not directory.exists():
        return []
    return [(p, *parse_frontmatter(p)) for p in sorted(directory.glob("*.md"))]


def build_course_index(course_dir: Path, course_meta: dict, lectures: list, assignments: list) -> None:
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

    (course_dir / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    llms_index = [
        "# AI & Data Science Knowledge Base",
        "",
        "> Multi-course, citation-backed technical notes and living Data Science playbooks.",
        "",
    ]
    full_chunks = ["# AI & Data Science Knowledge Base (Full Bundle)\n"]
    total_docs = 0

    for course_dir in sorted(p for p in COURSES_DIR.iterdir() if p.is_dir()):
        course_yaml = course_dir / "course.yaml"
        if not course_yaml.exists():
            continue
        course_meta = yaml.safe_load(course_yaml.read_text(encoding="utf-8")) or {}
        lectures = collect_markdown(course_dir / "lectures")
        assignments = collect_markdown(course_dir / "assignments")

        build_course_index(course_dir, course_meta, lectures, assignments)

        llms_index.extend([f"## {course_meta.get('title', course_dir.name)} (`{course_dir.name}`)", ""])
        for path, meta, body in lectures + assignments:
            rel = path.as_posix()
            tags = ", ".join(meta.get("tags", []))
            llms_index.append(
                f"- [{meta.get('item_id', '')}: {meta.get('title', path.stem)}]({REPO_RAW_BASE}/{rel}) — tags: {tags}"
            )
            full_chunks.append(f"\n---\n\n<!-- source: {rel} -->\n\n{body}\n")
            total_docs += 1
        llms_index.append("")

    playbooks = collect_markdown(PLAYBOOKS_DIR)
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
    print(f"Built bundles from {total_docs} document(s): INDEX.md, llms.txt, llms-full.txt")


if __name__ == "__main__":
    main()
