from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)^---(?:\r?\n|\Z)", re.DOTALL | re.MULTILINE)


def _has_value(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, list):
        return len(value) > 0 and all(_has_value(item) for item in value)
    return True


def _detect_document_type(path: Path, root: Path | None, meta: dict) -> str | None:
    if root is not None:
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            parts = path.parts
        if parts and parts[0] == "courses":
            if "lectures" in parts[1:-1]:
                return "lecture"
            if "assignments" in parts[1:-1]:
                return "assignment"
            return "course"
        if parts and parts[0] == "papers":
            return "paper"
        if parts and parts[0] == "playbooks":
            return "playbook"
    else:
        parent_parts = path.parts[:-1]
        if "courses" in parent_parts:
            idx = len(parent_parts) - 1 - parent_parts[::-1].index("courses")
            sub = parent_parts[idx + 1 :]
            if "lectures" in sub:
                return "lecture"
            if "assignments" in sub:
                return "assignment"
            return "course"
        if "papers" in parent_parts:
            return "paper"
        if "playbooks" in parent_parts:
            return "playbook"

    doc_type = meta.get("document_type")
    if isinstance(doc_type, str) and doc_type in {"lecture", "assignment", "paper", "playbook"}:
        return doc_type
    return None


def validate(path: Path, root: Path | None = None) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if not (text.startswith("---\n") or text.startswith("---\r\n")):
        return [f"{path}: missing YAML frontmatter"]
    match = FRONTMATTER_RE.match(text)
    if match is None:
        return [f"{path}: malformed YAML frontmatter"]
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        return [f"{path}: invalid YAML: {exc}"]
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        return [f"{path}: frontmatter must be a mapping"]

    doc_type = _detect_document_type(path, root, meta)
    required = ["title"]
    if doc_type in {"lecture", "assignment", "course"}:
        required.extend(["course_id", "item_id"])
    elif doc_type == "paper":
        required.extend(["paper_id", "authors", "year", "url"])

    errors = [f"{path}: missing required field {key}" for key in required if not _has_value(meta.get(key))]

    if "tags" not in meta or meta["tags"] is None:
        errors.append(f"{path}: missing required field tags")
    else:
        tags = meta["tags"]
        if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
            errors.append(f"{path}: tags must be a non-empty list of strings")

    if doc_type == "lecture":
        if not any(_has_value(meta.get(key)) for key in ("slides_url", "video_url", "source_urls")):
            errors.append(f"{path}: lecture must include at least one of slides_url, video_url, or source_urls")

    if "slide_url" in meta:
        errors.append(f"{path}: deprecated field slide_url (use slides_url)")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate canonical knowledge-base Markdown.")
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    files = [
        p
        for folder in ("courses", "papers", "playbooks")
        if (root / folder).exists()
        for p in sorted((root / folder).rglob("*.md"))
        if p.name not in {"INDEX.md", "README.md"}
    ]
    errors = [error for path in files for error in validate(path, root)]
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Validated {len(files)} canonical Markdown documents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
