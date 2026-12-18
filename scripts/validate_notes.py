from pathlib import Path
import argparse
import yaml

ROOT = Path(__file__).resolve().parents[1]


def validate(path: Path, root: Path | None = None):
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return [f"{path}: missing YAML frontmatter"]
    parts = text.split("---", 2)
    if len(parts) != 3:
        return [f"{path}: malformed YAML frontmatter"]
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as exc:
        return [f"{path}: invalid YAML: {exc}"]
    if not isinstance(meta, dict):
        return [f"{path}: frontmatter must be a mapping"]
    required = ["title", "tags"]
    if root is not None:
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = path
        if relative.parts and relative.parts[0] == "courses":
            required.extend(["course_id", "item_id"])
    errors = [f"{path}: missing required field {key}" for key in required if meta.get(key) in (None, "", [])]
    if "tags" in meta and not isinstance(meta["tags"], list):
        errors.append(f"{path}: tags must be a YAML list")
    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate canonical knowledge-base Markdown.")
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    files = [p for folder in ("courses", "papers", "playbooks") if (root / folder).exists() for p in (root / folder).rglob("*.md") if p.name not in {"INDEX.md", "README.md"}]
    errors = [error for path in files for error in validate(path, root)]
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Validated {len(files)} canonical Markdown documents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
