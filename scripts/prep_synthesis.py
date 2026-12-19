from __future__ import annotations

import argparse
from pathlib import Path

from adapters.base import CourseItem, CourseManifest

PROMPTS_DIR = Path("scripts/prompts")


def build_item_prompt(manifest: CourseManifest, item: CourseItem, item_dir: Path) -> Path:
    template_name = "lecture_synthesis.md" if item.kind == "lecture" else "assignment_synthesis.md"
    template = (PROMPTS_DIR / template_name).read_text(encoding="utf-8").strip()

    meta_lines = [
        "\n---\n",
        "## Item Metadata",
        f"- **course_id:** {manifest.course.course_id}",
        f"- **course_title:** {manifest.course.title}",
        f"- **item_id:** {item.item_id}",
        f"- **kind:** {item.kind}",
        f"- **title:** {item.title}",
        f"- **date:** {item.date or 'null'}",
        f"- **slides_url:** {item.slides_url or 'null'}",
        f"- **video_url:** {item.video_url or 'null'}",
        f"- **repo_url:** {item.repo_url or 'null'}",
        f"- **source_url:** {item.source_url or 'null'}",
    ]
    if item.extra_urls:
        meta_lines.append("\n### Reference Links")
        for label, url in item.extra_urls.items():
            meta_lines.append(f"- [{label}]({url})")

    prompt_path = item_dir / "gemini_prompt.md"
    prompt_path.write_text(template + "\n" + "\n".join(meta_lines) + "\n", encoding="utf-8")
    return prompt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare per-item prompts for Gemini.")
    parser.add_argument("--course", required=True, help="Course ID, e.g. cmu-11768")
    parser.add_argument("--items", nargs="*", help="Optional item IDs, e.g. L01 A1")
    args = parser.parse_args()

    course_raw_dir = Path("raw") / args.course
    manifest_path = course_raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    manifest = CourseManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    items = manifest.items
    if args.items:
        wanted = {i.upper() for i in args.items}
        items = [i for i in items if i.item_id.upper() in wanted]

    done_count = 0
    print(f"Preparing Gemini prompts for {len(items)} item(s) in {args.course}...\n")
    for item in items:
        folder = "lectures" if item.kind == "lecture" else "assignments"
        item_dir = course_raw_dir / folder / item.slug
        target_path = Path("courses") / args.course / folder / f"{item.slug}.md"
        is_done = target_path.exists()
        done_count += int(is_done)

        prompt_path = build_item_prompt(manifest, item, item_dir)

        attachments: list[str] = []
        if (item_dir / "slides.pdf").exists():
            attachments.append("slides.pdf")
        if (item_dir / "transcript.md").exists():
            attachments.append("transcript.md")
        elif item.video_url:
            attachments.append(f"YouTube URL: {item.video_url}")
        for gh_file in ("README.md", "ASSIGNMENT.md"):
            if (item_dir / gh_file).exists():
                attachments.append(gh_file)

        status = "DONE" if is_done else "TODO"
        print(f"[{status}] {item.item_id:<4} | {item.title[:52]}")
        print(f"       Folder : {item_dir}")
        print(f"       Attach : {', '.join(attachments) if attachments else 'none'}")
        print(f"       Prompt : {prompt_path}")
        print(f"       Save to: {target_path}\n")

    print(f"Progress: {done_count}/{len(items)} synthesized into courses/{args.course}/")


if __name__ == "__main__":
    main()
