from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from youtube_transcript_api import YouTubeTranscriptApi

from adapters.base import CourseItem, CourseManifest


def extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url)
    if "youtu.be" in parsed.netloc:
        return parsed.path.lstrip("/").split("/")[0]
    if "youtube.com" in parsed.netloc:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        if parsed.path.startswith(("/embed/", "/live/", "/shorts/")):
            parts = [p for p in parsed.path.split("/") if p]
            return parts[1] if len(parts) > 1 else None
    return None


def normalize_pdf_url(url: str) -> str:
    """Convert Google Slides/Drive view links to direct PDF download URLs."""
    if "docs.google.com/presentation/d/" in url:
        if m := re.search(r"/d/([a-zA-Z0-9_-]+)", url):
            return f"https://docs.google.com/presentation/d/{m.group(1)}/export/pdf"
    if "drive.google.com/file/d/" in url:
        if m := re.search(r"/d/([a-zA-Z0-9_-]+)", url):
            return f"https://drive.google.com/uc?export=download&id={m.group(1)}"
    return url


def fetch_slides(client: httpx.Client, url: str, out_dir: Path) -> str:
    pdf_path = out_dir / "slides.pdf"
    if pdf_path.exists() and pdf_path.stat().st_size > 1024:
        return f"cached ({pdf_path.stat().st_size / (1024 * 1024):.1f} MB)"

    try:
        resp = client.get(normalize_pdf_url(url), follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        if b"%PDF" not in resp.content[:1024]:
            return f"not-a-pdf ({resp.headers.get('content-type', 'unknown')})"
        pdf_path.write_bytes(resp.content)
        size_mb = len(resp.content) / (1024 * 1024)
        return f"ok ({size_mb:.1f} MB)"
    except Exception as exc:
        return f"failed ({exc})"


def fetch_transcript(url: str, out_dir: Path) -> str:
    md_path = out_dir / "transcript.md"
    if md_path.exists():
        return "cached"

    video_id = extract_youtube_id(url)
    if not video_id:
        return "invalid-yt-url"

    try:
        ytt = YouTubeTranscriptApi()
        transcript = ytt.fetch(video_id)
        lines = [
            f"---\nsource_url: {url}\nvideo_id: {video_id}\n---\n",
            "# Video Transcript\n",
        ]
        for snippet in transcript:
            start = int(snippet.start)
            mm, ss = divmod(start, 60)
            text = snippet.text.replace("\n", " ").strip()
            lines.append(f"- [{mm:02d}:{ss:02d}](https://youtu.be/{video_id}?t={start}) {text}")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        time.sleep(4.0)  # polite pacing to avoid YouTube IP rate limits
        return f"ok ({len(transcript)} segments)"
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc})"


def fetch_github_assignment(client: httpx.Client, repo_url: str, out_dir: Path) -> str:
    m = re.search(r"github\.com/([^/]+)/([^/]+)", repo_url)
    if not m:
        return "invalid-gh-url"
    owner, repo = m.group(1), m.group(2).removesuffix(".git")

    saved: list[str] = []
    for filename in ("README.md", "ASSIGNMENT.md"):
        dest = out_dir / filename
        if dest.exists():
            saved.append(f"{filename}[cached]")
            continue
        for branch in ("main", "master"):
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{filename}"
            resp = client.get(raw_url, follow_redirects=True, timeout=20.0)
            if resp.status_code == 200:
                header = f"---\nsource_url: {repo_url}/blob/{branch}/{filename}\n---\n\n"
                dest.write_text(header + resp.text, encoding="utf-8")
                saved.append(filename)
                break
    return ", ".join(saved) if saved else "no-markdown-found"


def fetch_source_page(client: httpx.Client, url: str, out_dir: Path) -> str:
    """Cache a generic HTML source page with its canonical URL."""
    dest = out_dir / "source.html"
    if dest.exists() and dest.stat().st_size > 0:
        return f"cached ({dest.stat().st_size} bytes)"
    try:
        resp = client.get(url, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "html" not in content_type.lower() and "text" not in content_type.lower():
            return f"not-html ({content_type or 'unknown'})"
        dest.write_text(f"<!-- source_url: {url} -->\n{resp.text}", encoding="utf-8")
        return f"ok ({len(resp.content)} bytes)"
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc})"


def ingest_item(client: httpx.Client, course_raw_dir: Path, item: CourseItem) -> None:
    folder = "lectures" if item.kind == "lecture" else "assignments"
    item_dir = course_raw_dir / folder / item.slug
    item_dir.mkdir(parents=True, exist_ok=True)
    (item_dir / "meta.json").write_text(item.model_dump_json(indent=2), encoding="utf-8")

    statuses: list[str] = []
    if item.slides_url:
        statuses.append(f"slides={fetch_slides(client, item.slides_url, item_dir)}")
    if item.video_url:
        statuses.append(f"transcript={fetch_transcript(item.video_url, item_dir)}")
    if item.repo_url:
        statuses.append(f"github={fetch_github_assignment(client, item.repo_url, item_dir)}")
    if item.source_url:
        statuses.append(f"source={fetch_source_page(client, item.source_url, item_dir)}")

    print(f"  [{item.item_id:<4}] {item.title[:48]:<48} | " + " | ".join(statuses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Gather raw course materials (PDFs, transcripts, GitHub docs).")
    parser.add_argument("--course", required=True, help="Course ID, e.g. cmu-11768")
    parser.add_argument("--items", nargs="*", help="Optional item IDs to ingest, e.g. L07 L13 L15")
    args = parser.parse_args()

    course_raw_dir = Path("raw") / args.course
    manifest_path = course_raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}. Run the course adapter first.")

    manifest = CourseManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    items = manifest.items
    if args.items:
        wanted = {i.upper() for i in args.items}
        items = [i for i in items if i.item_id.upper() in wanted]

    print(f"Gathering materials for {len(items)} item(s) in {manifest.course.course_id}...\n")
    # Force IPv4 to avoid WSL2 IPv6 "Network is unreachable" errors
    transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=2)
    with httpx.Client(transport=transport, headers={"User-Agent": "ai-ds-kb-ingester/1.0"}) as client:
        for item in items:
            ingest_item(client, course_raw_dir, item)
    print("\nDone.")


if __name__ == "__main__":
    main()
