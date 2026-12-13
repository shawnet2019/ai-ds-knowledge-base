from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

from adapters.base import slugify

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
PROMPT_TEMPLATE = Path("scripts/prompts/paper_synthesis.md")


def extract_arxiv_id(raw: str) -> str:
    m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", raw)
    if not m:
        raise SystemExit(f"Could not extract an ArXiv ID from: {raw}")
    return re.sub(r"v\d+$", "", m.group(1))


def fetch_arxiv_metadata(client: httpx.Client, arxiv_id: str) -> dict:
    resp = client.get(
        f"https://export.arxiv.org/api/query?id_list={arxiv_id}",
        follow_redirects=True,
        timeout=30.0,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    entry = root.find("atom:entry", ATOM_NS)
    if entry is None:
        raise SystemExit(f"No ArXiv entry found for {arxiv_id}")

    title = " ".join((entry.findtext("atom:title", "", ATOM_NS) or "").split())
    published = entry.findtext("atom:published", "", ATOM_NS) or ""
    year = int(published[:4]) if published[:4].isdigit() else 0
    authors = [
        " ".join((a.findtext("atom:name", "", ATOM_NS) or "").split())
        for a in entry.findall("atom:author", ATOM_NS)
    ]
    return {
        "paper_id": arxiv_id,
        "title": title,
        "authors": authors,
        "year": year,
        "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an ArXiv paper PDF and prepare a Gemini synthesis prompt.")
    parser.add_argument("source", help="ArXiv URL or ID (e.g. https://arxiv.org/abs/2302.04761 or 2302.04761)")
    parser.add_argument(
        "--recommended-by",
        nargs="*",
        default=[],
        help="Course/lecture tags, e.g. cmu-11768:L01 cmu-11768:L02",
    )
    args = parser.parse_args()

    arxiv_id = extract_arxiv_id(args.source)
    transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=2)

    with httpx.Client(transport=transport, headers={"User-Agent": "ai-ds-kb-ingester/1.0"}) as client:
        meta = fetch_arxiv_metadata(client, arxiv_id)
        slug = f"{arxiv_id}_{slugify(meta['title'], max_len=45)}"
        paper_dir = Path("raw/papers") / slug
        paper_dir.mkdir(parents=True, exist_ok=True)

        meta["recommended_by"] = args.recommended_by
        (paper_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        pdf_path = paper_dir / "paper.pdf"
        if pdf_path.exists() and pdf_path.stat().st_size > 1024:
            pdf_status = f"cached ({pdf_path.stat().st_size / (1024 * 1024):.1f} MB)"
        else:
            resp = client.get(meta["pdf_url"], follow_redirects=True, timeout=60.0)
            resp.raise_for_status()
            if b"%PDF" not in resp.content[:1024]:
                raise SystemExit(f"Expected PDF from {meta['pdf_url']}, got {resp.headers.get('content-type')}")
            pdf_path.write_bytes(resp.content)
            pdf_status = f"ok ({len(resp.content) / (1024 * 1024):.1f} MB)"

    template = PROMPT_TEMPLATE.read_text(encoding="utf-8").strip()
    rec_yaml = ", ".join(f'"{r}"' for r in args.recommended_by)
    authors_preview = ", ".join(meta["authors"][:6]) + (" et al." if len(meta["authors"]) > 6 else "")
    meta_block = "\n".join([
        "\n---\n",
        "## Paper Metadata",
        f"- **paper_id:** {meta['paper_id']}",
        f"- **title:** {meta['title']}",
        f"- **authors:** {authors_preview}",
        f"- **year:** {meta['year']}",
        f"- **url:** {meta['abs_url']}",
        f"- **recommended_by:** [{rec_yaml}]",
    ])
    prompt_path = paper_dir / "gemini_prompt.md"
    prompt_path.write_text(template + "\n" + meta_block + "\n", encoding="utf-8")

    target_path = Path("papers") / f"{slug}.md"
    status = "DONE" if target_path.exists() else "TODO"
    print(f"[{status}] {meta['paper_id']} | {meta['title']}")
    print(f"       PDF    : {pdf_path} ({pdf_status})")
    print(f"       Prompt : {prompt_path}")
    print(f"       Save to: {target_path}\n")
    print("Next (WSL2 -> Windows):")
    print(f"  clip.exe < {prompt_path}")
    print(f'  explorer.exe "$(wslpath -w {paper_dir})"')


if __name__ == "__main__":
    main()
