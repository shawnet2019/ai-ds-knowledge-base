from __future__ import annotations

import asyncio
import re
from pathlib import Path

import yaml
from playwright.async_api import async_playwright

from adapters.base import BaseAdapter, CourseItem, CourseManifest, CourseMetadata, slugify

BASE_URL = "https://www.cmu-agents.com"
COURSE_YAML = Path("courses/cmu-11768/course.yaml")


class CMU11768Adapter(BaseAdapter):
    course_id = "cmu-11768"

    async def fetch_manifest(self) -> CourseManifest:
        meta_dict = yaml.safe_load(COURSE_YAML.read_text(encoding="utf-8"))
        metadata = CourseMetadata(**meta_dict)

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()

            # 1. Scrape #/schedule
            await page.goto(f"{BASE_URL}/#/schedule", wait_until="networkidle")
            await page.wait_for_selector(".schedule-item", timeout=10000)

            raw_cards = await page.evaluate(
                """() => {
                    return Array.from(document.querySelectorAll('.schedule-item')).map(card => {
                        const lines = card.innerText
                            .split('\\n')
                            .map(s => s.trim())
                            .filter(Boolean);
                        const links = Array.from(card.querySelectorAll('a')).map(a => ({
                            text: a.innerText.trim(),
                            href: a.href
                        }));
                        return { lines, links };
                    });
                }"""
            )

            # 2. Scrape #/assignments
            await page.goto(f"{BASE_URL}/#/assignments", wait_until="networkidle")
            await page.wait_for_timeout(1500)

            raw_assignments = await page.evaluate(
                """() => {
                    return Array.from(document.querySelectorAll('a'))
                        .filter(a => a.href && a.href.includes('github.com/cmu-agents/assignment-'))
                        .map(a => {
                            const card = a.closest('div, section, article, li');
                            const heading = card ? card.querySelector('h1, h2, h3, h4') : null;
                            return {
                                title: heading ? heading.innerText.trim() : a.href.split('/').pop(),
                                href: a.href
                            };
                        });
                }"""
            )

            await browser.close()

        items: list[CourseItem] = []

        # Parse lectures from schedule cards
        lec_num = 0
        for card in raw_cards:
            lines = card["lines"]
            if len(lines) < 2:
                continue

            date_str = lines[0]
            title = lines[1]

            slide_url: str | None = None
            video_url: str | None = None
            extra_urls: dict[str, str] = {}

            for link in card["links"]:
                href = link["href"]
                label = link["text"]
                lower_label = label.lower()
                if not href or href.startswith(f"{BASE_URL}/#/"):
                    continue
                if href.endswith(".pdf") or "slides" in lower_label:
                    slide_url = href
                elif "youtube.com" in href or "youtu.be" in href or "recording" in lower_label:
                    video_url = href
                elif label:
                    extra_urls[label] = href

            # Skip non-lecture calendar entries (e.g., holidays, project hours) with no media
            if not slide_url and not video_url:
                continue

            lec_num += 1
            items.append(
                CourseItem(
                    item_id=f"L{lec_num:02d}",
                    kind="lecture",
                    number=lec_num,
                    title=title,
                    slug=f"{lec_num:02d}_{slugify(title)}",
                    date=date_str,
                    slide_url=slide_url,
                    video_url=video_url,
                    extra_urls=extra_urls,
                )
            )

        # Parse GitHub assignments (deduplicated by repo URL)
        seen_repos: set[str] = set()
        for a in raw_assignments:
            href = a["href"].rstrip("/")
            if href in seen_repos:
                continue
            seen_repos.add(href)
            match = re.search(r"assignment-(\d+)", href)
            num = int(match.group(1)) if match else len(seen_repos)
            title = a["title"] or f"Assignment {num}"
            items.append(
                CourseItem(
                    item_id=f"A{num}",
                    kind="assignment",
                    number=num,
                    title=title,
                    slug=f"a{num}_{slugify(title)}",
                    repo_url=href,
                )
            )

        return CourseManifest(course=metadata, items=items)


if __name__ == "__main__":
    manifest = asyncio.run(CMU11768Adapter().fetch_manifest())
    out_path = Path("raw/cmu-11768/manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    lectures = [i for i in manifest.items if i.kind == "lecture"]
    assignments = [i for i in manifest.items if i.kind == "assignment"]
    print(f"Saved manifest to {out_path}")
    print(f"Lectures found   : {len(lectures)}")
    print(f"Assignments found: {len(assignments)}\n")
    for item in manifest.items:
        flags = []
        if item.slide_url:
            flags.append("PDF")
        if item.video_url:
            flags.append("YT")
        if item.repo_url:
            flags.append("GH")
        if item.extra_urls:
            flags.append(f"{len(item.extra_urls)} refs")
        print(f"  {item.item_id:<4} | {item.date or '-':<11} | {', '.join(flags):<18} | {item.title[:60]}")
