from __future__ import annotations

import asyncio
import re
from pathlib import Path

import yaml
from playwright.async_api import async_playwright

from adapters.base import BaseAdapter, CourseItem, CourseManifest, CourseMetadata, slugify
from adapters.link_classifier import classify_schedule_links

BASE_URL = "https://www.cmu-agents.com"
COURSE_YAML = Path("courses/cmu-11768/course.yaml")

# Official CMU AI Agents 2026 YouTube recordings not yet linked on cmu-agents.com/#/schedule.
# Scraped schedule video URLs always take precedence if/when posted on the course website.
FALLBACK_VIDEO_URLS: dict[int, str] = {
    15: "https://www.youtube.com/watch?v=qX8_ct9cqC0",  # 15. Orchestration and Monitoring
    16: "https://www.youtube.com/watch?v=rhj9AdsWDYM",  # 17. AI Agents for Human Work
    17: "https://www.youtube.com/watch?v=t3zeTlQBt3Y",  # 18. Multi-agent Interaction
    18: "https://www.youtube.com/watch?v=BpIVqnbSwuM",  # 19. Rethinking Human-AI Collaboration in the Agentic Era
    19: "https://www.youtube.com/watch?v=0ju3yJP47JM",  # 20. Reranking and Critic Models
    20: "https://www.youtube.com/watch?v=ynZna2zE-Dk",  # 21. Search and Planning
    21: "https://www.youtube.com/watch?v=Npwta2MZFEk",  # 22. How to Trust Your AI Agents
}


def parse_schedule_card(card: dict, lec_num: int) -> CourseItem | None:
    lines = card["lines"]
    if len(lines) < 2:
        return None

    date_str = lines[0]
    title = lines[1]

    slides_url, video_url, extra_urls = classify_schedule_links(card["links"], BASE_URL)

    # Skip non-lecture calendar entries (e.g., holidays, project hours) with no media
    if not slides_url and not video_url:
        return None

    if video_url is None:
        video_url = FALLBACK_VIDEO_URLS.get(lec_num)

    return CourseItem(
        item_id=f"L{lec_num:02d}",
        kind="lecture",
        number=lec_num,
        title=title,
        slug=f"{lec_num:02d}_{slugify(title)}",
        date=date_str,
        slides_url=slides_url,
        video_url=video_url,
        extra_urls=extra_urls,
    )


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
                            text: (a.innerText || a.textContent || '').trim(),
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
            item = parse_schedule_card(card, lec_num + 1)
            if item is None:
                continue
            lec_num += 1
            items.append(item)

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
        if item.slides_url:
            flags.append("PDF")
        if item.video_url:
            flags.append("YT")
        if item.repo_url:
            flags.append("GH")
        if item.extra_urls:
            flags.append(f"{len(item.extra_urls)} refs")
        print(f"  {item.item_id:<4} | {item.date or '-':<11} | {', '.join(flags):<18} | {item.title[:60]}")
