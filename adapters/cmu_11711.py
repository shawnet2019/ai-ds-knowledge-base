from __future__ import annotations

import asyncio
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import yaml

from adapters.base import BaseAdapter, CourseItem, CourseManifest, CourseMetadata, slugify

BASE_URL = "https://cmu-l3.github.io/anlp-spring2026/"
COURSE_YAML = Path("courses/cmu-11711/course.yaml")
VIDEO_PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLqC25OT8ZpD15emhQhNjRLym77-sp2kAx"
VIDEO_URLS = {
    1: "https://www.youtube.com/watch?v=dnnBCi-qd0Q",
    2: "https://www.youtube.com/watch?v=TVA86i4hqKI",
    3: "https://www.youtube.com/watch?v=Ry-4oRYXtfA",
    4: "https://www.youtube.com/watch?v=Q459NFqqs2Q",
    5: "https://www.youtube.com/watch?v=whXoXa0dPUc",
    6: "https://www.youtube.com/watch?v=gFK1JvdtlP4",
    7: "https://www.youtube.com/watch?v=cw5aGZ4Mid4",
    8: "https://www.youtube.com/watch?v=es9IPCOgQgs",
    9: "https://www.youtube.com/watch?v=MRtYdi4CdmA",
    10: "https://www.youtube.com/watch?v=uoM32c4BQ-g",
    11: "https://www.youtube.com/watch?v=1fClfAI6hmA",
    12: "https://www.youtube.com/watch?v=tvZyZ2uNZqY",
    13: "https://www.youtube.com/watch?v=jkZv7zCSYPo",
    14: "https://www.youtube.com/watch?v=6h91BZUX2QA",
    15: "https://www.youtube.com/watch?v=EVt3hulvnl0",
    16: "https://www.youtube.com/watch?v=_6lgEwYkqSg",
    17: "https://www.youtube.com/watch?v=KtlCL-4PfCE",
    18: "https://www.youtube.com/watch?v=VPcsAiUyu3Q",
    19: "https://www.youtube.com/watch?v=Zj2qroYn-Rw",
    20: "https://www.youtube.com/watch?v=Nqss-k3icXE",
    21: "https://www.youtube.com/watch?v=JpW5dl6H-wU",
    22: "https://www.youtube.com/watch?v=pSWrrq0D6M4",
    23: "https://www.youtube.com/watch?v=ZRA00pilC6k",
}


class _ScheduleParser(HTMLParser):
    """Parse the static schedule and assignment sections without a browser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict] = []
        self.assignments: list[dict[str, str]] = []
        self.in_schedule_row = False
        self.schedule_li_depth = 0
        self.in_assignment_section = False
        self.current_row: dict | None = None
        self.current_col: str | None = None
        self.col1_count = 0
        self.current_link: dict[str, str] | None = None
        self.current_text: list[str] = []
        self.in_span = False
        self.span_text: list[str] = []
        self.reading_group = "additional-reading"

    @staticmethod
    def _classes(attrs: list[tuple[str, str | None]]) -> set[str]:
        return set((dict(attrs).get("class") or "").split())

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        classes = self._classes(attrs_list)
        ident = attrs.get("id", "")

        if tag == "li" and "table-row" in classes:
            self.in_schedule_row = True
            self.schedule_li_depth = 1
            self.col1_count = 0
            self.current_row = {
                "event": "", "type": "", "title": "", "date": None,
                "slides_url": None, "code_url": None,
                "main_readings": [], "additional_readings": [],
            }
        elif tag == "li" and self.in_schedule_row:
            self.schedule_li_depth += 1
        elif ident == "assignments":
            self.in_assignment_section = True
        elif self.in_schedule_row and tag == "div" and "col-1" in classes:
            self.col1_count += 1
            self.current_col = "event" if self.col1_count == 1 else "type"
        elif self.in_schedule_row and tag == "div" and "col-2" in classes:
            self.current_col = "description"
        elif self.in_schedule_row and tag == "div" and "col-3" in classes:
            self.current_col = "resources"
        elif self.in_schedule_row and tag == "span":
            self.in_span = True
            self.span_text = []
        elif (self.in_schedule_row or self.in_assignment_section) and tag == "a":
            self.current_link = {"text": "", "href": urljoin(BASE_URL, attrs.get("href", ""))}
        if tag == "a":
            self.current_text = []

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not text:
            return
        if self.current_link is not None:
            self.current_link["text"] += (" " if self.current_link["text"] else "") + text
        if self.in_schedule_row and self.current_col:
            field = {"description": "title", "resources": "event"}.get(self.current_col, self.current_col)
            if field in self.current_row:
                self.current_row[field] += (" " if self.current_row[field] else "") + text
        if self.in_span:
            self.span_text.append(text)

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self.in_span:
            marker = " ".join(self.span_text).lower()
            if "main readings" in marker:
                self.reading_group = "main-reading"
            elif "additional references" in marker or "secondary readings" in marker:
                self.reading_group = "additional-reading"
            self.in_span = False
            self.span_text = []
        elif tag == "a" and self.current_link is not None:
            link = self.current_link
            if self.in_schedule_row and self.current_row is not None:
                label = link["text"].lower()
                if "slides" in label:
                    self.current_row["slides_url"] = link["href"]
                elif "code" in label:
                    self.current_row["code_url"] = link["href"]
                elif self.reading_group == "main-reading":
                    self.current_row["main_readings"].append(link)
                else:
                    self.current_row["additional_readings"].append(link)
            elif self.in_assignment_section and "assignment" in link["href"].lower():
                self.assignments.append(link)
            self.current_link = None
        elif tag == "li" and self.in_schedule_row:
            self.schedule_li_depth -= 1
            if self.schedule_li_depth > 0:
                return
            if self.current_row is not None:
                self.rows.append(self.current_row)
            self.current_row = None
            self.in_schedule_row = False
            self.current_col = None
        elif tag == "div" and self.in_schedule_row:
            self.current_col = None


def _date_from_event(event: str) -> str | None:
    import re
    match = re.search(r"\d{2}/\d{2}/\d{4}", event)
    return match.group(0) if match else None


def _title_from_description(description: str) -> str:
    title = description
    for marker in ("[slides]", "[code]"):
        title = title.split(marker, 1)[0]
    if "|" in title:
        title = title.split("|", 1)[1].strip()
    category_prefix = re.compile(
        r"^(?:Fundamentals|Architectures(?:\s+[IVX]+)?|Learning & Inference|"
        r"Learning(?:\s+[IVX]+)?|"
        r"Inference(?:\s+[IVX]+)?|Modeling(?:\s+[IVX]+)?|Evaluation|"
        r"Reinforcement Learning(?:\s+[IVX]+)?|RL and Agents|Scaling and Efficiency)"
        r"(?::)?\s+"
    )
    title = category_prefix.sub("", title, count=1)
    duplicate_category_prefix = re.compile(
        r"^(?:Fundamentals|Architectures(?:\s+[IVX]+)?|Learning(?:\s+[IVX]+)?|"
        r"Inference(?:\s+[IVX]+)?|Modeling(?:\s+[IVX]+)?|"
        r"Reinforcement Learning(?:\s+[IVX]+)?)(?::)\s+"
    )
    title = duplicate_category_prefix.sub("", title, count=1)
    return title.strip()


def parse_schedule_row(row: dict, lecture_number: int) -> CourseItem | None:
    if not row.get("type", "").strip().lower().startswith("lecture"):
        return None
    title = _title_from_description(row.get("title", ""))
    if not title:
        return None

    extra_urls: dict[str, str] = {}
    if row.get("code_url"):
        extra_urls["code"] = row["code_url"]
    for group in ("main_readings", "additional_readings"):
        for index, link in enumerate(row.get(group, []), start=1):
            label = link.get("text", "").strip() or f"{group}-{index}"
            key = f"{group}:{label}"
            if key in extra_urls:
                key = f"{key}:{index}"
            extra_urls[key] = link["href"]

    return CourseItem(
        item_id=f"L{lecture_number:02d}",
        kind="lecture",
        number=lecture_number,
        title=title,
        slug=f"{lecture_number:02d}_{slugify(title)}",
        date=_date_from_event(row.get("event", "")),
        slides_url=row.get("slides_url"),
        video_url=VIDEO_URLS.get(lecture_number),
        extra_urls=extra_urls,
    )


class CMU11711Adapter(BaseAdapter):
    course_id = "cmu-11711"

    async def fetch_manifest(self) -> CourseManifest:
        metadata = CourseMetadata(**yaml.safe_load(COURSE_YAML.read_text(encoding="utf-8")))
        request = Request(BASE_URL, headers={"User-Agent": "ai-ds-knowledge-base/1.0"})
        with urlopen(request, timeout=30) as response:
            html = response.read().decode("utf-8")
        parser = _ScheduleParser()
        parser.feed(html)

        items: list[CourseItem] = []
        lecture_number = 0
        for row in parser.rows:
            item = parse_schedule_row(row, lecture_number + 1)
            if item is not None:
                lecture_number += 1
                items.append(item)

        seen: set[str] = set()
        for link in parser.assignments:
            href = link["href"].rstrip("/")
            if href in seen:
                continue
            seen.add(href)
            title = link["text"] or "Assignment"
            if "assignment3&4" in href:
                for number, assignment_title in ((3, "Assignment 3: Baseline Reproduction"), (4, "Assignment 4: Final Project")):
                    items.append(CourseItem(
                        item_id=f"A{number}", kind="assignment", number=number,
                        title=assignment_title, slug=f"a{number}_{slugify(assignment_title)}", source_url=href,
                    ))
            else:
                number = int(href.rstrip("/").split("assignment")[-1])
                items.append(CourseItem(
                    item_id=f"A{number}", kind="assignment", number=number,
                    title=title, slug=f"a{number}_{slugify(title)}", source_url=href,
                ))

        return CourseManifest(course=metadata, items=items)


if __name__ == "__main__":
    manifest = asyncio.run(CMU11711Adapter().fetch_manifest())
    out_path = Path("raw/cmu-11711/manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved manifest to {out_path}")
    print(f"Lectures found   : {sum(i.kind == 'lecture' for i in manifest.items)}")
    print(f"Assignments found: {sum(i.kind == 'assignment' for i in manifest.items)}")
