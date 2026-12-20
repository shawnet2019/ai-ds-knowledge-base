from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


def slugify(text: str, max_len: int = 60) -> str:
    """Convert a lecture or assignment title into a clean filesystem slug."""
    cleaned = re.sub(r"[^\w\s-]", "", text.lower()).strip()
    return re.sub(r"[-\s]+", "_", cleaned)[:max_len].strip("_")


class CourseMetadata(BaseModel):
    """Shared course metadata; reject misspelled or unconsumed YAML fields."""

    model_config = ConfigDict(extra="forbid")

    course_id: str
    title: str
    institution: str
    term: str
    instructors: list[str] = Field(default_factory=list)
    teaching_assistants: list[str] = Field(default_factory=list)
    url: str
    code_url: str | None = None
    playlist_url: str | None = None
    tags: list[str] = Field(default_factory=list)


class CourseItem(BaseModel):
    item_id: str
    kind: Literal["lecture", "assignment", "reading", "recitation"]
    number: int
    title: str
    slug: str
    date: str | None = None
    slides_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("slides_url", "slide_url"),
    )
    video_url: str | None = None
    repo_url: str | None = None
    source_url: str | None = None
    extra_urls: dict[str, str] = Field(default_factory=dict)


class CourseManifest(BaseModel):
    course: CourseMetadata
    items: list[CourseItem] = Field(default_factory=list)


class BaseAdapter(ABC):
    """All course scrapers inherit from this class and return a CourseManifest."""

    course_id: str

    @abstractmethod
    async def fetch_manifest(self) -> CourseManifest:
        """Scrape or load course links and return a validated CourseManifest."""
        raise NotImplementedError
