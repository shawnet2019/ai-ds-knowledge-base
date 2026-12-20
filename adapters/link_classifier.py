from __future__ import annotations

from collections.abc import Iterable


def _fallback_label(href: str) -> str:
    name = href.rstrip("/").split("/")[-1]
    return name or href


def classify_schedule_links(
    links: Iterable[dict[str, str]],
    base_url: str,
) -> tuple[str | None, str | None, dict[str, str]]:
    """Classify course schedule links into (slides_url, video_url, extra_urls).

    Only links explicitly labeled as slides or hosted under `<base_url>/slides/`
    populate `slides_url`; external paper/report PDFs go to `extra_urls`.
    Only links explicitly labeled as lecture recordings/videos populate
    `video_url`; secondary YouTube talks go to `extra_urls`.
    """
    slides_url: str | None = None
    video_url: str | None = None
    extra_urls: dict[str, str] = {}
    slides_prefix = f"{base_url.rstrip('/').lower()}/slides/"
    hash_prefix = f"{base_url.rstrip('/')}/#/"

    for link in links:
        href = (link.get("href") or "").strip()
        label = (link.get("text") or "").strip()
        lower_label = label.lower()
        lower_href = href.lower()
        if not href or href.startswith(hash_prefix):
            continue

        is_slide_link = "slides" in lower_label or slides_prefix in lower_href
        is_recording_link = (
            "recording" in lower_label
            or "lecture video" in lower_label
            or lower_label in {"video", "lecture"}
        )

        if is_slide_link:
            if slides_url is None:
                slides_url = href
            else:
                extra_urls[label or _fallback_label(href)] = href
        elif is_recording_link:
            if video_url is None:
                video_url = href
            else:
                extra_urls[label or _fallback_label(href)] = href
        else:
            extra_urls[label or _fallback_label(href)] = href

    return slides_url, video_url, extra_urls
