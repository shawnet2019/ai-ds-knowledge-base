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
    Explicit recording links take precedence over secondary YouTube references.
    """
    slides_url: str | None = None
    video_url: str | None = None
    video_is_recording = False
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
        is_recording_link = "recording" in lower_label
        is_video_link = "youtube.com" in lower_href or "youtu.be" in lower_href or is_recording_link

        if is_slide_link:
            if slides_url is None:
                slides_url = href
            else:
                extra_urls[label or _fallback_label(href)] = href
        elif is_video_link:
            if video_url is None:
                video_url = href
                video_is_recording = is_recording_link
            elif is_recording_link and not video_is_recording:
                extra_urls[_fallback_label(video_url)] = video_url
                video_url = href
                video_is_recording = True
            else:
                extra_urls[label or _fallback_label(href)] = href
        else:
            extra_urls[label or _fallback_label(href)] = href

    return slides_url, video_url, extra_urls
