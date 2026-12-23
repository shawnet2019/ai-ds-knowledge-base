import tempfile
import unittest
from pathlib import Path

from adapters.base import CourseItem
from adapters.cmu_11711 import VIDEO_URLS, _title_from_description, parse_schedule_row
from adapters.cmu_11768 import FALLBACK_VIDEO_URLS, parse_schedule_card
from adapters.link_classifier import classify_schedule_links
from scripts.build_bundles import normalize_latex, parse_markdown
from scripts.validate_notes import validate


class KnowledgeBaseTests(unittest.TestCase):
    def test_frontmatter_is_parsed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("---\ncourse_id: test\ntags: [x]\n---\n\n# Note", encoding="utf-8")
            meta, raw, body = parse_markdown(p)
            self.assertEqual(meta["course_id"], "test")
            self.assertIn("tags:", raw)
            self.assertIn("# Note", body)

    def test_math_normalization(self):
        self.assertIn("$$", normalize_latex(r"\[x^2\]"))
        self.assertEqual(normalize_latex(r"\(x + y\)"), "$x + y$")

    def test_math_normalization_preserves_display_math_linebreaks(self):
        block = "$$\n\\begin{aligned}\na &= 1 \\\\[6pt]\nb &= 2\n\\end{aligned}\n$$"
        self.assertEqual(normalize_latex(block), block)

    def test_course_item_supports_generic_source_url(self):
        item = CourseItem(
            item_id="A1",
            kind="assignment",
            number=1,
            title="Assignment 1",
            slug="a1_assignment_1",
            source_url="https://example.com/assignment1",
        )
        self.assertEqual(item.source_url, "https://example.com/assignment1")
        self.assertIn('"source_url"', item.model_dump_json())

    def test_cmu_11711_schedule_category_prefixes_are_removed(self):
        cases = {
            "Fundamentals Introduction & Fundamentals [slides] [code]": "Introduction & Fundamentals",
            "Fundamentals Fundamentals: Learned Representations [slides] [code]": "Learned Representations",
            "Architectures Architectures I: Recurrent Neural Networks [slides] [code]": "Recurrent Neural Networks",
            "Learning & Inference Learning I: Pretraining [slides] [code]": "Pretraining",
            "RL and Agents Reinforcement Learning I: Fundamentals [slides] [code]": "Fundamentals",
            "Scaling and Efficiency Quantization [slides] [code]": "Quantization",
            "Guest Lecture: Akari Asai | Modeling Modeling I: Retrieval and RAG [slides]": "Retrieval and RAG",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(_title_from_description(source), expected)

    def test_cmu_11711_lecture_gets_video_url_and_guest_lecture_is_included(self):
        item = parse_schedule_row(
            {
                "type": "Lecture Guest Lecture: Akari Asai",
                "title": "Guest Lecture: Akari Asai | Modeling Modeling I: Retrieval and RAG [slides]",
                "event": "# 10 02/12/2026",
                "slides_url": "https://example.com/rag.pdf",
                "code_url": None,
                "main_readings": [],
                "additional_readings": [],
            },
            10,
        )
        self.assertIsNotNone(item)
        self.assertEqual(item.title, "Retrieval and RAG")
        self.assertEqual(item.video_url, VIDEO_URLS[10])

    def test_missing_frontmatter_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("# Note", encoding="utf-8")
            errors = validate(p)
            self.assertEqual(len(errors), 1)
            self.assertIn("missing YAML frontmatter", errors[0])

    def test_malformed_frontmatter_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("---\ntitle: \"Unclosed\"\ntags: [ai]\n# Missing closing delimiter\n", encoding="utf-8")
            errors = validate(p)
            self.assertEqual(len(errors), 1)
            self.assertIn("malformed YAML frontmatter", errors[0])

    def test_invalid_yaml_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("---\ntitle: [unclosed\ntags: [ai]\n---\n\n# Note", encoding="utf-8")
            errors = validate(p)
            self.assertEqual(len(errors), 1)
            self.assertIn("invalid YAML", errors[0])

    def test_non_mapping_frontmatter_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("---\n- item-1\n- item-2\n---\n\n# Note", encoding="utf-8")
            errors = validate(p)
            self.assertEqual(len(errors), 1)
            self.assertIn("frontmatter must be a mapping", errors[0])

    def test_lecture_validation_required_fields_and_media(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lecture = root / "courses" / "cmu-11768" / "lectures" / "01_intro.md"
            lecture.parent.mkdir(parents=True)

            # Valid with slides_url
            lecture.write_text(
                "---\ncourse_id: cmu-11768\nitem_id: L01\ntitle: \"Intro\"\n"
                "slides_url: \"https://example.com/slides.pdf\"\ntags: [ai-agents]\n---\n\n# Intro",
                encoding="utf-8",
            )
            self.assertEqual(validate(lecture, root), [])

            # Valid with source_urls only
            lecture.write_text(
                "---\ncourse_id: cmu-11768\nitem_id: L01\ntitle: \"Intro\"\n"
                "source_urls: [\"https://example.com/notes\"]\ntags: [ai-agents]\n---\n\n# Intro",
                encoding="utf-8",
            )
            self.assertEqual(validate(lecture, root), [])

            # Missing course_id, item_id, and media URLs
            lecture.write_text(
                "---\ntitle: \"Intro\"\ntags: [ai-agents]\n---\n\n# Intro",
                encoding="utf-8",
            )
            errors = validate(lecture, root)
            self.assertEqual(len(errors), 3)
            self.assertTrue(any("missing required field course_id" in e for e in errors))
            self.assertTrue(any("missing required field item_id" in e for e in errors))
            self.assertTrue(
                any("lecture must include at least one of slides_url, video_url, or source_urls" in e for e in errors)
            )

            # Deprecated slide_url is rejected
            lecture.write_text(
                "---\ncourse_id: cmu-11768\nitem_id: L01\ntitle: \"Intro\"\n"
                "slide_url: \"https://example.com/slides.pdf\"\nvideo_url: \"https://youtu.be/abc\"\n"
                "tags: [ai-agents]\n---\n\n# Intro",
                encoding="utf-8",
            )
            errors = validate(lecture, root)
            self.assertEqual(len(errors), 1)
            self.assertIn("deprecated field slide_url (use slides_url)", errors[0])

    def test_assignment_validation_required_fields(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            assignment = root / "courses" / "cmu-11768" / "assignments" / "a1.md"
            assignment.parent.mkdir(parents=True)

            assignment.write_text(
                "---\ncourse_id: cmu-11768\nitem_id: A1\ntitle: \"Assignment 1\"\ntags: [agents]\n---\n\n# A1",
                encoding="utf-8",
            )
            self.assertEqual(validate(assignment, root), [])

            assignment.write_text(
                "---\ntitle: \"Assignment 1\"\ntags: [agents]\n---\n\n# A1",
                encoding="utf-8",
            )
            errors = validate(assignment, root)
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("missing required field course_id" in e for e in errors))
            self.assertTrue(any("missing required field item_id" in e for e in errors))

    def test_paper_validation_required_fields(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paper = root / "papers" / "2302.04761_toolformer.md"
            paper.parent.mkdir(parents=True)

            paper.write_text(
                "---\npaper_id: \"2302.04761\"\ntitle: \"Toolformer\"\n"
                "authors: [\"Timo Schick\"]\nyear: 2023\nurl: \"https://arxiv.org/abs/2302.04761\"\n"
                "tags: [tool-use]\n---\n\n# Toolformer",
                encoding="utf-8",
            )
            self.assertEqual(validate(paper, root), [])

            paper.write_text(
                "---\ntitle: \"Toolformer\"\ntags: [tool-use]\n---\n\n# Toolformer",
                encoding="utf-8",
            )
            errors = validate(paper, root)
            self.assertEqual(len(errors), 4)
            for field in ("paper_id", "authors", "year", "url"):
                self.assertTrue(any(f"missing required field {field}" in e for e in errors))

    def test_playbook_validation_required_fields(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            playbook = root / "playbooks" / "eval_guide.md"
            playbook.parent.mkdir(parents=True)

            playbook.write_text(
                "---\ntitle: \"Evaluation Guide\"\ntags: [evaluation]\n---\n\n# Evaluation Guide",
                encoding="utf-8",
            )
            self.assertEqual(validate(playbook, root), [])

            playbook.write_text(
                "---\ntags: [evaluation]\n---\n\n# Missing Title",
                encoding="utf-8",
            )
            errors = validate(playbook, root)
            self.assertEqual(len(errors), 1)
            self.assertIn("missing required field title", errors[0])

    def test_invalid_tags_fail(self):
        cases = [
            "tags: \"ai-agents\"",
            "tags: []",
            "tags: [ai-agents, 123]",
            "tags: [\"  \"]",
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            playbook = root / "playbooks" / "guide.md"
            playbook.parent.mkdir(parents=True)
            for tag_line in cases:
                with self.subTest(tag_line=tag_line):
                    playbook.write_text(
                        f"---\ntitle: \"Guide\"\n{tag_line}\n---\n\n# Guide",
                        encoding="utf-8",
                    )
                    errors = validate(playbook, root)
                    self.assertEqual(len(errors), 1)
                    self.assertIn("tags must be a non-empty list of strings", errors[0])

    def test_course_item_standardizes_slides_url(self):
        item = CourseItem(
            item_id="L01",
            kind="lecture",
            number=1,
            title="Intro",
            slug="01_intro",
            slides_url="https://www.cmu-agents.com/slides/lecture-01.pdf",
        )
        self.assertEqual(item.slides_url, "https://www.cmu-agents.com/slides/lecture-01.pdf")
        self.assertIn('"slides_url"', item.model_dump_json())

        legacy = CourseItem.model_validate(
            {
                "item_id": "L01",
                "kind": "lecture",
                "number": 1,
                "title": "Intro",
                "slug": "01_intro",
                "slide_url": "https://www.cmu-agents.com/slides/lecture-01.pdf",
            }
        )
        self.assertEqual(legacy.slides_url, "https://www.cmu-agents.com/slides/lecture-01.pdf")

    def test_link_classifier_keeps_slides_and_recording_over_reading_pdfs(self):
        links = [
            {"text": "Lecture 11 slides", "href": "https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf"},
            {"text": "Lecture 11 recording", "href": "https://www.youtube.com/watch?v=jKx7_fOZRzg&index=11"},
            {"text": "Ng et al. 1999", "href": "https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf"},
            {"text": "Bonus talk", "href": "https://www.youtube.com/watch?v=fjHtjT7GO1c"},
        ]
        slides_url, video_url, extra_urls = classify_schedule_links(links, "https://www.cmu-agents.com")
        self.assertEqual(slides_url, "https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf")
        self.assertEqual(video_url, "https://www.youtube.com/watch?v=jKx7_fOZRzg&index=11")
        self.assertEqual(
            extra_urls["Ng et al. 1999"],
            "https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf",
        )
        self.assertEqual(extra_urls["Bonus talk"], "https://www.youtube.com/watch?v=fjHtjT7GO1c")

    def test_link_classifier_does_not_treat_external_pdf_as_slides(self):
        links = [
            {"text": "Canaries paper", "href": "https://digitaleconomy.stanford.edu/wp-content/uploads/2025/08/Canaries.pdf"},
            {"text": "Zora Wang lecture slides", "href": "https://www.cmu-agents.com/slides/2026-10-27-zora-wang.pdf"},
        ]
        slides_url, video_url, extra_urls = classify_schedule_links(links, "https://www.cmu-agents.com")
        self.assertEqual(slides_url, "https://www.cmu-agents.com/slides/2026-10-27-zora-wang.pdf")
        self.assertIsNone(video_url)
        self.assertIn("Canaries paper", extra_urls)

    def test_link_classifier_does_not_treat_external_youtube_talk_as_recording(self):
        links = [
            {"text": "Lecture 15 slides", "href": "https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf"},
            {"text": "Black Hat USA 2026: OpenAI Hugging Face incident", "href": "https://www.youtube.com/watch?v=87DyyMV0kCY"},
        ]
        slides_url, video_url, extra_urls = classify_schedule_links(links, "https://www.cmu-agents.com")
        self.assertEqual(slides_url, "https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf")
        self.assertIsNone(video_url)
        self.assertEqual(
            extra_urls["Black Hat USA 2026: OpenAI Hugging Face incident"],
            "https://www.youtube.com/watch?v=87DyyMV0kCY",
        )

    def test_cmu_11768_fallback_video_urls_fill_missing_recordings_without_overriding(self):
        card_without_video = {
            "lines": ["Tue, Oct 20", "Frameworks 2: Orchestration and Monitoring"],
            "links": [
                {"text": "Lecture 15 slides", "href": "https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf"},
            ],
        }
        item = parse_schedule_card(card_without_video, 15)
        self.assertIsNotNone(item)
        self.assertEqual(item.video_url, FALLBACK_VIDEO_URLS[15])

        card_with_video = {
            "lines": ["Tue, Oct 20", "Frameworks 2: Orchestration and Monitoring"],
            "links": [
                {"text": "Lecture 15 slides", "href": "https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf"},
                {"text": "Lecture 15 recording", "href": "https://www.youtube.com/watch?v=custom12345"},
            ],
        }
        item_with_video = parse_schedule_card(card_with_video, 15)
        self.assertIsNotNone(item_with_video)
        self.assertEqual(item_with_video.video_url, "https://www.youtube.com/watch?v=custom12345")


if __name__ == "__main__":
    unittest.main()
