import tempfile
import unittest
from pathlib import Path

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

    def test_missing_frontmatter_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("# Note", encoding="utf-8")
            self.assertTrue(validate(p))

    def test_link_classifier_keeps_slides_and_recording_over_reading_pdfs(self):
        links = [
            {"text": "Lecture 11 slides", "href": "https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf"},
            {"text": "Lecture 11 recording", "href": "https://www.youtube.com/watch?v=jKx7_fOZRzg&index=11"},
            {"text": "Ng et al. 1999", "href": "https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf"},
            {"text": "Bonus talk", "href": "https://www.youtube.com/watch?v=fjHtjT7GO1c"},
        ]
        slide_url, video_url, extra_urls = classify_schedule_links(links, "https://www.cmu-agents.com")
        self.assertEqual(slide_url, "https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf")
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
        slide_url, video_url, extra_urls = classify_schedule_links(links, "https://www.cmu-agents.com")
        self.assertEqual(slide_url, "https://www.cmu-agents.com/slides/2026-10-27-zora-wang.pdf")
        self.assertIsNone(video_url)
        self.assertIn("Canaries paper", extra_urls)


if __name__ == "__main__":
    unittest.main()
