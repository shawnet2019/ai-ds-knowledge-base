import tempfile
import unittest
from pathlib import Path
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

    def test_missing_frontmatter_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "note.md"
            p.write_text("# Note", encoding="utf-8")
            self.assertTrue(validate(p))


if __name__ == "__main__":
    unittest.main()
