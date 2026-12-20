import tempfile
import unittest
from pathlib import Path

from scripts.ingest import fetch_extra_resource

from adapters.base import CourseMetadata
from adapters.cmu_11711 import _ScheduleParser, parse_assignments, parse_schedule_row


class CMU11711AdapterTests(unittest.TestCase):
    def test_course_metadata_preserves_staff_and_code_repository(self):
        metadata = CourseMetadata(
            course_id="cmu-11711",
            title="Advanced NLP",
            institution="Carnegie Mellon University",
            term="Spring 2026",
            instructors=["Sean Welleck"],
            teaching_assistants=["Dareen Alharthi"],
            url="https://cmu-l3.github.io/anlp-spring2026/",
            code_url="https://github.com/cmu-l3/anlp-spring2026-code",
            playlist_url="https://www.youtube.com/playlist?list=PLqC25OT8ZpD15emhQhNjRLym77-sp2kAx",
        )
        self.assertEqual(metadata.teaching_assistants, ["Dareen Alharthi"])
        self.assertIn("cmu-l3/anlp-spring2026-code", metadata.code_url)
        self.assertIn("PLqC25OT8ZpD15emhQhNjRLym77-sp2kAx", metadata.playlist_url)

    def test_schedule_parser_collects_code_and_readings(self):
        parser = _ScheduleParser()
        parser.feed("""
        <ul>
          <li class="table-row">
            <div class="col-1"># 1 01/13/2026</div>
            <div class="col-1">Lecture</div>
            <div class="col-2">Fundamentals Introduction &amp; Fundamentals [slides] [code]</div>
            <div class="col-3">
              <a href="/slides/intro.pdf">Slides</a>
              <a href="https://github.com/cmu-l3/anlp-spring2026-code/tree/main/01_intro">Code</a>
              <span>Main readings</span>
              <a href="https://example.org/paper.pdf">Paper A</a>
            </div>
          </li>
        </ul>
        """)
        self.assertEqual(len(parser.rows), 1)
        item = parse_schedule_row(parser.rows[0], 1)
        self.assertIsNotNone(item)
        self.assertEqual(item.title, "Introduction & Fundamentals")
        self.assertEqual(item.slides_url, "https://cmu-l3.github.io/slides/intro.pdf")
        self.assertIn("code", item.extra_urls)
        self.assertIn("main_readings:Paper A", item.extra_urls)

    def test_assignment_section_stops_at_its_closing_element(self):
        parser = _ScheduleParser()
        parser.feed("""
        <main>
          <section id="assignments">
            <div><a href="/assignment1">Assignment 1</a></div>
            <div><a href="/assignment2">Assignment 2</a></div>
          </section>
          <a href="/assignment99">Not an assignment section link</a>
        </main>
        """)
        self.assertEqual([a["text"] for a in parser.assignments], ["Assignment 1", "Assignment 2"])

    def test_assignment_parser_skips_unrecognized_links_and_deduplicates(self):
        items = parse_assignments([
            {"text": "Assignment 1", "href": "https://example.org/assignment1"},
            {"text": "Duplicate", "href": "https://example.org/assignment1"},
            {"text": "Not a numbered assignment", "href": "https://example.org/assignment-overview"},
            {"text": "Assignments 3 and 4", "href": "https://example.org/assignment3&4"},
        ])
        self.assertEqual([item.item_id for item in items], ["A1", "A3", "A4"])
        self.assertEqual(items[0].source_url, "https://example.org/assignment1")

    def test_extra_resource_ingestion_caches_downloaded_file(self):
        class Response:
            content = b"%PDF-test"
            headers = {"content-type": "application/pdf"}
            url = "https://example.org/reading.pdf"

            def raise_for_status(self):
                return None

        class Client:
            def get(self, *args, **kwargs):
                return Response()

        with tempfile.TemporaryDirectory() as directory:
            result = fetch_extra_resource(Client(), "main_reading:Paper A", "https://example.org/reading.pdf", Path(directory))
            self.assertIn("ok", result)
            cached = list((Path(directory) / "resources").rglob("*.pdf"))
            self.assertEqual(len(cached), 1)
            self.assertEqual(cached[0].read_bytes(), b"%PDF-test")

    def test_assignment_parser_accepts_hyphenated_number(self):
        items = parse_assignments([
            {"text": "Project", "href": "https://github.com/example/course/assignment-5"}
        ])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].item_id, "A5")


if __name__ == "__main__":
    unittest.main()
