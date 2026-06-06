"""
Tests for CV parser — PDF extraction and Pydantic schema validation.

Tests are split into two groups:
  1. Unit tests (no API, no PDF needed) — test Pydantic models + text extraction logic
  2. Integration test (requires OPENAI_API_KEY + a real PDF) — skipped if key missing

Run: python -m pytest tests/test_cv_parser.py -v
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import pytest
from database.db import init_db, get_cv
from models.schemas import ParsedCV


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    test_db = tmp_path / "test_careerops.db"
    monkeypatch.setattr("database.db.DB_PATH", test_db)
    monkeypatch.setattr("config.DB_PATH", test_db)
    init_db()


SAMPLE_PARSED = {
    "skills": ["Python", "Playwright", "RPA", "Selenium", "SQL", "Docker"],
    "job_titles": ["Automation Engineer", "QA Engineer"],
    "years_of_experience": 5,
    "education": ["BSc Computer Science, University of Lahore"],
    "summary": "Senior automation engineer with 5 years of experience in RPA and test automation.",
}


# ── Pydantic Schema Tests (no API, no PDF) ─────────────────────────────────

class TestParsedCVSchema:
    def test_valid_input(self):
        cv = ParsedCV(**SAMPLE_PARSED)
        assert cv.fit_score if hasattr(cv, "fit_score") else True
        assert cv.skills == ["Python", "Playwright", "RPA", "Selenium", "SQL", "Docker"]
        assert cv.years_of_experience == 5

    def test_empty_skills_defaults_to_empty_list(self):
        cv = ParsedCV(skills=None, job_titles=[], years_of_experience=3,
                      education=[], summary="Test")
        assert cv.skills == []

    def test_years_clamps_negative(self):
        cv = ParsedCV(**{**SAMPLE_PARSED, "years_of_experience": -2})
        assert cv.years_of_experience == 0

    def test_years_handles_string(self):
        cv = ParsedCV(**{**SAMPLE_PARSED, "years_of_experience": "7"})
        assert cv.years_of_experience == 7

    def test_years_handles_bad_string(self):
        cv = ParsedCV(**{**SAMPLE_PARSED, "years_of_experience": "unknown"})
        assert cv.years_of_experience == 0

    def test_skills_string_coerced_to_list(self):
        cv = ParsedCV(**{**SAMPLE_PARSED, "skills": "Python"})
        assert cv.skills == ["Python"]

    def test_model_dump_roundtrip(self):
        cv = ParsedCV(**SAMPLE_PARSED)
        dumped = cv.model_dump()
        cv2 = ParsedCV(**dumped)
        assert cv2.skills == cv.skills


# ── CV Parser Unit Tests (mocked OpenAI) ──────────────────────────────────

class TestCVParserUnit:
    def test_parse_and_store_saves_to_db(self, monkeypatch):
        """Mocking OpenAI — verifies the parse+store flow without API call."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps(SAMPLE_PARSED)

        with patch("parsers.cv_parser._get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_client_fn.return_value = mock_client

            from parsers.cv_parser import _parse_and_store
            result = _parse_and_store("Hira Naz\nPython Playwright RPA\n5 years experience")

        assert result["skills"] == SAMPLE_PARSED["skills"]
        assert result["years_of_experience"] == 5

        stored = get_cv()
        assert stored is not None
        assert stored["cv_parsed_json"]["skills"] == SAMPLE_PARSED["skills"]

    def test_get_cv_skills_set_returns_lowercase(self, monkeypatch):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps(SAMPLE_PARSED)

        with patch("parsers.cv_parser._get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_client_fn.return_value = mock_client

            from parsers.cv_parser import _parse_and_store, get_cv_skills_set
            _parse_and_store("some cv text")
            skills = get_cv_skills_set()

        assert "python" in skills
        assert "playwright" in skills
        assert all(s == s.lower() for s in skills)

    def test_get_parsed_cv_returns_none_when_empty(self):
        from parsers.cv_parser import get_parsed_cv
        assert get_parsed_cv() is None

    def test_extract_text_raises_on_missing_file(self):
        from parsers.cv_parser import extract_text_from_pdf
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf("/nonexistent/path/cv.pdf")

    def test_extract_text_raises_on_wrong_extension(self, tmp_path):
        from parsers.cv_parser import extract_text_from_pdf
        docx_file = tmp_path / "cv.docx"
        docx_file.write_bytes(b"fake content")
        with pytest.raises(ValueError, match="Only PDF files"):
            extract_text_from_pdf(docx_file)


# ── PDF Text Cleaning Tests (no API, no PDF) ───────────────────────────────

class TestCleanPdfText:
    def setup_method(self):
        from parsers.cv_parser import _clean_pdf_text
        self.clean = _clean_pdf_text

    def test_removes_decorative_lines(self):
        raw = "Name: John\n-------------------\nSkills: Python"
        result = self.clean(raw)
        assert "---" not in result
        assert "Python" in result
        assert "John" in result

    def test_collapses_excessive_blank_lines(self):
        raw = "Section A\n\n\n\n\nSection B"
        result = self.clean(raw)
        # 5 blank lines should be collapsed to max 2 blank lines (= 3 newlines)
        # so no 4-newline sequence should exist
        assert "\n\n\n\n" not in result
        assert "Section A" in result
        assert "Section B" in result

    def test_preserves_all_real_content(self):
        raw = "Python Developer\n5 years experience\nAWS Docker Kubernetes\nBSc Computer Science"
        result = self.clean(raw)
        for word in ["Python", "Developer", "5", "years", "AWS", "Docker", "Kubernetes", "BSc"]:
            assert word in result

    def test_normalizes_unicode_whitespace(self):
        raw = "Python\u00a0Developer\u2003Skills"
        result = self.clean(raw)
        assert "\u00a0" not in result
        assert "\u2003" not in result
        assert "Python" in result

    def test_strips_trailing_whitespace_per_line(self):
        raw = "Python   \nDeveloper   \nSkills   "
        result = self.clean(raw)
        for line in result.split("\n"):
            assert line == line.rstrip()


# ── Integration Test (requires real API key + PDF) ─────────────────────────

@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Skipped: OPENAI_API_KEY not set",
)
class TestCVParserIntegration:
    def test_parse_real_pdf(self):
        """
        To run this test:
        1. Set OPENAI_API_KEY in your .env
        2. Place a real CV PDF at tests/sample_cv.pdf
        3. Run: python -m pytest tests/test_cv_parser.py::TestCVParserIntegration -v
        """
        sample_pdf = Path(__file__).parent / "sample_cv.pdf"
        if not sample_pdf.exists():
            pytest.skip("tests/sample_cv.pdf not found — add your CV to run integration test")

        from database.db import init_db, get_cv
        from parsers.cv_parser import parse_cv_from_path
        init_db()

        result = parse_cv_from_path(sample_pdf)

        assert isinstance(result["skills"], list)
        assert len(result["skills"]) > 0
        assert isinstance(result["years_of_experience"], int)
        assert result["years_of_experience"] >= 0

        # Verify it was persisted to the real DB
        stored = get_cv()
        assert stored is not None, "CV was not stored in DB after parsing"
        assert stored["cv_parsed_json"]["job_titles"] == result["job_titles"]
        print(f"\nParsed CV: {json.dumps(result, indent=2)}")
        print(f"Stored in DB: job_titles={stored['cv_parsed_json']['job_titles']}")
