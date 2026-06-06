"""
Tests for agents/gap_report_agent.py and agents/cover_letter_agent.py

Unit tests (no API):
  - GapReportAgent._aggregate returns expected structure
  - GapReportAgent returns cached report when available
  - CoverLetterAgent returns existing letter without calling API
  - CoverLetterAgent returns None when no CV in DB

Integration tests (real OpenAI):
  - Generate gap report from scored DB data
  - Generate cover letter for a shortlisted job
"""

import json
import os
import pytest
import config  # triggers load_dotenv() so os.getenv("OPENAI_API_KEY") works
from unittest.mock import MagicMock, patch


# ── Gap Report Unit Tests ──────────────────────────────────────────────────

class TestGapReportAggregation:
    def test_aggregate_counts_skills(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.gap_report_agent.OPENAI_API_KEY", "sk-fake")
        fake_jobs = [
            {"fit_score": 75, "matched_skills": ["Python", "RPA"], "missing_skills": ["UiPath"], "title": "RPA Dev"},
            {"fit_score": 68, "matched_skills": ["Python"], "missing_skills": ["UiPath", "Power Automate"], "title": "Automation Eng"},
            {"fit_score": 50, "matched_skills": ["SQL"], "missing_skills": ["Power Automate"], "title": "RPA Dev"},
        ]
        with patch("agents.gap_report_agent.get_all_scored_jobs", return_value=fake_jobs), \
             patch("agents.gap_report_agent.OpenAI"):
            from agents.gap_report_agent import GapReportAgent
            agent = GapReportAgent()
            agg = agent._aggregate()

        assert agg["total_jobs_scored"] == 3
        assert agg["shortlisted"] == 2  # 75 and 68 >= 65
        assert agg["avg_fit_score"] == round((75 + 68 + 50) / 3, 1)
        # UiPath appears 2x, Power Automate 2x
        missing_dict = dict(agg["top_missing_skills"])
        assert missing_dict.get("uipath") == 2
        assert missing_dict.get("power automate") == 2

    def test_aggregate_empty_returns_empty(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.gap_report_agent.OPENAI_API_KEY", "sk-fake")
        with patch("agents.gap_report_agent.get_all_scored_jobs", return_value=[]), \
             patch("agents.gap_report_agent.OpenAI"):
            from agents.gap_report_agent import GapReportAgent
            agent = GapReportAgent()
            agg = agent._aggregate()
        assert agg == {}

    def test_run_returns_cached_report(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.gap_report_agent.OPENAI_API_KEY", "sk-fake")
        cached = {"market_demand": ["Python"], "stats": {"total_scored": 5}}
        with patch("agents.gap_report_agent.get_latest_gap_report", return_value=cached), \
             patch("agents.gap_report_agent.OpenAI"):
            from agents.gap_report_agent import GapReportAgent
            agent = GapReportAgent()
            result = agent.run(force=False)
        assert result == cached


# ── Cover Letter Unit Tests ────────────────────────────────────────────────

class TestCoverLetterAgent:
    def test_returns_existing_letter_without_api_call(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.cover_letter_agent.OPENAI_API_KEY", "sk-fake")
        fake_job = {
            "scored_id": 1, "title": "RPA Dev", "company": "Acme",
            "cover_letter": "Dear... existing letter", "raw_jd_text": "some jd",
            "location": "Remote", "company_brief": None,
        }
        with patch("agents.cover_letter_agent.get_shortlisted_jobs", return_value=[fake_job]), \
             patch("agents.cover_letter_agent.OpenAI") as MockOpenAI:
            from agents.cover_letter_agent import CoverLetterAgent
            agent = CoverLetterAgent()
            result = agent.generate(scored_id=1)

        assert result == "Dear... existing letter"
        MockOpenAI.return_value.chat.completions.create.assert_not_called()

    def test_returns_none_when_no_cv(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.cover_letter_agent.OPENAI_API_KEY", "sk-fake")
        fake_job = {
            "scored_id": 2, "title": "Dev", "company": "X",
            "cover_letter": None, "raw_jd_text": "jd text",
            "location": "Remote", "company_brief": None,
        }
        with patch("agents.cover_letter_agent.get_shortlisted_jobs", return_value=[fake_job]), \
             patch("agents.cover_letter_agent.get_cv", return_value=None), \
             patch("agents.cover_letter_agent.OpenAI"):
            from agents.cover_letter_agent import CoverLetterAgent
            agent = CoverLetterAgent()
            result = agent.generate(scored_id=2)
        assert result is None

    def test_returns_none_for_unknown_scored_id(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.cover_letter_agent.OPENAI_API_KEY", "sk-fake")
        with patch("agents.cover_letter_agent.get_shortlisted_jobs", return_value=[]), \
             patch("agents.cover_letter_agent.OpenAI"):
            from agents.cover_letter_agent import CoverLetterAgent
            agent = CoverLetterAgent()
            result = agent.generate(scored_id=9999)
        assert result is None


# ── Integration Tests ──────────────────────────────────────────────────────

@pytest.mark.integration
class TestGapReportIntegration:
    def test_generate_gap_report(self):
        """Generates a fresh gap report from real scored DB data."""
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set")

        from database.db import init_db, get_all_scored_jobs
        init_db()
        if not get_all_scored_jobs():
            pytest.skip("No scored jobs in DB — run pipeline first")

        from agents.gap_report_agent import GapReportAgent
        agent = GapReportAgent()
        report = agent.run(force=True)

        assert report is not None, "Report should be generated"
        assert "market_demand" in report
        assert "top_gaps" in report
        assert "upskill_recs" in report
        assert isinstance(report["market_demand"], list)
        assert len(report["top_gaps"]) > 0

        print("\n")
        agent.print_report(report)


@pytest.mark.integration
class TestCoverLetterIntegration:
    def test_generate_cover_letter(self):
        """Generates a cover letter for the top-scored shortlisted job."""
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set")

        from database.db import init_db, get_shortlisted_jobs, get_cv
        init_db()

        if not get_cv():
            pytest.skip("No CV in DB — upload CV first")

        jobs = get_shortlisted_jobs(65)
        if not jobs:
            pytest.skip("No shortlisted jobs in DB")

        # Pick first job that doesn't already have a letter
        target = next((j for j in jobs if not j.get("cover_letter")), jobs[0])
        scored_id = target["scored_id"]

        from agents.cover_letter_agent import CoverLetterAgent
        agent = CoverLetterAgent()
        letter = agent.generate(scored_id=scored_id, save=True)

        assert letter is not None, "Cover letter should be generated"
        assert len(letter.split()) >= 200, "Letter should be at least 200 words"

        print(f"\n  Job: {target['title']} @ {target['company']}")
        print(f"\n{'─' * 60}")
        print(letter)
        print(f"{'─' * 60}")
        print(f"\n  Word count: {len(letter.split())}")
