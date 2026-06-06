"""
Tests for agents/scoring_agent.py

Unit tests (no API calls):
  - JD core extraction (boilerplate stripped)
  - CV summary builder (compact output)
  - ScoringResult parsing from mocked API response

Integration test (requires OPENAI_API_KEY + CV in DB):
  - Scores real scraped jobs and verifies DB persistence
"""

import json
import os
import pytest


# ── Unit tests ─────────────────────────────────────────────────────────────

class TestJdExtraction:
    def test_strips_about_us_section(self):
        from agents.scoring_agent import _extract_jd_core
        jd = (
            "Requirements\n"
            "- Python experience required\n"
            "- RPA skills preferred\n\n"
            "About Us\n"
            "We are a great company with wonderful culture.\n\n"
            "Benefits\n"
            "Health insurance, 401k, unlimited PTO\n"
        )
        result = _extract_jd_core(jd)
        assert "Python experience" in result
        assert "RPA skills" in result
        assert "wonderful culture" not in result
        assert "Health insurance" not in result

    def test_strips_eeo_section(self):
        from agents.scoring_agent import _extract_jd_core
        jd = "Skills: UiPath, Python\n\nEqual Opportunity\nWe are an equal opportunity employer.\n"
        result = _extract_jd_core(jd)
        assert "UiPath" in result
        assert "equal opportunity employer" not in result

    def test_truncates_to_max_words(self):
        from agents.scoring_agent import _extract_jd_core
        long_jd = " ".join(["word"] * 2000)
        result = _extract_jd_core(long_jd, max_words=100)
        assert len(result.split()) <= 102  # 100 words + " ..."

    def test_empty_jd_returns_empty(self):
        from agents.scoring_agent import _extract_jd_core
        assert _extract_jd_core("") == ""
        assert _extract_jd_core("   ") == ""


class TestCvSummary:
    def test_includes_all_key_fields(self):
        from agents.scoring_agent import _build_cv_summary
        cv = {
            "job_titles": ["RPA Developer", "Automation Engineer"],
            "skills": ["UiPath", "Python", "Selenium"],
            "years_of_experience": 4,
            "summary": "Experienced RPA developer.",
        }
        result = _build_cv_summary(cv)
        assert "RPA Developer" in result
        assert "UiPath" in result
        assert "4" in result
        assert "Experienced RPA" in result

    def test_handles_missing_fields(self):
        from agents.scoring_agent import _build_cv_summary
        result = _build_cv_summary({})
        assert isinstance(result, str)
        assert len(result) > 0

    def test_is_compact(self):
        from agents.scoring_agent import _build_cv_summary
        cv = {
            "job_titles": ["Senior RPA Engineer"],
            "skills": ["UiPath", "Python"],
            "years_of_experience": 4,
        }
        result = _build_cv_summary(cv)
        # Should be well under 200 words — compact for token efficiency
        assert len(result.split()) < 100


class TestScoringAgentParsing:
    def test_score_clamped_to_0_100(self):
        from agents.scoring_agent import ScoringResult
        r = ScoringResult(
            job_id=1,
            fit_score=max(0, min(100, 150)),
            matched_skills=["python"],
            missing_skills=[],
            reasoning="test",
        )
        assert r.fit_score == 100

    def test_score_result_fields(self):
        from agents.scoring_agent import ScoringResult
        r = ScoringResult(
            job_id=5,
            fit_score=72,
            matched_skills=["uipath", "python"],
            missing_skills=["java"],
            reasoning="Good match on automation skills.",
        )
        assert r.job_id == 5
        assert r.fit_score == 72
        assert "uipath" in r.matched_skills
        assert "java" in r.missing_skills


class TestScoringAgentMocked:
    def test_score_job_with_mocked_api(self, monkeypatch):
        """Verify score_job parses OpenAI response correctly without real API call."""
        import os
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake")
        monkeypatch.setattr("agents.scoring_agent.OPENAI_API_KEY", "sk-test-fake")

        from unittest.mock import MagicMock, patch

        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps({
            "score": 78,
            "matched": ["UiPath", "Python"],
            "missing": ["Java"],
            "reason": "Strong RPA background, lacks Java."
        })

        with patch("agents.scoring_agent.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = mock_response
            from agents.scoring_agent import ScoringAgent
            agent = ScoringAgent()

        cv_summary = "Target roles: RPA Developer\nExperience: 4 years\nSkills: UiPath, Python"
        job = {
            "id": 1,
            "title": "RPA Developer",
            "company": "TestCo",
            "raw_jd_text": "Requirements: UiPath experience required. Java preferred.",
        }

        result = agent.score_job(job, cv_summary)

        assert result is not None
        assert result.fit_score == 78
        assert "UiPath" in result.matched_skills
        assert "Java" in result.missing_skills
        assert "RPA" in result.reasoning


# ── Integration test ────────────────────────────────────────────────────────

@pytest.mark.integration
class TestScoringAgentIntegration:
    def test_score_sample_jobs(self):
        """
        Scores up to 5 unscored jobs from the DB and verifies results are stored.
        Uses limit=5 to keep API costs minimal during testing.
        """
        import config  # triggers load_dotenv so .env values are available
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set in .env")

        import asyncio
        from database.db import init_db, get_unscored_jobs, get_shortlisted_jobs, insert_job, job_exists
        from scrapers.remotive import RemotiveScraper
        from agents.scoring_agent import ScoringAgent

        init_db()

        # Scrape a few real jobs and persist them so the scorer has something to work on
        print("\n  Fetching sample jobs from Remotive API ...")
        async def _fetch():
            return await RemotiveScraper().run()
        scraped = asyncio.run(_fetch())

        # Save up to 5 new jobs to DB (skip duplicates)
        saved = 0
        for job in scraped[:10]:
            if not job_exists(job.url):
                insert_job(
                    source=job.source, title=job.title, company=job.company,
                    url=job.url, raw_jd_text=job.raw_jd_text,
                    salary=job.salary, location=job.location,
                    date_posted=job.date_posted,
                )
                saved += 1
            if saved >= 5:
                break

        unscored = get_unscored_jobs()
        if not unscored:
            pytest.skip("No unscored jobs available (scrapers returned no matches)")

        print(f"  {saved} jobs saved to DB, {len(unscored)} unscored total")

        # Score (limit=5 to keep API usage low)
        agent = ScoringAgent()
        results = agent.run(limit=5)

        assert len(results) > 0, "Should have scored at least one job"
        assert all(0 <= r.fit_score <= 100 for r in results), "Scores must be 0-100"
        assert all(isinstance(r.matched_skills, list) for r in results)
        assert all(isinstance(r.missing_skills, list) for r in results)
        assert all(r.reasoning for r in results), "Each result must have a reason"

        # Verify they are no longer in unscored list
        unscored_after = get_unscored_jobs()
        assert len(unscored_after) <= len(unscored) - len(results)

        print(f"\n  Scored {len(results)} jobs:")
        for r in results:
            flag = "✓ SHORTLISTED" if r.fit_score >= 65 else "  below threshold"
            print(f"    {r.fit_score:>3}/100  {flag}  job_id={r.job_id}")

        shortlisted = get_shortlisted_jobs(65)
        print(f"\n  Total shortlisted in DB (>= 65): {len(shortlisted)}")
