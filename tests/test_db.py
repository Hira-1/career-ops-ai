"""
Tests for database schema, connection, and all query helpers.
Run: python -m pytest tests/test_db.py -v
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from database.db import (
    init_db,
    save_cv,
    get_cv,
    job_exists,
    insert_job,
    get_unscored_jobs,
    insert_scored_job,
    get_shortlisted_jobs,
    update_scored_job_status,
    save_company_brief,
    save_cover_letter,
    update_notes,
    get_company_brief_cached,
    get_missing_skills_frequency,
    get_stats,
)
from config import DB_PATH


class TestDatabase:
    """All DB tests run in isolation via the class-scoped fresh_db fixture."""

    @pytest.fixture(autouse=True)
    def fresh_db(self, tmp_path, monkeypatch):
        """Each test gets a clean isolated database."""
        test_db = tmp_path / "test_careerops.db"
        monkeypatch.setattr("database.db.DB_PATH", test_db)
        monkeypatch.setattr("config.DB_PATH", test_db)
        init_db()
        yield

    # ── DB Init ──────────────────────────────────────────────────────────

    def test_init_db_creates_tables(self):
        stats = get_stats()
        assert stats["total_jobs"] == 0
        assert stats["has_cv"] is False

    # ── CV Store ──────────────────────────────────────────────────────────

    def test_save_and_get_cv(self):
        parsed = {"skills": ["Python", "RPA"], "titles": ["Automation Engineer"], "years": 5}
        save_cv("raw cv text here", parsed)
        cv = get_cv()
        assert cv is not None
        assert cv["cv_text"] == "raw cv text here"
        assert cv["cv_parsed_json"]["skills"] == ["Python", "RPA"]

    def test_get_cv_returns_none_when_empty(self):
        assert get_cv() is None

    def test_save_cv_replaces_previous(self):
        save_cv("old cv", {"skills": ["Java"]})
        save_cv("new cv", {"skills": ["Python"]})
        cv = get_cv()
        assert cv["cv_text"] == "new cv"
        assert cv["cv_parsed_json"]["skills"] == ["Python"]

    # ── Jobs ──────────────────────────────────────────────────────────────

    def test_insert_and_exists(self):
        assert job_exists("https://example.com/job/1") is False
        insert_job(
            source="himalayas",
            title="Python Developer",
            company="Acme Corp",
            url="https://example.com/job/1",
            raw_jd_text="We need a Python developer...",
            salary="$80k",
            location="Remote",
            date_posted="2025-05-20",
        )
        assert job_exists("https://example.com/job/1") is True

    def test_duplicate_url_raises(self):
        insert_job("himalayas", "Dev", "Corp", "https://dupe.com/1", "jd text")
        with pytest.raises(Exception):
            insert_job("jobicy", "Dev2", "Corp2", "https://dupe.com/1", "other jd")

    def test_get_unscored_jobs(self):
        job_id = insert_job("jobicy", "QA Engineer", "TestCo", "https://testco.com/1", "jd here")
        unscored = get_unscored_jobs()
        assert len(unscored) == 1
        assert unscored[0]["id"] == job_id

    # ── Scored Jobs ───────────────────────────────────────────────────────

    def test_insert_scored_job(self):
        job_id = insert_job("himalayas", "RPA Dev", "BotCo", "https://botco.com/1", "automate things")
        scored_id = insert_scored_job(
            job_id=job_id,
            fit_score=82,
            matched_skills=["Python", "Playwright"],
            missing_skills=["AWS"],
            reasoning="Strong match on automation skills.",
        )
        assert scored_id is not None
        shortlist = get_shortlisted_jobs(threshold=65)
        assert len(shortlist) == 1
        assert shortlist[0]["fit_score"] == 82
        assert shortlist[0]["matched_skills"] == ["Python", "Playwright"]
        assert shortlist[0]["missing_skills"] == ["AWS"]

    def test_below_threshold_not_in_shortlist(self):
        job_id = insert_job("remotive", "Junior Dev", "SmallCo", "https://smallco.com/1", "basic tasks")
        insert_scored_job(job_id, 50, ["SQL"], ["Python", "AWS"], "Low match.")
        assert get_shortlisted_jobs(threshold=65) == []

    def test_update_status(self):
        job_id = insert_job("weworkremotely", "SRE", "CloudCo", "https://cloudco.com/1", "infra stuff")
        scored_id = insert_scored_job(job_id, 75, ["Linux"], ["Kubernetes"], "Decent match.")
        update_scored_job_status(scored_id, "Applied", "2025-05-26")
        shortlist = get_shortlisted_jobs(65)
        assert shortlist[0]["status"] == "Applied"
        assert shortlist[0]["date_applied"] == "2025-05-26"

    def test_save_company_brief(self):
        job_id = insert_job("himalayas", "ML Eng", "AIStartup", "https://aistartup.com/1", "ml work")
        scored_id = insert_scored_job(job_id, 78, ["Python"], ["PyTorch"], "Good fit.")
        brief = {"what_they_build": "AI tools", "team_size": "50-100", "funding": "Series A"}
        save_company_brief(scored_id, brief)
        shortlist = get_shortlisted_jobs(65)
        assert shortlist[0]["company_brief"]["funding"] == "Series A"

    def test_save_cover_letter(self):
        job_id = insert_job("remoteco", "Writer", "ContentCo", "https://contentco.com/1", "write stuff")
        scored_id = insert_scored_job(job_id, 70, ["Writing"], [], "Good match.")
        save_cover_letter(scored_id, "Dear Hiring Manager, I am excited...")
        shortlist = get_shortlisted_jobs(65)
        assert "Dear Hiring Manager" in shortlist[0]["cover_letter"]

    def test_update_notes(self):
        job_id = insert_job("jobicy", "PM", "ProdCo", "https://prodco.com/1", "manage products")
        scored_id = insert_scored_job(job_id, 68, ["Agile"], ["JIRA"], "Moderate fit.")
        update_notes(scored_id, "Reached out to recruiter on LinkedIn.")
        shortlist = get_shortlisted_jobs(65)
        assert "LinkedIn" in shortlist[0]["notes"]

    # ── Company Brief Cache ───────────────────────────────────────────────

    def test_company_brief_cache_hit(self):
        job_id = insert_job("himalayas", "Eng", "CacheCorp", "https://cachecorp.com/1", "jd")
        scored_id = insert_scored_job(job_id, 72, ["Python"], [], "Match.")
        save_company_brief(scored_id, {"what_they_build": "Caching software"})
        cached = get_company_brief_cached("CacheCorp")
        assert cached["what_they_build"] == "Caching software"

    def test_company_brief_cache_miss(self):
        assert get_company_brief_cached("UnknownCompany") is None

    def test_company_brief_cache_case_insensitive(self):
        job_id = insert_job("remotive", "Dev", "MixedCase Inc", "https://mc.com/1", "jd")
        scored_id = insert_scored_job(job_id, 73, [], [], "Fine.")
        save_company_brief(scored_id, {"what_they_build": "Mixed case testing"})
        assert get_company_brief_cached("mixedcase inc") is not None

    # ── Gap Report ────────────────────────────────────────────────────────

    def test_missing_skills_frequency(self):
        for i, (missing, score) in enumerate([
            (["AWS", "Docker"], 70),
            (["AWS", "Kubernetes"], 75),
            (["AWS", "Docker", "Terraform"], 80),
        ]):
            jid = insert_job("himalayas", f"Job {i}", "Co", f"https://co.com/{i}", "jd")
            insert_scored_job(jid, score, ["Python"], missing, "Match.")
        freq = get_missing_skills_frequency(threshold=65)
        skill_map = {f["skill"]: f["count"] for f in freq}
        assert skill_map["aws"] == 3
        assert skill_map["docker"] == 2
        assert skill_map.get("kubernetes") == 1

    # ── Stats ─────────────────────────────────────────────────────────────

    def test_stats(self):
        save_cv("cv text", {"skills": ["Python"]})
        jid = insert_job("himalayas", "Dev", "Co", "https://co.com/99", "jd")
        insert_scored_job(jid, 77, ["Python"], [], "Good.")
        stats = get_stats()
        assert stats["total_jobs"] == 1
        assert stats["total_scored"] == 1
        assert stats["has_cv"] is True
