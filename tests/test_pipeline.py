"""
Tests for pipeline/runner.py

Unit tests: SourceResult / PipelineSummary dataclasses
Integration test: full scrape → persist → score run (real network + OpenAI)
"""

import pytest
from dataclasses import dataclass


# ── Unit tests ─────────────────────────────────────────────────────────────

class TestSourceResult:
    def test_defaults(self):
        from pipeline.runner import SourceResult
        r = SourceResult(name="TestSource")
        assert r.fetched == 0
        assert r.saved == 0
        assert r.skipped == 0
        assert r.error == ""

    def test_fields(self):
        from pipeline.runner import SourceResult
        r = SourceResult(name="Remotive", fetched=10, saved=3, skipped=7)
        assert r.fetched == 10
        assert r.saved == 3
        assert r.skipped == 7


class TestPipelineSummary:
    def test_defaults(self):
        from pipeline.runner import PipelineSummary
        s = PipelineSummary()
        assert s.total_fetched == 0
        assert s.total_saved == 0
        assert s.total_scored == 0
        assert s.sources == []
        assert s.errors == []


class TestPipelineRunnerInit:
    def test_default_init(self):
        from pipeline.runner import PipelineRunner
        r = PipelineRunner()
        assert r.score_limit == 0
        assert r.skip_scoring is False

    def test_custom_init(self):
        from pipeline.runner import PipelineRunner
        r = PipelineRunner(score_limit=5, skip_scoring=True)
        assert r.score_limit == 5
        assert r.skip_scoring is True


# ── Integration test ────────────────────────────────────────────────────────

@pytest.mark.integration
class TestPipelineRunnerIntegration:
    def test_scrape_and_persist_only(self):
        """
        Runs all scrapers and persists new jobs to DB.
        Scoring skipped to avoid API cost — covered by test_scoring_agent.py.
        Verifies new jobs are in the DB after the run.
        """
        import os
        import config  # triggers load_dotenv
        from database.db import init_db, get_all_jobs
        from pipeline.runner import PipelineRunner

        init_db()
        jobs_before = len(get_all_jobs())

        runner = PipelineRunner(skip_scoring=True)
        summary = runner.run()
        runner.report(summary)

        jobs_after = len(get_all_jobs())

        assert summary.total_fetched >= 0
        assert summary.total_saved >= 0
        assert summary.total_saved == jobs_after - jobs_before
        assert len(summary.sources) == 7  # all 7 scrapers attempted

        print(f"\n  Jobs before: {jobs_before}, after: {jobs_after}")
        print(f"  New jobs saved: {summary.total_saved}")

    @pytest.mark.skipif(True, reason="Run manually to avoid OpenAI cost — use test_scoring_agent.py instead")
    def test_full_pipeline_with_scoring(self):
        """Full pipeline including scoring. Skip by default to control API cost."""
        import config
        from pipeline.runner import PipelineRunner

        runner = PipelineRunner(score_limit=3)
        summary = runner.run()
        runner.report(summary)

        assert summary.total_scored > 0
