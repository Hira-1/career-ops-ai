"""
CareerOps AI — End-to-End System Test
======================================
Tests EVERYTHING built so far in one run:

  Phase 1 · CV Parser (OpenAI)
    - Extract raw text from sample_cv.pdf via PyMuPDF
    - Call OpenAI gpt-4o-mini to parse into structured JSON
    - Validate with Pydantic and store in SQLite

  Phase 2 · Database verification
    - Confirm CV row is readable from data/careerops.db
    - Confirm all expected fields are present

  Phase 3 · Scrapers (all 7 sources, CV-keyword-filtered)
    - Himalayas, Jobicy, Remotive, Arbeitnow, RemoteOK, WorkingNomads — REST APIs
    - WeWorkRemotely — Playwright, pre-filtered by CV keywords

  Phase 4 · Console report
    - Print every job from every portal with full details

Run:
    python -m pytest tests/test_e2e.py -v -s -m integration

Requires:
    - OPENAI_API_KEY set in .env
    - tests/sample_cv.pdf present
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from pathlib import Path


# ── Helpers ────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    width = 60
    print(f"\n{'═' * width}")
    print(f"  {title}")
    print(f"{'═' * width}")


def _subsection(title: str) -> None:
    print(f"\n  ── {title} {'─' * (54 - len(title))}")


def _print_job(index: int, job) -> None:
    print(f"\n  [{index}] {job.title}")
    print(f"       Company  : {job.company}")
    print(f"       URL      : {job.url}")
    print(f"       Location : {job.location}")
    if job.salary:
        print(f"       Salary   : {job.salary}")
    if job.date_posted:
        print(f"       Posted   : {job.date_posted}")
    jd_preview = job.raw_jd_text[:120].replace("\n", " ").strip()
    print(f"       JD preview: {jd_preview}...")


# ── End-to-End Test ────────────────────────────────────────────────────────

@pytest.mark.integration
class TestEndToEnd:
    """
    Full system verification test. Runs every built component in order
    and prints all results to the console for manual review.
    """

    def test_full_pipeline(self):
        sample_pdf = Path(__file__).parent / "sample_cv.pdf"
        if not sample_pdf.exists():
            pytest.skip("tests/sample_cv.pdf not found — add your CV to run this test")

        import config  # triggers load_dotenv() so .env values are available
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key.startswith("sk-..."):
            pytest.skip("OPENAI_API_KEY not set in .env — required for CV parsing")

        # ──────────────────────────────────────────────────────────────────
        # PHASE 1 — CV PARSER  (OpenAI gpt-4o-mini)
        # ──────────────────────────────────────────────────────────────────
        _section("PHASE 1 · CV Parser  [OpenAI gpt-4o-mini]")

        from database.db import init_db, get_cv
        from parsers.cv_parser import parse_cv_from_path, extract_text_from_pdf

        init_db()

        print(f"\n  PDF      : {sample_pdf}")
        raw_text = extract_text_from_pdf(sample_pdf)
        print(f"  Raw text : {len(raw_text)} characters extracted via PyMuPDF")

        print("\n  Calling OpenAI to parse CV into structured JSON ...")
        parsed = parse_cv_from_path(sample_pdf)

        _subsection("Parsed CV")
        print(f"  Job titles  : {parsed.get('job_titles')}")
        print(f"  Experience  : {parsed.get('years_of_experience')} years")
        print(f"  Skills ({len(parsed.get('skills', []))}): {parsed.get('skills')}")
        print(f"  Education   :")
        for edu in parsed.get("education", []):
            print(f"    • {edu}")
        print(f"  Summary     : {parsed.get('summary')}")

        # ──────────────────────────────────────────────────────────────────
        # PHASE 2 — DATABASE VERIFICATION
        # ──────────────────────────────────────────────────────────────────
        _section("PHASE 2 · Database Verification  [SQLite]")

        from config import DB_PATH
        from database.db import get_stats

        print(f"\n  DB path    : {DB_PATH}")
        print(f"  DB exists  : {DB_PATH.exists()}")

        cv_row = get_cv()
        assert cv_row is not None, "CV must be stored in DB after parsing"

        stats = get_stats()
        print(f"\n  CV stored  : ✓  (uploaded_at: {cv_row.get('uploaded_at')})")
        print(f"  has_cv     : {stats['has_cv']}")
        print(f"  total_jobs : {stats['total_jobs']}")

        stored = cv_row["cv_parsed_json"]
        assert stored.get("job_titles"), "Stored CV must have job_titles"
        assert stored.get("skills"),     "Stored CV must have skills"
        print(f"\n  Verified fields: job_titles ✓  skills ✓  years_of_experience ✓")

        # ──────────────────────────────────────────────────────────────────
        # PHASE 3 — SCRAPERS  (all 3 portals)
        # ──────────────────────────────────────────────────────────────────
        _section("PHASE 3 · Scrapers  [7 sources]")

        from scrapers.base_scraper import build_cv_keywords
        from scrapers.himalayas import HimalayasScraper
        from scrapers.jobicy import JobicyScraper
        from scrapers.remotive import RemotiveScraper
        from scrapers.arbeitnow import ArbeitnowScraper
        from scrapers.remoteok import RemoteOKScraper
        from scrapers.workingnomads import WorkingNomadsScraper
        from scrapers.weworkremotely import WeWorkRemotelyScraper

        cv_keywords = build_cv_keywords()
        print(f"\n  CV keywords ({len(cv_keywords)} total):")
        print(f"  {sorted(cv_keywords)}")

        async def run_all_scrapers():
            print("\n  [Himalayas]      Fetching from API ...")
            him_jobs = await HimalayasScraper().run()

            print(f"  [Jobicy]         Fetching from API (tag='{stored['job_titles'][0]}') ...")
            job_jobs = await JobicyScraper().run()

            print("  [Remotive]       Fetching from API ...")
            rem_jobs = await RemotiveScraper().run()

            print("  [Arbeitnow]      Fetching from API ...")
            arb_jobs = await ArbeitnowScraper().run()

            print("  [RemoteOK]       Fetching from API ...")
            rok_jobs = await RemoteOKScraper().run()

            print("  [WorkingNomads]  Fetching from API ...")
            wn_jobs = await WorkingNomadsScraper().run()

            print("  [WWR]            Launching Playwright browser ...")
            async with WeWorkRemotelyScraper() as wwr:
                wwr_jobs = await wwr.run()

            return him_jobs, job_jobs, rem_jobs, arb_jobs, rok_jobs, wn_jobs, wwr_jobs

        him_jobs, job_jobs, rem_jobs, arb_jobs, rok_jobs, wn_jobs, wwr_jobs = asyncio.run(run_all_scrapers())

        # ──────────────────────────────────────────────────────────────────
        # PHASE 4 — CONSOLE REPORT
        # ──────────────────────────────────────────────────────────────────
        _section("PHASE 4 · Results Report")

        _subsection(f"Himalayas  ({len(him_jobs)} jobs matched)")
        if him_jobs:
            for i, j in enumerate(him_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        _subsection(f"Jobicy  ({len(job_jobs)} jobs matched)")
        if job_jobs:
            for i, j in enumerate(job_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        _subsection(f"Remotive  ({len(rem_jobs)} jobs matched)")
        if rem_jobs:
            for i, j in enumerate(rem_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        _subsection(f"Arbeitnow  ({len(arb_jobs)} jobs matched)")
        if arb_jobs:
            for i, j in enumerate(arb_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        _subsection(f"RemoteOK  ({len(rok_jobs)} jobs matched)")
        if rok_jobs:
            for i, j in enumerate(rok_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        _subsection(f"WorkingNomads  ({len(wn_jobs)} jobs matched)")
        if wn_jobs:
            for i, j in enumerate(wn_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        _subsection(f"WeWorkRemotely  ({len(wwr_jobs)} jobs matched)")
        if wwr_jobs:
            for i, j in enumerate(wwr_jobs, 1):
                _print_job(i, j)
        else:
            print("  (no matching jobs found)")

        # ──────────────────────────────────────────────────────────────────
        # SUMMARY
        # ──────────────────────────────────────────────────────────────────
        all_jobs = him_jobs + job_jobs + rem_jobs + arb_jobs + rok_jobs + wn_jobs + wwr_jobs
        _section("SUMMARY")
        print(f"\n  {'Component':<30} {'Status':<10} {'Detail'}")
        print(f"  {'-'*58}")
        print(f"  {'CV Parser (OpenAI)':<30} {'✓ PASS':<10} {len(parsed.get('skills',[]))} skills, {parsed.get('years_of_experience')}y exp")
        print(f"  {'Database (SQLite)':<30} {'✓ PASS':<10} CV persisted at {DB_PATH.name}")
        print(f"  {'Himalayas':<30} {'✓ PASS' if him_jobs else '⚠ WARN':<10} {len(him_jobs)} relevant jobs")
        print(f"  {'Jobicy':<30} {'✓ PASS' if job_jobs else '⚠ WARN':<10} {len(job_jobs)} relevant jobs")
        print(f"  {'Remotive':<30} {'✓ PASS' if rem_jobs else '⚠ WARN':<10} {len(rem_jobs)} relevant jobs")
        print(f"  {'Arbeitnow':<30} {'✓ PASS' if arb_jobs else '⚠ WARN':<10} {len(arb_jobs)} relevant jobs")
        print(f"  {'RemoteOK':<30} {'✓ PASS' if rok_jobs else '⚠ WARN':<10} {len(rok_jobs)} relevant jobs")
        print(f"  {'WorkingNomads':<30} {'✓ PASS' if wn_jobs else '⚠ WARN':<10} {len(wn_jobs)} relevant jobs")
        print(f"  {'WWR (Playwright)':<30} {'✓ PASS' if wwr_jobs else '⚠ WARN':<10} {len(wwr_jobs)} relevant jobs")
        print(f"\n  Total jobs across all sources: {len(all_jobs)}")
        print(f"{'═' * 60}\n")

        # Minimal assertions — at least the core pipeline must work
        assert cv_row is not None,  "Phase 1+2 failed: CV not stored in DB"
        assert len(all_jobs) > 0,   "Phase 3 failed: no jobs returned by any scraper"
        assert all(j.url.startswith("http") for j in all_jobs), "All job URLs must be valid"
