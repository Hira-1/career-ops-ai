"""
Tests for base scraper infrastructure, Himalayas, and Jobicy scrapers.

Run: python -m pytest tests/test_scrapers.py -v
Integration tests hit real APIs (free, no key needed) — mark with -m "not integration" to skip.
"""

import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from scrapers.base_scraper import RawJob, BaseScraper, BaseAPIScraper


# ── RawJob dataclass ───────────────────────────────────────────────────────

class TestRawJob:
    def test_required_fields(self):
        job = RawJob(
            source="himalayas",
            title="RPA Developer",
            company="BotCo",
            url="https://botco.com/jobs/1",
            raw_jd_text="Automate all the things.",
        )
        assert job.source == "himalayas"
        assert job.location == "Remote"
        assert job.salary == ""
        assert job.date_posted == ""

    def test_to_dict(self):
        job = RawJob(
            source="jobicy",
            title="Python Dev",
            company="PyShop",
            url="https://pyshop.com/1",
            raw_jd_text="Write Python.",
            salary="$80k",
            location="Remote",
            date_posted="2025-05-26",
        )
        d = job.to_dict()
        assert d["source"] == "jobicy"
        assert d["salary"] == "$80k"
        assert "raw_jd_text" in d

    def test_optional_defaults(self):
        job = RawJob("src", "Title", "Co", "https://co.com", "jd")
        assert job.salary == ""
        assert job.location == "Remote"
        assert job.date_posted == ""


# ── BaseScraper interface ──────────────────────────────────────────────────

class TestBaseScraperInterface:
    def test_subclass_must_implement_scrape(self):
        """BaseScraper is abstract — cannot instantiate without implementing scrape()."""
        with pytest.raises(TypeError):
            BaseScraper()

    def test_concrete_subclass_instantiates(self):
        class ConcreteScraper(BaseScraper):
            source_name = "test"
            base_url = "https://example.com"

            async def scrape(self):
                return []

        scraper = ConcreteScraper()
        assert scraper.source_name == "test"

    def test_clean_text_strips_whitespace(self):
        class ConcreteScraper(BaseScraper):
            source_name = "test"
            base_url = "https://example.com"
            async def scrape(self): return []

        s = ConcreteScraper()
        assert s.clean_text("  hello\n\tworld  ") == "hello world"
        assert s.clean_text("") == ""
        assert s.clean_text(None) == ""

    def test_today_returns_date_string(self):
        class ConcreteScraper(BaseScraper):
            source_name = "test"
            base_url = "https://example.com"
            async def scrape(self): return []

        s = ConcreteScraper()
        today = s.today()
        assert len(today) == 10
        assert today[4] == "-" and today[7] == "-"


# ── BaseAPIScraper interface ───────────────────────────────────────────────

class TestBaseAPIScraperInterface:
    def test_subclass_must_implement_scrape(self):
        with pytest.raises(TypeError):
            BaseAPIScraper()

    def test_concrete_subclass_instantiates(self):
        class ConcreteAPI(BaseAPIScraper):
            source_name = "test_api"
            api_url = "https://api.example.com/jobs"
            async def scrape(self): return []

        s = ConcreteAPI()
        assert s.source_name == "test_api"


# ── Himalayas scraper unit tests (mocked) ─────────────────────────────────

class TestHimalayasScraper:
    def _make_item(self, **overrides):
        base = {
            "title": "RPA Developer",
            "company": {"name": "BotCo"},
            "applicationLink": "https://himalayas.app/jobs/123",
            "description": "Automate business processes using UiPath.",
            "requirements": "3+ years RPA experience.",
            "salaryCurrencySymbol": "$",
            "salaryMin": 80000,
            "salaryMax": 110000,
            "locationRestrictions": ["Worldwide"],
            "createdAt": "2025-05-20T10:00:00Z",
        }
        base.update(overrides)
        return base

    def test_parse_valid_item(self):
        from scrapers.himalayas import HimalayasScraper
        s = HimalayasScraper()
        job = s._parse_item(self._make_item())
        assert job is not None
        assert job.title == "RPA Developer"
        assert job.company == "BotCo"
        assert job.source == "Himalayas"
        assert "$80000" in job.salary
        assert "2025-05-20" == job.date_posted

    def test_parse_missing_title_returns_none(self):
        from scrapers.himalayas import HimalayasScraper
        s = HimalayasScraper()
        assert s._parse_item(self._make_item(title="")) is None

    def test_parse_missing_url_returns_none(self):
        from scrapers.himalayas import HimalayasScraper
        s = HimalayasScraper()
        item = self._make_item()
        item.pop("applicationLink")
        assert s._parse_item(item) is None

    def test_parse_no_salary(self):
        from scrapers.himalayas import HimalayasScraper
        s = HimalayasScraper()
        item = self._make_item()
        item.pop("salaryCurrencySymbol", None)
        item.pop("salaryMin", None)
        job = s._parse_item(item)
        assert job is not None
        assert job.salary == ""

    def test_scrape_with_mocked_api(self):
        from scrapers.himalayas import HimalayasScraper
        from unittest.mock import patch
        s = HimalayasScraper()
        mock_response = {"jobs": [self._make_item(), self._make_item(
            title="QA Engineer",
            applicationLink="https://himalayas.app/jobs/456",
        )]}

        async def mock_fetch(url, params=None):
            if params and params.get("offset", 0) > 0:
                return {"jobs": []}
            return mock_response

        s.fetch_json = mock_fetch
        with patch("scrapers.himalayas.build_cv_keywords", return_value=set()):
            jobs = asyncio.run(s.scrape())
        assert len(jobs) == 2
        assert jobs[0].source == "Himalayas"


# ── Jobicy scraper unit tests (mocked) ────────────────────────────────────

class TestJobicyScraper:
    def _make_item(self, **overrides):
        base = {
            "id": "job-001",
            "jobTitle": "Automation Engineer",
            "companyName": "AutoCorp",
            "url": "https://jobicy.com/jobs/job-001",
            "jobDescription": "Build automation frameworks using Python and Selenium.",
            "jobExcerpt": "Great automation role.",
            "annualSalaryMin": "70000",
            "annualSalaryMax": "95000",
            "salaryCurrency": "USD",
            "jobGeo": "Worldwide",
            "pubDate": "2025-05-21 08:00:00",
        }
        base.update(overrides)
        return base

    def test_parse_valid_item(self):
        from scrapers.jobicy import JobicyScraper
        s = JobicyScraper()
        job = s._parse_item(self._make_item())
        assert job is not None
        assert job.title == "Automation Engineer"
        assert job.company == "AutoCorp"
        assert job.source == "Jobicy"
        assert "70000" in job.salary
        assert job.date_posted == "2025-05-21"

    def test_parse_missing_title_returns_none(self):
        from scrapers.jobicy import JobicyScraper
        s = JobicyScraper()
        assert s._parse_item(self._make_item(jobTitle="")) is None

    def test_parse_missing_company_returns_none(self):
        from scrapers.jobicy import JobicyScraper
        s = JobicyScraper()
        assert s._parse_item(self._make_item(companyName="")) is None

    def test_scrape_returns_empty_on_api_no_results(self):
        from scrapers.jobicy import JobicyScraper
        s = JobicyScraper()

        async def mock_fetch(url, params=None):
            return {"success": False, "jobCount": 0, "jobs": [], "message": "Nothing found."}

        s.fetch_json = mock_fetch
        jobs = asyncio.run(s.scrape())
        assert jobs == []

    def test_scrape_handles_api_failure_gracefully(self):
        from scrapers.jobicy import JobicyScraper
        s = JobicyScraper()

        async def mock_fetch(url, params=None):
            raise Exception("Network error")

        s.fetch_json = mock_fetch
        jobs = asyncio.run(s.scrape())
        assert jobs == []


# ── Integration tests (real API — free, no key needed) ────────────────────

@pytest.mark.integration
class TestAPIScrapersIntegration:
    def test_himalayas_returns_jobs(self):
        from scrapers.himalayas import HimalayasScraper
        async def run():
            s = HimalayasScraper()
            return await s.run()
        jobs = asyncio.run(run())
        assert len(jobs) > 0
        assert all(j.url.startswith("http") for j in jobs)
        assert all(j.title for j in jobs)
        assert all(j.company for j in jobs)
        print(f"\nHimalayas: {len(jobs)} jobs. Sample: {jobs[0].title} @ {jobs[0].company}")

    def test_jobicy_returns_jobs(self):
        from scrapers.jobicy import JobicyScraper
        async def run():
            s = JobicyScraper()
            return await s.run()
        jobs = asyncio.run(run())
        assert len(jobs) > 0
        assert all(j.url.startswith("http") for j in jobs)
        print(f"\nJobicy: {len(jobs)} jobs. Sample: {jobs[0].title} @ {jobs[0].company}")

    def test_weworkremotely_returns_jobs(self):
        from database.db import init_db, save_cv
        from scrapers.weworkremotely import WeWorkRemotelyScraper, _build_cv_keywords

        # Ensure real DB has tables and a CV so the keyword filter activates
        init_db()
        save_cv("mock cv text", {
            "skills": ["Python", "Selenium", "Playwright", "UiPath", "RPA",
                       "automation", "REST APIs", "SQL", "Git", "OpenAI API"],
            "job_titles": ["Senior RPA Engineer", "RPA Developer",
                           "Automation QA Engineer", "AI Automation Engineer"],
            "years_of_experience": 4,
            "education": ["BS Computer Science"],
            "summary": "RPA and AI Automation Engineer",
        })

        kw = _build_cv_keywords()
        print(f"\nKeywords built ({len(kw)}): {sorted(kw)[:10]}")
        assert len(kw) > 0, "CV keywords should be non-empty after save_cv"

        async def run():
            async with WeWorkRemotelyScraper() as s:
                return await s.run()
        jobs = asyncio.run(run())
        assert len(jobs) > 0
        assert all(j.url.startswith("https://weworkremotely.com/remote-jobs/") for j in jobs)
        assert all(j.title for j in jobs)
        assert all(j.company for j in jobs)
        assert all(len(j.raw_jd_text) > 100 for j in jobs)
        print(f"\nWWR: {len(jobs)} jobs. Sample: {jobs[0].title} @ {jobs[0].company}")


# ── Remotive unit tests ────────────────────────────────────────────────────

class TestRemotiveScraper:
    def test_instantiates(self):
        from scrapers.remotive import RemotiveScraper
        s = RemotiveScraper()
        assert s.source_name == "Remotive"
        assert s.api_url == "https://remotive.com/api/remote-jobs"

    def test_strip_html(self):
        from scrapers.base_scraper import strip_html
        raw = "<h2>About the role</h2><p>We need a <strong>Python</strong> developer.</p>"
        result = strip_html(raw)
        assert "<" not in result
        assert "Python" in result
        assert "About the role" in result

    def test_strip_html_decodes_entities(self):
        from scrapers.base_scraper import strip_html
        assert "&amp;" not in strip_html("R&amp;D team")
        assert "R&D" in strip_html("R&amp;D team")

    def test_parse_item_valid(self):
        from scrapers.remotive import RemotiveScraper
        s = RemotiveScraper()
        item = {
            "title": "RPA Developer",
            "company_name": "AutoBot Inc",
            "url": "https://remotive.com/remote-jobs/software-dev/rpa-developer-123",
            "description": "<p>Build RPA workflows with UiPath.</p>",
            "salary": "$70k - $90k",
            "candidate_required_location": "Worldwide",
            "publication_date": "2026-05-20T10:00:00",
        }
        job = s._parse_item(item)
        assert job is not None
        assert job.title == "RPA Developer"
        assert job.company == "AutoBot Inc"
        assert "<" not in job.raw_jd_text
        assert job.date_posted == "2026-05-20"

    def test_parse_item_missing_fields_returns_none(self):
        from scrapers.remotive import RemotiveScraper
        s = RemotiveScraper()
        assert s._parse_item({"title": "Dev"}) is None  # missing company + url


# ── WWR unit tests (no browser needed) ────────────────────────────────────

class TestWeWorkRemotelyScraper:
    def test_instantiates(self):
        from scrapers.weworkremotely import WeWorkRemotelyScraper
        s = WeWorkRemotelyScraper()
        assert s.source_name == "We Work Remotely"
        assert s.base_url == "https://weworkremotely.com"

    def test_clean_text_used_correctly(self):
        from scrapers.weworkremotely import WeWorkRemotelyScraper
        s = WeWorkRemotelyScraper()
        assert s.clean_text("  Senior\n\tEngineer  ") == "Senior Engineer"

    def test_is_relevant_matches_title_keyword(self):
        from scrapers.weworkremotely import _is_relevant
        keywords = {"python", "automation", "rpa"}
        assert _is_relevant("RPA Developer", "SomeCo", keywords) is True
        assert _is_relevant("Freelance Writer", "WriteCo", keywords) is False

    def test_is_relevant_no_keywords_accepts_all(self):
        from scrapers.weworkremotely import _is_relevant
        assert _is_relevant("Freelance Writer", "WriteCo", set()) is True

    def test_build_cv_keywords_returns_set(self):
        from scrapers.weworkremotely import _build_cv_keywords
        from unittest.mock import patch
        mock_cv = {
            "job_titles": ["Senior RPA Engineer", "Automation QA Engineer"],
            "skills": ["UiPath Studio", "Python", "Selenium"],
        }
        with patch("parsers.cv_parser.get_parsed_cv", return_value=mock_cv):
            keywords = _build_cv_keywords()
        assert isinstance(keywords, set)
        assert "senior rpa engineer" in keywords
        assert "automation qa engineer" in keywords
        assert "rpa" in keywords
        assert "automation" in keywords

    def test_build_cv_keywords_no_cv_returns_empty(self):
        from scrapers.weworkremotely import _build_cv_keywords
        from unittest.mock import patch
        with patch("parsers.cv_parser.get_parsed_cv", return_value=None):
            keywords = _build_cv_keywords()
        assert keywords == set()


# ── End-to-End Workflow Test ───────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Skipped: OPENAI_API_KEY not set",
)
class TestFullWorkflow:
    """
    True end-to-end test of the complete workflow:
      1. Parse real CV from PDF  →  store in DB
      2. Run all 3 scrapers      →  each reads CV keywords from DB
      3. Assert results are relevant to the CV profile

    Run: python -m pytest tests/test_scrapers.py::TestFullWorkflow -v -s -m integration
    """

    def test_cv_parse_then_all_scrapers(self):
        from pathlib import Path
        from database.db import init_db, get_cv
        from parsers.cv_parser import parse_cv_from_path
        from scrapers.himalayas import HimalayasScraper
        from scrapers.jobicy import JobicyScraper
        from scrapers.weworkremotely import WeWorkRemotelyScraper, _build_cv_keywords

        sample_pdf = Path(__file__).parent / "sample_cv.pdf"
        if not sample_pdf.exists():
            pytest.skip("tests/sample_cv.pdf not found")

        # ── Step 1: Parse CV and store in real DB ────────────────────────
        init_db()
        parsed = parse_cv_from_path(sample_pdf)
        cv_row = get_cv()
        assert cv_row is not None, "CV must be stored in DB after parsing"

        job_titles = parsed.get("job_titles", [])
        skills = parsed.get("skills", [])
        print(f"\n── CV parsed ──────────────────────────────────────────")
        print(f"Job titles : {job_titles}")
        print(f"Skills     : {skills[:8]}")
        print(f"Experience : {parsed.get('years_of_experience')} years")

        kw = _build_cv_keywords()
        assert len(kw) > 0, "Keywords should be non-empty after CV is stored"
        print(f"Keywords   : {sorted(kw)[:10]} … ({len(kw)} total)")

        # ── Step 2: Run all 3 scrapers ───────────────────────────────────
        async def run_all():
            him_jobs = await HimalayasScraper().run()
            job_jobs = await JobicyScraper().run()
            async with WeWorkRemotelyScraper() as wwr:
                wwr_jobs = await wwr.run()
            return him_jobs, job_jobs, wwr_jobs

        him_jobs, job_jobs, wwr_jobs = asyncio.run(run_all())

        print(f"\n── Scraper results ────────────────────────────────────")
        print(f"Himalayas  : {len(him_jobs)} jobs  | sample: {him_jobs[0].title if him_jobs else 'none'}")
        print(f"Jobicy     : {len(job_jobs)} jobs  | sample: {job_jobs[0].title if job_jobs else 'none'}")
        print(f"WWR        : {len(wwr_jobs)} jobs  | sample: {wwr_jobs[0].title if wwr_jobs else 'none'}")

        # ── Step 3: Basic sanity assertions ─────────────────────────────
        assert len(him_jobs) > 0, "Himalayas returned no jobs"
        assert len(job_jobs) > 0, "Jobicy returned no jobs"
        assert len(wwr_jobs) > 0, "WWR returned no jobs"

        all_jobs = him_jobs + job_jobs + wwr_jobs
        assert all(j.url.startswith("http") for j in all_jobs)
        assert all(j.title for j in all_jobs)
        assert all(j.company for j in all_jobs)

        # WWR jobs must have meaningful JD text (Playwright scraper)
        assert all(len(j.raw_jd_text) > 100 for j in wwr_jobs), \
            "All WWR jobs must have JD text > 100 chars"

        # ── Step 4: Relevance spot-check for WWR (CV-filtered) ──────────
        kw_lower = {k.lower() for k in kw}
        relevant_count = sum(
            1 for j in wwr_jobs
            if any(k in j.title.lower() or k in j.company.lower() for k in kw_lower)
        )
        print(f"\nWWR relevance: {relevant_count}/{len(wwr_jobs)} jobs match CV keywords")
        assert relevant_count > 0, \
            "At least some WWR jobs should match CV keywords — check keyword filter"

        print(f"\n── All {len(all_jobs)} jobs across 3 sources. Workflow OK ──")
