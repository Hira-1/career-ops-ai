"""
CareerOps AI — Pipeline Runner
================================
Orchestrates the full scrape → persist → score workflow.

Usage:
    from pipeline.runner import PipelineRunner
    runner = PipelineRunner()
    summary = runner.run()

Or from CLI:
    python -m pipeline.runner
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional

from database.db import init_db, insert_job, job_exists, get_unscored_jobs, update_job_jd
from scrapers.base_scraper import RawJob

logger = logging.getLogger(__name__)


# ── Per-source result ───────────────────────────────────────────────────────

@dataclass
class SourceResult:
    name: str
    fetched: int = 0
    saved: int = 0
    skipped: int = 0   # duplicates already in DB
    error: str = ""
    jobs: list = field(default_factory=list)   # RawJob objects fetched this run


# ── Pipeline summary ────────────────────────────────────────────────────────

@dataclass
class PipelineSummary:
    sources: list[SourceResult] = field(default_factory=list)
    total_fetched: int = 0
    total_saved: int = 0
    total_scored: int = 0
    total_shortlisted: int = 0
    errors: list[str] = field(default_factory=list)
    scored_results: list = field(default_factory=list)  # ScoringResult objects
    total_researched: int = 0


# ── Runner ──────────────────────────────────────────────────────────────────

class PipelineRunner:
    """
    Runs all active scrapers, persists new jobs to SQLite,
    then scores all unscored jobs with the ScoringAgent.

    score_limit: max jobs to score per run (0 = all).
                 Use to cap OpenAI spend during development.
    skip_scoring: set True to scrape+save only, no API scoring.
    """

    def __init__(self, score_limit: int = 0, skip_scoring: bool = False) -> None:
        self.score_limit = score_limit
        self.skip_scoring = skip_scoring

    # ── Scraping ───────────────────────────────────────────────────────────

    async def _run_api_scrapers(self) -> list[tuple[str, list[RawJob]]]:
        """Run all API-based scrapers concurrently."""
        from scrapers.himalayas import HimalayasScraper
        from scrapers.jobicy import JobicyScraper
        from scrapers.remotive import RemotiveScraper
        from scrapers.arbeitnow import ArbeitnowScraper
        from scrapers.remoteok import RemoteOKScraper
        from scrapers.workingnomads import WorkingNomadsScraper

        scrapers = [
            ("Himalayas",     HimalayasScraper()),
            ("Jobicy",        JobicyScraper()),
            ("Remotive",      RemotiveScraper()),
            ("Arbeitnow",     ArbeitnowScraper()),
            ("RemoteOK",      RemoteOKScraper()),
            ("WorkingNomads", WorkingNomadsScraper()),
        ]

        async def _safe_run(name: str, scraper) -> tuple[str, list[RawJob]]:
            try:
                logger.info(f"[Runner] [{name}] Scraping ...")
                jobs = await scraper.run()
                logger.info(f"[Runner] [{name}] {len(jobs)} relevant jobs found")
                return name, jobs
            except Exception as e:
                logger.error(f"[Runner] [{name}] Failed: {e}")
                return name, []

        results = await asyncio.gather(*[_safe_run(n, s) for n, s in scrapers])
        return list(results)

    async def _run_playwright_scrapers(self) -> list[tuple[str, list[RawJob]]]:
        """Run Playwright scrapers sequentially (share browser resources)."""
        from scrapers.weworkremotely import WeWorkRemotelyScraper

        results = []
        try:
            logger.info("[Runner] [WeWorkRemotely] Launching Playwright ...")
            async with WeWorkRemotelyScraper() as wwr:
                jobs = await wwr.run()
            logger.info(f"[Runner] [WeWorkRemotely] {len(jobs)} relevant jobs found")
            results.append(("WeWorkRemotely", jobs))
        except Exception as e:
            logger.error(f"[Runner] [WeWorkRemotely] Failed: {e}")
            results.append(("WeWorkRemotely", []))
        return results

    async def _scrape_all(self) -> list[tuple[str, list[RawJob]]]:
        api_results = await self._run_api_scrapers()
        playwright_results = await self._run_playwright_scrapers()
        return api_results + playwright_results

    # ── Persistence ────────────────────────────────────────────────────────

    def _persist(self, name: str, jobs: list[RawJob]) -> SourceResult:
        result = SourceResult(name=name, fetched=len(jobs), jobs=jobs)
        for job in jobs:
            try:
                if job_exists(job.url):
                    update_job_jd(job.url, job.raw_jd_text, job.salary, job.location)
                    result.skipped += 1
                else:
                    insert_job(
                        source=job.source,
                        title=job.title,
                        company=job.company,
                        url=job.url,
                        raw_jd_text=job.raw_jd_text,
                        salary=job.salary,
                        location=job.location,
                        date_posted=job.date_posted,
                    )
                    result.saved += 1
            except Exception as e:
                logger.warning(f"[Runner] [{name}] Failed to save '{job.title}': {e}")
                result.skipped += 1
        return result

    # ── Main entry point ───────────────────────────────────────────────────

    def run(self) -> PipelineSummary:
        """
        Synchronous entry point. Runs the full pipeline and returns a summary.
        """
        summary = PipelineSummary()
        init_db()

        # ── PHASE 1: Scrape ────────────────────────────────────────────────
        logger.info("[Runner] ── Phase 1: Scraping all sources ──")
        all_results = asyncio.run(self._scrape_all())

        # ── PHASE 2: Persist ───────────────────────────────────────────────
        logger.info("[Runner] ── Phase 2: Persisting new jobs to DB ──")
        for name, jobs in all_results:
            src_result = self._persist(name, jobs)
            summary.sources.append(src_result)
            summary.total_fetched += src_result.fetched
            summary.total_saved += src_result.saved
            logger.info(
                f"[Runner] [{name}] saved={src_result.saved}  "
                f"skipped={src_result.skipped} (duplicates)"
            )

        # ── PHASE 3: Score ─────────────────────────────────────────────────
        if self.skip_scoring:
            logger.info("[Runner] Scoring skipped (skip_scoring=True)")
        else:
            unscored_count = len(get_unscored_jobs())
            if unscored_count == 0:
                logger.info("[Runner] No unscored jobs — scoring skipped.")
            else:
                logger.info(f"[Runner] ── Phase 3: Scoring {unscored_count} unscored jobs ──")
                try:
                    from agents.scoring_agent import ScoringAgent
                    from config import SHORTLIST_THRESHOLD
                    agent = ScoringAgent()
                    scored = agent.run(limit=self.score_limit)
                    summary.total_scored = len(scored)
                    summary.total_shortlisted = sum(
                        1 for r in scored if r.fit_score >= SHORTLIST_THRESHOLD
                    )
                    summary.scored_results = scored
                except Exception as e:
                    msg = f"Scoring phase failed: {e}"
                    logger.error(f"[Runner] {msg}")
                    summary.errors.append(msg)

        # ── PHASE 4: Company Research ───────────────────────────────────────
        logger.info("[Runner] ── Phase 4: Company research for shortlisted jobs ──")
        try:
            from agents.research_agent import CompanyResearchAgent
            research_agent = CompanyResearchAgent()
            research_results = research_agent.run()
            summary.total_researched = len(research_results)
            logger.info(f"[Runner] Company research done: {len(research_results)} briefs saved")
        except Exception as e:
            msg = f"Research phase failed: {e}"
            logger.error(f"[Runner] {msg}")
            summary.errors.append(msg)

        return summary

    def report(self, summary: PipelineSummary) -> None:
        """Print a full console report: per-source jobs, scores, shortlist."""
        import sys, io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        from config import SHORTLIST_THRESHOLD
        sep  = "=" * 70
        sep2 = "-" * 70

        print(f"\n{sep}")
        print("  CareerOps AI - Full Pipeline Report")
        print(sep)

        # ── Per-source job listings ──
        for s in summary.sources:
            print(f"\n  +- {s.name}  "
                  f"fetched={s.fetched}  new={s.saved}  dupes={s.skipped}"
                  + (f"  [!] {s.error}" if s.error else "") + " -")
            if s.jobs:
                for i, j in enumerate(s.jobs, 1):
                    sal = f"  ${j.salary}" if j.salary else ""
                    loc = f"  @{j.location}" if j.location else ""
                    print(f"  |  [{i:>2}] {j.title[:50]:<50} @ {j.company[:30]}{sal}{loc}")
                    print(f"  |       {j.url}")
            else:
                print(f"  |   (no matching jobs found)")
            print(f"  +{'-'*68}")

        # ── Totals ──
        from database.db import get_shortlisted_jobs, get_all_jobs
        total_in_db = len(get_all_jobs())
        total_shortlisted_db = len(get_shortlisted_jobs(SHORTLIST_THRESHOLD))

        print(f"\n{sep2}")
        print(f"  {'Total fetched (keyword-matched)':<38} {summary.total_fetched:>6}")
        print(f"  {'New jobs saved to DB':<38} {summary.total_saved:>6}")
        print(f"  {'Total jobs in DB':<38} {total_in_db:>6}")
        print(f"  {'Jobs scored this run':<38} {summary.total_scored:>6}")
        shortlist_label = f"Shortlisted this run (>= {SHORTLIST_THRESHOLD})"
        print(f"  {shortlist_label:<38} {summary.total_shortlisted:>6}")
        shortlist_total_label = f"Total shortlisted in DB (>= {SHORTLIST_THRESHOLD})"
        print(f"  {shortlist_total_label:<38} {total_shortlisted_db:>6}")
        print(f"  {'Company briefs saved this run':<38} {summary.total_researched:>6}")

        # ── Scored job details ──
        if summary.scored_results:
            job_map = {j['id']: j for j in get_all_jobs()}
            print(f"\n{sep2}")
            print(f"  Scoring Results  (* = shortlisted >= {SHORTLIST_THRESHOLD})")
            print(f"{sep2}")
            for r in sorted(summary.scored_results, key=lambda x: x.fit_score, reverse=True):
                job = job_map.get(r.job_id, {})
                flag = "*" if r.fit_score >= SHORTLIST_THRESHOLD else " "
                print(f"  {flag} {r.fit_score:>3}/100  "
                      f"{job.get('title','?')[:45]:<45}  "
                      f"@ {job.get('company','?')[:25]}")
                if r.matched_skills:
                    print(f"           matched : {', '.join(r.matched_skills[:6])}")
                if r.missing_skills:
                    print(f"           missing : {', '.join(r.missing_skills[:4])}")
                print(f"           reason  : {r.reasoning}")
                print()

        # ── Company briefs ──
        shortlisted_jobs = get_shortlisted_jobs(SHORTLIST_THRESHOLD)
        jobs_with_briefs = [j for j in shortlisted_jobs if j.get("company_brief")]
        if jobs_with_briefs:
            # Deduplicate by company name for display
            seen: set[str] = set()
            unique_briefs = []
            for j in jobs_with_briefs:
                if j["company"] not in seen:
                    seen.add(j["company"])
                    unique_briefs.append(j)

            print(f"\n{sep2}")
            print(f"  Company Research  ({len(unique_briefs)} companies profiled)")
            print(sep2)
            for j in unique_briefs:
                b = j["company_brief"]
                print(f"\n  Company  : {j['company']}")
                print(f"  Overview : {b.get('description', 'N/A')}")
                tech = ", ".join(b.get("tech_stack", [])) or "N/A"
                print(f"  Tech     : {tech}")
                print(f"  Culture  : {b.get('culture', 'N/A')}")
                print(f"  Funding  : {b.get('funding', 'Unknown')}")
                if b.get("website"):
                    print(f"  Website  : {b['website']}")
                if b.get("red_flags"):
                    print(f"  Caution  : {', '.join(b['red_flags'])}")

        if summary.errors:
            print(f"  Errors:")
            for e in summary.errors:
                print(f"    X {e}")

        print(f"{sep}\n")


# ── CLI entry point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    score_limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    runner = PipelineRunner(score_limit=score_limit)
    summary = runner.run()
    runner.report(summary)
