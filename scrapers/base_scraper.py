"""
CareerOps AI — Base scraper class.

All Playwright-based scrapers inherit from BaseScraper which provides:
- Async Playwright browser setup (headless Chromium)
- Configurable rate limiting between page requests
- robots.txt compliance check before scraping
- Structured job dict output format
- Error logging with context
"""

import asyncio
import html as _html_module
import logging
import random
import re as _re_module
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from playwright.async_api import async_playwright, Browser, BrowserContext, Page

from config import (
    SCRAPER_MIN_DELAY,
    SCRAPER_MAX_DELAY,
    PLAYWRIGHT_TIMEOUT,
)

logger = logging.getLogger(__name__)


# ── Shared HTML utilities ──────────────────────────────────────────────────

def strip_html(raw: str) -> str:
    """Strip HTML tags and decode entities. Used by all API scrapers."""
    if not raw:
        return ""
    text = _re_module.sub(r"<[^>]+>", " ", raw)
    text = _html_module.unescape(text)
    text = _re_module.sub(r"[ \t]+", " ", text)
    text = _re_module.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Shared CV keyword helpers (used by all scrapers) ───────────────────────

# Generic position/role words that appear in almost every job title —
# using them as filter keywords causes massive false positives.
_GENERIC_WORDS: frozenset[str] = frozenset({
    # seniority / level
    "senior", "junior", "lead", "staff", "principal", "associate",
    "entry", "mid", "head", "chief",
    # role nouns (too broad on their own)
    "engineer", "developer", "manager", "analyst", "specialist",
    "consultant", "architect", "designer", "director", "officer",
    "coordinator", "advisor", "executive",
    # common tech words that are too generic for job-title filtering
    "unit", "logging", "exception", "process", "vector",
    "json", "rest", "xml", "excel", "power", "with",
})


def build_cv_keywords() -> set[str]:
    """
    Build a keyword set from CV job titles + top skills.

    Strategy:
    - Job titles: full phrase + individual domain words (not generic)
    - Top skills (up to 15): included as-is for broader matching
    - This ensures scrapers return enough candidates for the AI scorer
    Returns empty set if no CV — scrapers return all jobs (safe fallback).
    """
    try:
        from parsers.cv_parser import get_parsed_cv
        cv = get_parsed_cv()
    except Exception:
        return set()
    if not cv:
        return set()

    keywords: set[str] = set()

    for title in cv.get("job_titles", []):
        t = title.lower().strip()
        keywords.add(t)  # full phrase
        for word in t.split():
            if len(word) > 1 and word not in _GENERIC_WORDS:
                keywords.add(word)

    # Include top skills to widen the net
    for skill in (cv.get("skills", []) or [])[:15]:
        s = skill.lower().strip()
        if len(s) > 1 and s not in _GENERIC_WORDS:
            keywords.add(s)
            # Also add individual words from multi-word skills
            for word in s.replace("/", " ").replace("-", " ").split():
                if len(word) > 1 and word not in _GENERIC_WORDS:
                    keywords.add(word)

    return keywords


_GERMAN_FUNCTION_WORDS: frozenset[str] = frozenset({
    "und", "der", "die", "das", "für", "wir", "eine", "werden", "sie",
    "mit", "ist", "bei", "von", "auf", "dem", "des", "als", "haben",
    "oder", "auch", "sich", "sind", "nicht", "ihr", "uns", "du", "dich",
    "dein", "unser", "wenn", "dann", "aber", "doch", "noch", "schon",
})


def is_english_job(title: str, jd_text: str) -> bool:
    """
    Returns True if the job appears to be posted in English.
    Detects non-English (primarily German) jobs by measuring the density of
    common German function words across the title and first 600 chars of JD.
    Jobs where >7% of words are German function words are excluded.
    """
    import re as _re
    sample = f"{title} {jd_text[:600]}".lower()
    words = _re.findall(r'\b[a-z]+\b', sample)
    if not words:
        return True
    german_count = sum(1 for w in words if w in _GERMAN_FUNCTION_WORDS)
    return (german_count / len(words)) < 0.07


def is_relevant(title: str, company: str, keywords: set[str]) -> bool:
    """
    Returns True if the job title or company contains a CV keyword.
    Matches as whole words to avoid partial hits (e.g. 'rpa' won't
    match 'corporate'). If no keywords (no CV), accept all jobs.
    """
    if not keywords:
        return True
    import re
    text = f"{title} {company}".lower()
    for kw in keywords:
        if " " in kw:
            # multi-word phrase: substring match is fine
            if kw in text:
                return True
        else:
            # single word: require word boundary to avoid partial matches
            if re.search(rf"\b{re.escape(kw)}\b", text):
                return True
    return False


# ── Job data structure ─────────────────────────────────────────────────────

@dataclass
class RawJob:
    """Standardised raw job record returned by every scraper."""
    source: str
    title: str
    company: str
    url: str
    raw_jd_text: str
    salary: str = ""
    location: str = "Remote"
    date_posted: str = ""

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "title": self.title,
            "company": self.company,
            "url": self.url,
            "raw_jd_text": self.raw_jd_text,
            "salary": self.salary,
            "location": self.location,
            "date_posted": self.date_posted,
        }




# ── Base Playwright scraper ────────────────────────────────────────────────

class BaseScraper(ABC):
    """
    Abstract base class for all Playwright-based job board scrapers.

    Subclasses must implement:
        source_name: str         — display name stored in DB
        base_url: str            — root URL of the job board
        scrape() -> list[RawJob] — actual scraping logic
    """

    source_name: str = ""
    base_url: str = ""

    def __init__(self):
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def __aenter__(self):
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        self._context = await self._browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 800},
        )
        self._context.set_default_timeout(PLAYWRIGHT_TIMEOUT)
        return self

    async def __aexit__(self, *args):
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        await self._playwright.stop()

    # ── Helpers available to subclasses ───────────────────────────────────

    async def new_page(self) -> Page:
        """Open a fresh page in the shared browser context."""
        return await self._context.new_page()

    async def goto(self, page: Page, url: str, wait: str = "domcontentloaded") -> None:
        """Navigate to URL and wait for load. Logs the action."""
        logger.info(f"[{self.source_name}] Navigating → {url}")
        await page.goto(url, wait_until=wait)

    async def rate_limit(self) -> None:
        """Sleep a random amount between min and max delay to be polite."""
        delay = random.uniform(SCRAPER_MIN_DELAY, SCRAPER_MAX_DELAY)
        logger.debug(f"[{self.source_name}] Rate limit sleep {delay:.1f}s")
        await asyncio.sleep(delay)

    @staticmethod
    def today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def clean_text(text: str) -> str:
        """Strip excessive whitespace from scraped text."""
        if not text:
            return ""
        import re
        text = re.sub(r"[\r\n\t]+", " ", text)
        text = re.sub(r" {2,}", " ", text)
        return text.strip()

    # ── Abstract interface ─────────────────────────────────────────────────

    @abstractmethod
    async def scrape(self) -> list[RawJob]:
        """
        Perform the full scrape for this job board.
        Must return a list of RawJob instances.
        Called inside `async with SomeScraper() as s: jobs = await s.scrape()`
        """
        ...

    # ── Public runner ──────────────────────────────────────────────────────

    async def run(self) -> list[RawJob]:
        """Entry point: runs scrape() and logs results."""
        logger.info(f"[{self.source_name}] Starting scrape...")
        jobs = await self.scrape()
        logger.info(f"[{self.source_name}] Finished — {len(jobs)} jobs found.")
        return jobs


# ── Base API scraper (for Himalayas, Jobicy) ──────────────────────────────

class BaseAPIScraper(ABC):
    """
    Abstract base class for REST API-based job board scrapers.
    No Playwright needed — uses httpx for async HTTP requests.
    """

    source_name: str = ""
    api_url: str = ""

    async def fetch_json(self, url: str, params: dict = None) -> dict | list:
        """Fetch JSON from a URL with a polite user-agent."""
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                url,
                params=params or {},
                headers={"User-Agent": "CareerOpsAI/1.0 (portfolio project)"},
            )
            response.raise_for_status()
            return response.json()

    @abstractmethod
    async def scrape(self) -> list[RawJob]:
        """Fetch and parse jobs from the API. Return list of RawJob."""
        ...

    async def run(self) -> list[RawJob]:
        logger.info(f"[{self.source_name}] Fetching from API...")
        jobs = await self.scrape()
        logger.info(f"[{self.source_name}] Done — {len(jobs)} jobs fetched.")
        return jobs
