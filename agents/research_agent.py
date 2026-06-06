"""
CareerOps AI — Company Research Agent
======================================
Generates a compact company brief for each shortlisted job using:
  1. DuckDuckGo snippets (improved queries targeting Glassdoor, LinkedIn, Crunchbase)
  2. httpx fetch of company's own About/Company page for rich, first-party content
  3. Single gpt-4o-mini call to summarise all collected content into structured JSON

Token-saving design:
- Cache first: skip companies already researched in any previous run
- Combined corpus: DDGS snippets + website About page ≈ 800-1200 tokens input
- Compact 6-field JSON output ≈ 150 tokens
- Total: ~1000 tokens per NEW company at gpt-4o-mini rates ≈ $0.00015 each

Usage:
    from agents.research_agent import CompanyResearchAgent
    agent = CompanyResearchAgent()
    agent.run()   # researches all shortlisted jobs without existing briefs
"""

import json
import logging
import re
import time
from urllib.parse import urlparse, urljoin

import httpx
from openai import OpenAI

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS  # backward compat

from config import (
    OPENAI_API_KEY,
    RESEARCH_MODEL,
    SHORTLIST_THRESHOLD,
    COMPANY_SEARCH_QUERIES,
    DDGS_MAX_RESULTS,
    COMPANY_CONTENT_MAX_WORDS,
    COMPANY_ABOUT_PATHS,
)
from database.db import (
    get_shortlisted_jobs,
    get_company_brief_cached,
    save_company_brief,
)
from scrapers.base_scraper import strip_html

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,de;q=0.8",
}

_SYSTEM_PROMPT = (
    "You are a job-seeker's research assistant. Given web content about a company "
    "(search snippets + possibly their website), return a JSON object ONLY (no markdown) "
    "with these exact keys:\n"
    '  "description": string — 2-3 sentence company overview (what they do, industry, size)\n'
    '  "tech_stack": array of strings — technologies, tools, platforms they use (empty array if unknown)\n'
    '  "culture": string — 1-2 sentences on work culture, values, team style\n'
    '  "funding": string — funding stage, revenue, or company size info, or "Unknown"\n'
    '  "red_flags": array of strings — any concerns from reviews (empty array if none)\n'
    '  "website": string — company website URL if found, or ""\n'
    "Be concise. Use information from the content provided. If content is in German or "
    "another language, translate the key facts to English."
)


class CompanyResearchAgent:
    """
    Researches companies for all shortlisted jobs that don't yet have a brief.
    Skips companies already researched (cached by company name in DB).
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=OPENAI_API_KEY)

    # ── Web search ─────────────────────────────────────────────────────────

    def _is_company_site(self, url: str, company: str) -> bool:
        """Heuristic: is this URL likely the company's own website (not a job board)?"""
        skip_domains = {
            "glassdoor.com", "linkedin.com", "indeed.com", "kununu.com",
            "xing.com", "crunchbase.com", "facebook.com", "twitter.com",
            "wikipedia.org", "youtube.com", "github.com", "google.com",
            "stepstone.de", "monster.com", "arbeitnow.com", "remotive.com",
            "workingnomads.com", "weworkremotely.com",
        }
        try:
            host = urlparse(url).netloc.lower().replace("www.", "")
            if any(d in host for d in skip_domains):
                return False
            words = re.sub(r"[^a-z0-9]", " ", company.lower()).split()
            return any(w in host for w in words if len(w) > 3)
        except Exception:
            return False

    def _fetch_website_content(self, website_url: str) -> str:
        """
        Fetch the company's About/Company page using httpx.
        Tries path variants, returns cleaned plain text capped at half the word budget.
        """
        if not website_url:
            return ""
        try:
            parsed = urlparse(website_url)
            base = f"{parsed.scheme}://{parsed.netloc}"
        except Exception:
            return ""

        cap = COMPANY_CONTENT_MAX_WORDS // 2
        for path in COMPANY_ABOUT_PATHS + ["/"]:
            target = urljoin(base, path)
            try:
                resp = httpx.get(target, headers=_HEADERS, timeout=10, follow_redirects=True)
                if resp.status_code == 200:
                    text = strip_html(resp.text)
                    words = text.split()
                    if len(words) > 60:
                        return " ".join(words[:cap])
            except Exception:
                continue
        return ""

    def _search_company(self, company: str) -> tuple[str, str]:
        """
        Run DDGS queries, collect snippets, detect company website URL.
        Returns (corpus_text, website_url).
        """
        snippets: list[str] = []
        website_url = ""

        with DDGS() as ddgs:
            for query_tpl in COMPANY_SEARCH_QUERIES:
                query = query_tpl.format(company=company)
                try:
                    results = ddgs.text(query, max_results=DDGS_MAX_RESULTS)
                    for r in results:
                        href = r.get("href") or r.get("url") or ""
                        body = r.get("body") or r.get("snippet") or ""
                        title = r.get("title", "")
                        if body:
                            snippets.append(f"[{title}] {body}")
                        if not website_url and href and self._is_company_site(href, company):
                            website_url = href
                    time.sleep(0.4)  # polite delay
                except Exception as e:
                    logger.warning(f"[ResearchAgent] DDGS query failed for '{company}': {e}")

        corpus = "\n".join(snippets)
        words = corpus.split()
        if len(words) > COMPANY_CONTENT_MAX_WORDS:
            corpus = " ".join(words[:COMPANY_CONTENT_MAX_WORDS])
        return corpus.strip(), website_url

    # ── Summarise ──────────────────────────────────────────────────────────

    def _summarise(self, company: str, corpus: str) -> dict | None:
        """Call gpt-4o-mini once to summarise all collected content into a company brief."""
        if not corpus:
            logger.warning(f"[ResearchAgent] No content found for '{company}' — skipping")
            return None

        user_msg = f"Company: {company}\n\nCollected content:\n{corpus}"
        try:
            response = self._client.chat.completions.create(
                model=RESEARCH_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                max_tokens=350,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            brief = json.loads(raw)
            brief["company"] = company
            return brief
        except Exception as e:
            logger.error(f"[ResearchAgent] Summarise failed for '{company}': {e}")
            return None

    # ── Public API ─────────────────────────────────────────────────────────

    def research_company(self, company: str) -> dict | None:
        """
        Research a single company. Checks cache first.
        Returns brief dict or None on failure.
        """
        cached = get_company_brief_cached(company)
        if cached:
            logger.info(f"[ResearchAgent] [{company}] Using cached brief")
            return cached

        logger.info(f"[ResearchAgent] [{company}] Searching ...")
        snippets, website_url = self._search_company(company)

        # Enrich with company website content
        web_content = ""
        if website_url:
            logger.info(f"[ResearchAgent] [{company}] Fetching website: {website_url}")
            web_content = self._fetch_website_content(website_url)
            if web_content:
                logger.info(f"[ResearchAgent] [{company}] Got {len(web_content.split())} words from website")

        # Combine: snippets first, then website content
        corpus_parts = [p for p in [snippets, web_content] if p]
        corpus = "\n\n[WEBSITE CONTENT]\n".join(corpus_parts) if len(corpus_parts) == 2 else (corpus_parts[0] if corpus_parts else "")
        brief = self._summarise(company, corpus)
        if brief:
            logger.info(f"[ResearchAgent] [{company}] Brief generated")
        return brief

    def run(self) -> list[dict]:
        """
        Research all shortlisted jobs that don't yet have a company brief.
        Returns list of (scored_id, company, brief) dicts for this run.
        """
        shortlisted = get_shortlisted_jobs(SHORTLIST_THRESHOLD)
        if not shortlisted:
            logger.info("[ResearchAgent] No shortlisted jobs to research.")
            return []

        # Group by company to avoid duplicate research within this run
        already_researched: dict[str, dict] = {}
        results = []

        for job in shortlisted:
            if job.get("company_brief"):
                logger.info(f"[ResearchAgent] [{job['company']}] Already has brief — skipping")
                continue

            company = job["company"]
            scored_id = job["scored_id"]

            # Reuse brief already fetched this run for same company
            if company in already_researched:
                brief = already_researched[company]
                logger.info(f"[ResearchAgent] [{company}] Reusing brief from this run")
            else:
                brief = self.research_company(company)
                if brief:
                    already_researched[company] = brief

            if brief:
                save_company_brief(scored_id, brief)
                results.append({"scored_id": scored_id, "company": company, "brief": brief})

        logger.info(f"[ResearchAgent] Done. {len(results)} briefs saved.")
        return results
