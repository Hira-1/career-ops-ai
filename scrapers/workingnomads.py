"""
CareerOps AI — Working Nomads API scraper.
API: https://www.workingnomads.com/api/exposed_jobs/
Free, no auth. Returns up to 100 jobs per request.
Description is HTML — stripped to plain text.
Company name is extracted from the description when not in a dedicated field.
"""

import logging
import re

from scrapers.base_scraper import BaseAPIScraper, RawJob, build_cv_keywords, is_relevant, strip_html

logger = logging.getLogger(__name__)

_API_URL = "https://www.workingnomads.com/api/exposed_jobs/"
_FETCH_LIMIT = 100


def _extract_company(item: dict, description_text: str) -> str:
    """
    Working Nomads API does not always provide a dedicated company field.
    Try known field names first, then fall back to extracting from description.
    """
    for key in ("company", "company_name", "employer"):
        val = (item.get(key) or "").strip()
        if val:
            return val

    # Fallback: first non-empty line of plain-text description often is company name
    lines = [ln.strip() for ln in description_text.splitlines() if ln.strip()]
    if lines:
        candidate = lines[0]
        # Skip if it looks like a job title sentence
        if len(candidate) < 80 and "we are" not in candidate.lower():
            return candidate

    return "Unknown"


class WorkingNomadsScraper(BaseAPIScraper):
    source_name = "WorkingNomads"
    api_url = _API_URL

    async def scrape(self) -> list[RawJob]:
        jobs: list[RawJob] = []
        cv_keywords = build_cv_keywords()
        if cv_keywords:
            logger.info(f"[{self.source_name}] CV keywords active: {sorted(cv_keywords)[:8]}...")

        try:
            data = await self.fetch_json(self.api_url, params={"limit": _FETCH_LIMIT})
        except Exception as e:
            logger.error(f"[{self.source_name}] API request failed: {e}")
            return []

        # API may return a list or a dict with 'results'
        listings = data if isinstance(data, list) else data.get("results", [])
        logger.info(f"[{self.source_name}] Fetched {len(listings)} jobs from API")

        for item in listings:
            job = self._parse_item(item)
            if job and is_relevant(job.title, job.company, cv_keywords):
                jobs.append(job)

        return jobs

    def _parse_item(self, item: dict) -> RawJob | None:
        try:
            title = (item.get("title") or "").strip()
            url = (item.get("url") or "").strip()

            if not title or not url:
                return None

            raw_jd = (item.get("description") or "").strip()
            if not raw_jd:
                raw_jd = f"{title}"

            company = _extract_company(item, raw_jd)

            # Location / region
            location = (item.get("region") or item.get("location") or "Remote").strip()

            # Date
            pub = item.get("pub_date") or item.get("published_at") or item.get("created") or ""
            date_posted = str(pub)[:10]

            return RawJob(
                source=self.source_name,
                title=title,
                company=company,
                url=url,
                raw_jd_text=raw_jd,
                salary="",
                location=location,
                date_posted=date_posted,
            )
        except Exception as e:
            logger.warning(f"[{self.source_name}] Failed to parse item: {e} | item={item}")
            return None
