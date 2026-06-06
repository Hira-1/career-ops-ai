"""
CareerOps AI — Jobicy API scraper.
API docs: https://jobicy.com/api/v2/remote-jobs
Free, no auth required. Returns up to 50 jobs per request.
Fetches latest 50 remote jobs. Relevance filtering is handled downstream by the scoring agent.
"""

import logging

from parsers.cv_parser import get_parsed_cv
from scrapers.base_scraper import BaseAPIScraper, RawJob, build_cv_keywords, is_relevant

logger = logging.getLogger(__name__)

_API_URL = "https://jobicy.com/api/v2/remote-jobs"
_FETCH_COUNT = 50


_GENERIC_TAG_WORDS = {
    "senior", "junior", "lead", "staff", "principal", "associate",
    "engineer", "developer", "manager", "analyst", "specialist",
}


def _primary_job_tag() -> str:
    """
    Return the most specific domain word from the primary CV job title
    as a Jobicy API tag (e.g. 'rpa' from 'Senior RPA Engineer').
    Falls back to the full title if no suitable word found.
    """
    try:
        cv = get_parsed_cv()
        if cv and cv.get("job_titles"):
            primary = cv["job_titles"][0]
            for word in primary.lower().split():
                if word not in _GENERIC_TAG_WORDS and len(word) > 2:
                    return word
            return primary
    except Exception:
        pass
    return ""


class JobicyScraper(BaseAPIScraper):
    source_name = "Jobicy"
    api_url = _API_URL

    async def scrape(self) -> list[RawJob]:
        jobs: list[RawJob] = []
        cv_keywords = build_cv_keywords()

        # Use primary job title as Jobicy `tag` param for API-level filtering
        params: dict = {"count": _FETCH_COUNT}
        tag = _primary_job_tag()
        if tag:
            params["tag"] = tag
            logger.info(f"[{self.source_name}] Using API tag filter: '{tag}'")
        else:
            logger.info(f"[{self.source_name}] No CV tag — fetching all jobs")

        try:
            data = await self.fetch_json(self.api_url, params=params)
        except Exception as e:
            logger.error(f"[{self.source_name}] API request failed: {e}")
            return []

        if not data.get("success", True) and data.get("jobCount", 0) == 0:
            logger.warning(f"[{self.source_name}] API returned no results: {data.get('message', '')}")
            return []

        listings = data.get("jobs", [])
        logger.info(f"[{self.source_name}] Fetched {len(listings)} jobs from API")

        for item in listings:
            job = self._parse_item(item)
            if job and is_relevant(job.title, job.company, cv_keywords):
                jobs.append(job)

        return jobs

    def _parse_item(self, item: dict) -> RawJob | None:
        try:
            title = (item.get("jobTitle") or "").strip()
            company = (item.get("companyName") or "").strip()
            url = (item.get("url") or item.get("jobExcerptLink") or "").strip()

            if not title or not company or not url:
                return None

            # Prefer full description; fall back to excerpt
            raw_jd = (item.get("jobDescription") or item.get("jobExcerpt") or "").strip()
            if not raw_jd:
                raw_jd = f"{title} at {company}"

            # Salary
            salary = (item.get("annualSalaryMin") or "")
            if salary and item.get("annualSalaryMax"):
                salary = f"{salary}–{item['annualSalaryMax']} {item.get('salaryCurrency', 'USD')}"
            elif salary:
                salary = f"{salary}+ {item.get('salaryCurrency', 'USD')}"

            # Location / region
            region = item.get("jobGeo") or "Remote"

            date_posted = (item.get("pubDate") or "")[:10]

            return RawJob(
                source=self.source_name,
                title=title,
                company=company,
                url=url,
                raw_jd_text=raw_jd,
                salary=str(salary),
                location=region,
                date_posted=date_posted,
            )
        except Exception as e:
            logger.warning(f"[{self.source_name}] Failed to parse job item: {e} | item={item}")
            return None
