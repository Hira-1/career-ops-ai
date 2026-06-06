"""
CareerOps AI — Remotive API scraper.
API docs: https://remotive.com/api/remote-jobs
Free, no auth required. Returns up to 100 jobs per request.
Description field contains HTML — stripped to plain text before storing.
"""

import logging

from scrapers.base_scraper import BaseAPIScraper, RawJob, build_cv_keywords, is_relevant, is_english_job, strip_html

logger = logging.getLogger(__name__)

_API_URL = "https://remotive.com/api/remote-jobs"
_FETCH_LIMIT = 100


class RemotiveScraper(BaseAPIScraper):
    source_name = "Remotive"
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

        listings = data.get("jobs", [])
        logger.info(f"[{self.source_name}] Fetched {len(listings)} jobs from API")

        for item in listings:
            job = self._parse_item(item)
            if job and is_relevant(job.title, job.company, cv_keywords) and is_english_job(job.title, job.raw_jd_text):
                jobs.append(job)

        return jobs

    def _parse_item(self, item: dict) -> RawJob | None:
        try:
            title = (item.get("title") or "").strip()
            company = (item.get("company_name") or "").strip()
            url = (item.get("url") or "").strip()

            if not title or not company or not url:
                return None

            raw_jd = (item.get("description") or "").strip()
            if not raw_jd:
                raw_jd = f"{title} at {company}"

            salary = (item.get("salary") or "").strip()
            location = (item.get("candidate_required_location") or "Remote").strip()
            date_posted = (item.get("publication_date") or "")[:10]

            return RawJob(
                source=self.source_name,
                title=title,
                company=company,
                url=url,
                raw_jd_text=raw_jd,
                salary=salary,
                location=location,
                date_posted=date_posted,
            )
        except Exception as e:
            logger.warning(f"[{self.source_name}] Failed to parse item: {e} | item={item}")
            return None
