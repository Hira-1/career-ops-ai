"""
CareerOps AI — RemoteOK API scraper.
API: https://remoteok.com/api
Free, no auth. Returns all jobs in one response.
First item in array is a legal notice object — skipped automatically.
Description is HTML — stripped to plain text.
"""

import logging

from scrapers.base_scraper import BaseAPIScraper, RawJob, build_cv_keywords, is_relevant, strip_html

logger = logging.getLogger(__name__)

_API_URL = "https://remoteok.com/api"


class RemoteOKScraper(BaseAPIScraper):
    source_name = "RemoteOK"
    api_url = _API_URL

    async def scrape(self) -> list[RawJob]:
        jobs: list[RawJob] = []
        cv_keywords = build_cv_keywords()
        if cv_keywords:
            logger.info(f"[{self.source_name}] CV keywords active: {sorted(cv_keywords)[:8]}...")

        try:
            data = await self.fetch_json(self.api_url)
        except Exception as e:
            logger.error(f"[{self.source_name}] API request failed: {e}")
            return []

        # data is a list — first item is the legal notice (has no 'position' key)
        listings = [item for item in data if isinstance(item, dict) and item.get("position")]
        logger.info(f"[{self.source_name}] Fetched {len(listings)} jobs from API")

        for item in listings:
            job = self._parse_item(item)
            if job and is_relevant(job.title, job.company, cv_keywords):
                jobs.append(job)

        return jobs

    def _parse_item(self, item: dict) -> RawJob | None:
        try:
            title = (item.get("position") or "").strip()
            company = (item.get("company") or "").strip()
            url = (item.get("url") or "").strip()

            if not title or not company or not url:
                return None

            raw_jd = (item.get("description") or "").strip()
            if not raw_jd:
                tags = item.get("tags") or []
                raw_jd = f"{title} at {company}. Skills: {', '.join(tags)}" if tags else f"{title} at {company}"

            salary = (item.get("salary") or "").strip()
            date_posted = (item.get("date") or "")[:10]

            return RawJob(
                source=self.source_name,
                title=title,
                company=company,
                url=url,
                raw_jd_text=raw_jd,
                salary=salary,
                location="Remote",
                date_posted=date_posted,
            )
        except Exception as e:
            logger.warning(f"[{self.source_name}] Failed to parse item: {e} | item={item}")
            return None
