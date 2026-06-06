"""
CareerOps AI — Arbeitnow API scraper.
API docs: https://www.arbeitnow.com/api/job-board-api
Free, no auth required. Returns paginated JSON (100 jobs/page).
Returns all job types (remote flag surfaced in location field). Description is HTML — stripped to plain text.
"""

import logging
from datetime import datetime, timezone

from scrapers.base_scraper import BaseAPIScraper, RawJob, build_cv_keywords, is_relevant, is_english_job, strip_html

logger = logging.getLogger(__name__)

_API_URL = "https://www.arbeitnow.com/api/job-board-api"


class ArbeitnowScraper(BaseAPIScraper):
    source_name = "Arbeitnow"
    api_url = _API_URL

    async def scrape(self) -> list[RawJob]:
        seen_urls: set[str] = set()
        jobs: list[RawJob] = []
        cv_keywords = build_cv_keywords()
        if cv_keywords:
            logger.info(f"[{self.source_name}] CV keywords active: {sorted(cv_keywords)[:8]}...")

        page = 1
        while True:
            try:
                data = await self.fetch_json(self.api_url, params={"page": page})
            except Exception as e:
                logger.error(f"[{self.source_name}] API request failed at page {page}: {e}")
                break

            listings = data.get("data", [])
            if not listings:
                break

            for item in listings:
                job = self._parse_item(item)
                if job and job.url not in seen_urls and is_relevant(job.title, job.company, cv_keywords) and is_english_job(job.title, job.raw_jd_text):
                    seen_urls.add(job.url)
                    jobs.append(job)

            # Stop if no next page link
            if not data.get("links", {}).get("next"):
                break

            page += 1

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

            raw_location = (item.get("location") or "").strip()
            is_remote = item.get("remote", False)
            if raw_location and is_remote:
                location = f"{raw_location} (Remote)"
            elif is_remote:
                location = "Remote"
            else:
                location = raw_location or "On-site"
            tags = item.get("tags") or []
            salary = next((t for t in tags if "$" in t or "€" in t or "£" in t), "")

            # created_at is epoch timestamp
            epoch = item.get("created_at")
            date_posted = (
                datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")
                if epoch else ""
            )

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
