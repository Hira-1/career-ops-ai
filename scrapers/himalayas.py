"""
CareerOps AI — Himalayas API scraper.
API docs: https://himalayas.app/jobs/api
Free, no auth required, returns paginated JSON.
"""

import logging

from scrapers.base_scraper import BaseAPIScraper, RawJob, build_cv_keywords, is_relevant

logger = logging.getLogger(__name__)

# Himalayas returns up to 100 jobs per page
_API_URL = "https://himalayas.app/jobs/api"
_PAGE_LIMIT = 100


class HimalayasScraper(BaseAPIScraper):
    source_name = "Himalayas"
    api_url = _API_URL

    async def scrape(self) -> list[RawJob]:
        jobs: list[RawJob] = []
        offset = 0
        cv_keywords = build_cv_keywords()
        if cv_keywords:
            logger.info(f"[{self.source_name}] CV keywords active: {sorted(cv_keywords)[:8]}...")

        while True:
            try:
                data = await self.fetch_json(
                    self.api_url,
                    params={"limit": _PAGE_LIMIT, "offset": offset},
                )
            except Exception as e:
                logger.error(f"[{self.source_name}] API request failed at offset {offset}: {e}")
                break

            listings = data.get("jobs", [])
            if not listings:
                break

            for item in listings:
                job = self._parse_item(item)
                if job and is_relevant(job.title, job.company, cv_keywords):
                    jobs.append(job)

            # If fewer results than the page limit, we've reached the end
            if len(listings) < _PAGE_LIMIT:
                break

            offset += _PAGE_LIMIT

        return jobs

    def _parse_item(self, item: dict) -> RawJob | None:
        try:
            title = (item.get("title") or "").strip()
            company = (item.get("company", {}) or {}).get("name") or (item.get("companyName") or "").strip()
            url = (item.get("applicationLink") or item.get("url") or "").strip()

            if not title or not company or not url:
                return None

            # Build JD text from available fields
            jd_parts = []
            if item.get("description"):
                jd_parts.append(item["description"])
            if item.get("requirements"):
                jd_parts.append("Requirements: " + item["requirements"])
            if item.get("responsibilities"):
                jd_parts.append("Responsibilities: " + item["responsibilities"])

            raw_jd = " ".join(jd_parts).strip() or f"{title} at {company}"

            # Salary
            salary_parts = []
            if item.get("salaryCurrencySymbol") and item.get("salaryMin"):
                salary_parts.append(
                    f"{item['salaryCurrencySymbol']}{item['salaryMin']}"
                    + (f"–{item['salaryCurrencySymbol']}{item['salaryMax']}" if item.get("salaryMax") else "")
                )
            salary = " ".join(salary_parts)

            # Location
            location_parts = []
            if item.get("locationRestrictions"):
                location_parts = item["locationRestrictions"] if isinstance(item["locationRestrictions"], list) else [item["locationRestrictions"]]
            location = ", ".join(location_parts) if location_parts else "Remote"

            date_posted = (item.get("createdAt") or "")[:10]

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
            logger.warning(f"[{self.source_name}] Failed to parse job item: {e} | item={item}")
            return None
