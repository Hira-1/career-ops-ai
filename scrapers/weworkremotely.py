"""
CareerOps AI — We Work Remotely Playwright scraper.

RPA flow:
  1. Navigate to /jobs (all listings — no hardcoded category)
  2. Extract all job cards (title + company visible without visiting detail pages)
  3. Pre-filter cards by keyword overlap with CV job titles + top skills
     → Only visit detail pages for cards that look relevant to this user
  4. Fetch full JD text only for pre-filtered matches
  5. Rate-limit between detail page requests (3–5s)

CV keywords are passed in at runtime from the parsed CV — no hardcoded
fields, titles, or industries.
"""

import asyncio
import logging
from playwright.async_api import Page, Error as PlaywrightError

from scrapers.base_scraper import BaseScraper, RawJob, build_cv_keywords, is_relevant

logger = logging.getLogger(__name__)

BASE_URL = "https://weworkremotely.com"
LISTINGS_URL = f"{BASE_URL}/jobs"

# Max detail pages to fetch after pre-filtering
MAX_DETAIL_PAGES = 10

_build_cv_keywords = build_cv_keywords
_is_relevant = is_relevant


class WeWorkRemotelyScraper(BaseScraper):
    source_name = "We Work Remotely"
    base_url = BASE_URL

    async def scrape(self) -> list[RawJob]:
        jobs: list[RawJob] = []
        page = await self.new_page()

        # Build keyword set from CV once before scraping
        cv_keywords = _build_cv_keywords()
        if cv_keywords:
            logger.info(f"[{self.source_name}] CV keywords for pre-filter: {sorted(cv_keywords)[:10]}...")
        else:
            logger.info(f"[{self.source_name}] No CV found — fetching all listings")

        try:
            all_cards = await self._scrape_listing_cards(page)
        except Exception as e:
            logger.error(f"[{self.source_name}] Failed to scrape listings page: {e}")
            await page.close()
            return []

        # Pre-filter by keyword overlap — avoids visiting irrelevant detail pages
        relevant = [c for c in all_cards if _is_relevant(c["title"], c["company"], cv_keywords)]
        logger.info(
            f"[{self.source_name}] {len(all_cards)} cards found → "
            f"{len(relevant)} pass CV pre-filter → visiting up to {MAX_DETAIL_PAGES} detail pages"
        )

        total = min(len(relevant), MAX_DETAIL_PAGES)
        for i, listing in enumerate(relevant[:MAX_DETAIL_PAGES], 1):
            logger.info(f"[{self.source_name}] [{i}/{total}] Fetching JD: {listing['title']} @ {listing['company']}")
            try:
                jd_text = await self._scrape_job_detail(page, listing["url"])
                await self.rate_limit()
            except PlaywrightError as e:
                logger.warning(f"[{self.source_name}] Playwright error (skipping): {e}")
                continue  # skip jobs that redirect externally or close the page
            except Exception as e:
                logger.warning(f"[{self.source_name}] Failed to get JD for {listing['url']}: {e}")
                jd_text = f"{listing['title']} at {listing['company']}"

            jobs.append(RawJob(
                source=self.source_name,
                title=listing["title"],
                company=listing["company"],
                url=listing["url"],
                raw_jd_text=jd_text,
                salary=listing.get("salary", ""),
                location=listing.get("location", "Remote"),
                date_posted=listing.get("date_posted", ""),
            ))

        await page.close()
        logger.info(f"[{self.source_name}] Collected {len(jobs)} jobs")
        return jobs

    async def _scrape_listing_cards(self, page: Page) -> list[dict]:
        """Navigate to /jobs and extract all card data via JS (no element handles held)."""
        await self.goto(page, LISTINGS_URL)
        await page.wait_for_selector("li.new-listing-container", timeout=15000)

        # Extract all card data in one JS call — avoids holding stale element handles
        # across async boundaries which causes "object has been collected" GC errors
        raw_cards: list[dict] = await page.evaluate(f"""
        () => {{
            const BASE_URL = "{BASE_URL}";
            const cards = document.querySelectorAll(
                "li.new-listing-container:not(.listing-ad)"
            );
            const results = [];
            for (const card of cards) {{
                const link = card.querySelector("a.listing-link--unlocked") ||
                             card.querySelector("a[href^='/remote-jobs/']");
                if (!link) continue;
                const href = link.getAttribute("href") || "";
                if (!href.startsWith("/remote-jobs/")) continue;

                const titleEl = card.querySelector(".new-listing__header__title__text");
                const companyEl = card.querySelector(".new-listing__company-name");
                const dateEl = card.querySelector(".new-listing__header__icons__date");
                const tagEls = card.querySelectorAll(".new-listing__categories__category");

                const title = titleEl ? titleEl.innerText.trim() : "";
                const company = companyEl ? companyEl.innerText.trim() : "";
                if (!title || !company) continue;

                const tags = Array.from(tagEls).map(t => t.innerText.trim()).filter(Boolean);
                const salary = tags.find(t => t.includes("$") || t.includes("USD") ||
                                             t.includes("EUR") || t.includes("£")) || "";
                const locationKws = ["Worldwide", "Anywhere", "Remote"];
                const location = tags.find(t => locationKws.some(kw => t.includes(kw))) || "Remote";
                const date_posted = dateEl ? dateEl.innerText.trim() : "";

                results.push({{
                    title, company,
                    url: BASE_URL + href,
                    salary, location, date_posted
                }});
            }}
            return results;
        }}
        """)

        logger.info(f"[{self.source_name}] Found {len(raw_cards)} cards on listings page")
        return raw_cards

    async def _scrape_job_detail(self, page: Page, url: str) -> str:
        """Navigate to a job detail page and extract the full JD text."""
        await page.goto(url, wait_until="domcontentloaded", timeout=20000)
        await asyncio.sleep(1.5)  # brief pause for JS content to settle

        jd_text = ""
        for selector in [
            ".lis-container__job__content__description",
            ".lis-container__job__content",
            ".lis-container__job",
        ]:
            try:
                el = await page.query_selector(selector)
                if el:
                    text = await el.inner_text()
                    if len(text.strip()) > 100:
                        jd_text = text
                        break
            except Exception:
                continue

        # Fallback: full body text
        if not jd_text:
            try:
                jd_text = await page.inner_text("body")
            except Exception:
                pass

        return self.clean_text(jd_text)
