"""
CareerOps AI — Central configuration.
All constants and defaults live here. Override via .env where supported.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "careerops.db"

# ── OpenAI ─────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Model routing — cheap model for high-frequency calls, full model for quality
SCORING_MODEL = "gpt-4o-mini"
RESEARCH_MODEL = "gpt-4o-mini"
WRITER_MODEL = "gpt-4o"
GAP_SUMMARY_MODEL = "gpt-4o-mini"

# ── Score Thresholds ────────────────────────────────────────────────────────
SHORTLIST_THRESHOLD = int(os.getenv("SHORTLIST_THRESHOLD", 65))
COVER_LETTER_THRESHOLD = int(os.getenv("COVER_LETTER_THRESHOLD", 70))

# ── Scraper Settings ────────────────────────────────────────────────────────
SCRAPER_MIN_DELAY = 3.0   # seconds between page requests
SCRAPER_MAX_DELAY = 5.0
PLAYWRIGHT_TIMEOUT = 30_000  # ms

# Max words of JD text to send to LLM (token control)
JD_MAX_WORDS = 1500

# Max words of crawled company content to send to LLM
COMPANY_CONTENT_MAX_WORDS = 1200

# ── Job Sources ──────────────────────────────────────────────────────────────
SOURCES = {
    "weworkremotely": {
        "name": "We Work Remotely",
        "url": "https://weworkremotely.com",
        "type": "playwright",
    },
    "remotive": {
        "name": "Remotive",
        "url": "https://remotive.com/api/remote-jobs",
        "type": "api",
    },
    "himalayas": {
        "name": "Himalayas",
        "url": "https://himalayas.app/jobs/api",
        "type": "api",
    },
    "jobicy": {
        "name": "Jobicy",
        "url": "https://jobicy.com/api/v2/remote-jobs",
        "type": "api",
    },
    "arbeitnow": {
        "name": "Arbeitnow",
        "url": "https://www.arbeitnow.com/api/job-board-api",
        "type": "api",
    },
    "remoteok": {
        "name": "RemoteOK",
        "url": "https://remoteok.com/api",
        "type": "api",
    },
    "workingnomads": {
        "name": "WorkingNomads",
        "url": "https://www.workingnomads.com/api/exposed_jobs/",
        "type": "api",
    },
}

# ── Application Status Options ───────────────────────────────────────────────
APPLICATION_STATUSES = [
    "Discovered",
    "Applied",
    "Interview",
    "Offer",
    "Rejected",
]

# ── Company Research ─────────────────────────────────────────────────────────
# Queries target official website, Glassdoor, LinkedIn, Crunchbase, tech blogs
COMPANY_SEARCH_QUERIES = [
    '"{company}" official website about company overview',
    '"{company}" glassdoor reviews employees work culture tech stack',
    '"{company}" crunchbase linkedin funding employees 2024 2025',
]
DDGS_MAX_RESULTS = 5   # DuckDuckGo results per query

# Domains that reliably contain company metadata
COMPANY_METADATA_DOMAINS = [
    "glassdoor.com", "crunchbase.com", "linkedin.com",
]

# About/info page path candidates to try on company websites
COMPANY_ABOUT_PATHS = ["/about", "/about-us", "/company", "/team"]
