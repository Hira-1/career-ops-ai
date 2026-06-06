"""
CareerOps AI — Cover Letter Agent
====================================
Generates a tailored cover letter for a specific job ON DEMAND.

Design:
- Uses gpt-4o (WRITER_MODEL) for high-quality output
- Pulls: job title, company, JD text, CV summary, company brief
- Builds a compact prompt (~1200 tokens) → ~400 token output
- Saves result to scored_jobs.cover_letter column
- Called from dashboard button — NOT run automatically

Token cost per letter: ~1600 tokens ≈ $0.008 (gpt-4o)

Usage:
    from agents.cover_letter_agent import CoverLetterAgent
    agent = CoverLetterAgent()
    letter = agent.generate(scored_id=3)   # returns letter text
"""

import logging

from openai import OpenAI

from config import OPENAI_API_KEY, WRITER_MODEL, JD_MAX_WORDS
from database.db import get_shortlisted_jobs, save_cover_letter, get_cv
from agents.scoring_agent import _build_cv_summary, _extract_jd_core
from config import SHORTLIST_THRESHOLD

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert career coach writing a tailored cover letter. "
    "Write in a professional but warm tone. "
    "Structure: 1 opening paragraph (why this role + company), "
    "2 body paragraphs (specific skills/achievements matching the JD), "
    "1 closing paragraph (call to action). "
    "Length: 280-350 words. No generic filler. "
    "Do NOT include date, address headers, or 'Dear Hiring Manager' — start directly with the first paragraph. "
    "Output ONLY the letter body, nothing else."
)


class CoverLetterAgent:
    """
    Generates on-demand cover letters for shortlisted jobs.
    Each letter is personalised using the JD, CV, and company brief.
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=OPENAI_API_KEY)

    def generate(self, scored_id: int, save: bool = True) -> str | None:
        """
        Generate a cover letter for the job identified by scored_id.
        Saves to DB unless save=False.
        Returns the letter text, or None on failure.
        """
        # Load all shortlisted jobs and find the one matching scored_id
        all_jobs = get_shortlisted_jobs(0)  # 0 threshold = get all scored
        job = next((j for j in all_jobs if j["scored_id"] == scored_id), None)
        if not job:
            logger.error(f"[CoverLetter] scored_id={scored_id} not found in scored_jobs")
            return None

        # Check if already generated
        if job.get("cover_letter"):
            logger.info(f"[CoverLetter] Cover letter already exists for scored_id={scored_id}")
            return job["cover_letter"]

        # Load CV
        cv_row = get_cv()
        if not cv_row:
            logger.error("[CoverLetter] No CV found in DB — upload a CV first")
            return None

        cv_summary = _build_cv_summary(cv_row.get("cv_parsed_json", {}))

        # Build JD core (truncated)
        jd_core = _extract_jd_core(job.get("raw_jd_text") or "")
        if len(jd_core.split()) > JD_MAX_WORDS:
            jd_core = " ".join(jd_core.split()[:JD_MAX_WORDS])

        # Company brief (optional but enriches the letter)
        brief = job.get("company_brief") or {}
        company_context = ""
        if brief:
            parts = []
            if brief.get("description"):
                parts.append(f"Company overview: {brief['description']}")
            if brief.get("culture"):
                parts.append(f"Culture: {brief['culture']}")
            if brief.get("tech_stack"):
                parts.append(f"Tech stack: {', '.join(brief['tech_stack'])}")
            company_context = "\n".join(parts)

        # Build prompt
        user_msg = (
            f"Job: {job['title']} at {job['company']}\n"
            f"Location: {job.get('location', 'Remote')}\n\n"
            f"CANDIDATE CV SUMMARY:\n{cv_summary}\n\n"
            f"JOB DESCRIPTION (key sections):\n{jd_core}\n"
        )
        if company_context:
            user_msg += f"\nCOMPANY CONTEXT:\n{company_context}\n"

        logger.info(
            f"[CoverLetter] Generating for scored_id={scored_id}: "
            f"{job['title']} @ {job['company']}"
        )

        try:
            response = self._client.chat.completions.create(
                model=WRITER_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.4,
                max_tokens=500,
            )
            letter = (response.choices[0].message.content or "").strip()
            if not letter:
                logger.error(f"[CoverLetter] Empty response for scored_id={scored_id}")
                return None

            if save:
                save_cover_letter(scored_id, letter)
                logger.info(f"[CoverLetter] Saved to DB for scored_id={scored_id}")

            return letter

        except Exception as e:
            logger.error(f"[CoverLetter] Failed for scored_id={scored_id}: {e}")
            return None

    def regenerate(self, scored_id: int) -> str | None:
        """Force-regenerate a cover letter even if one already exists."""
        # Clear existing then generate fresh
        save_cover_letter(scored_id, "")
        all_jobs = get_shortlisted_jobs(0)
        job = next((j for j in all_jobs if j["scored_id"] == scored_id), None)
        if job:
            job["cover_letter"] = None
        return self.generate(scored_id, save=True)
