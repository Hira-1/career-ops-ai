"""
CareerOps AI — Scoring Agent
============================
Scores scraped jobs against the uploaded CV using OpenAI gpt-4o-mini.

Token-saving design:
- Only scores UNSCORED jobs (DB-checked before every API call)
- Sends compact CV summary (~60 tokens) not raw CV text (~800 tokens)
- Extracts only requirements/skills from JD, strips boilerplate (~300 tokens)
- Single JSON response object, 1-sentence reason (~40 tokens out)
- Result: ~350-450 tokens per job vs ~2000+ with naive approach

Cost estimate at gpt-4o-mini rates (~$0.15/1M input):
  50 jobs → ~22,500 tokens input → ~$0.003 total
"""

import json
import logging
import re
from dataclasses import dataclass

from openai import OpenAI

from config import OPENAI_API_KEY, SCORING_MODEL, SHORTLIST_THRESHOLD, JD_MAX_WORDS
from database.db import get_unscored_jobs, insert_scored_job, get_cv

logger = logging.getLogger(__name__)

# ── Boilerplate section headers to strip from JDs ──────────────────────────

_BOILERPLATE_PATTERNS = re.compile(
    r"(about (us|the company|our company|ourself)|"
    r"who we are|our (culture|mission|values|story)|"
    r"benefits|perks|what we offer|compensation|salary range|"
    r"equal opportunity|diversity|inclusion|eeo|disability|"
    r"how to apply|application process|interview process|"
    r"why (join|work (at|for|with)) us)",
    re.IGNORECASE,
)


# ── Token-efficient JD extraction ──────────────────────────────────────────

def _extract_jd_core(raw_jd: str, max_words: int = JD_MAX_WORDS) -> str:
    """
    Extract the high-signal sections from a JD (requirements, responsibilities,
    skills) and strip boilerplate (About Us, Benefits, EEO, How to Apply).
    Truncates to max_words to control token usage.
    """
    lines = raw_jd.splitlines()
    kept: list[str] = []
    skip_section = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            skip_section = False
            kept.append("")
            continue

        # Detect boilerplate section header → start skipping
        if _BOILERPLATE_PATTERNS.search(stripped) and len(stripped) < 80:
            skip_section = True
            continue

        # Detect new section header that restores scanning
        if re.match(r"^(requirements?|qualifications?|responsibilities|"
                    r"what you('ll| will) (do|bring)|skills|experience|"
                    r"what we('re| are) looking for|role overview|the role)",
                    stripped, re.IGNORECASE):
            skip_section = False

        if not skip_section:
            kept.append(line)

    text = "\n".join(kept).strip()
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words]) + " ..."
    return text


def _build_cv_summary(cv: dict) -> str:
    """
    Build a compact CV representation for the prompt.
    ~60 tokens vs ~800+ tokens for raw CV text.
    """
    titles = ", ".join(cv.get("job_titles") or [])
    skills = ", ".join(cv.get("skills") or [])
    exp = cv.get("years_of_experience", "?")
    summary = cv.get("summary", "")[:200] if cv.get("summary") else ""
    parts = [
        f"Target roles: {titles}",
        f"Experience: {exp} years",
        f"Skills: {skills}",
    ]
    if summary:
        parts.append(f"Background: {summary}")
    return "\n".join(parts)


# ── Scoring result ──────────────────────────────────────────────────────────

@dataclass
class ScoringResult:
    job_id: int
    fit_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


# ── Scoring Agent ───────────────────────────────────────────────────────────

class ScoringAgent:
    """
    Scores unscored jobs from the DB against the uploaded CV.
    Each job costs ~350-450 tokens (input + output) with gpt-4o-mini.
    """

    _SYSTEM_PROMPT = (
        "You are a recruitment analyst. Given a candidate's profile and a job "
        "description, return a JSON object ONLY (no markdown, no explanation) "
        "with these exact keys:\n"
        '  "score": integer 0-100 (fit percentage)\n'
        '  "matched": array of matched skill strings\n'
        '  "missing": array of missing skill/requirement strings\n'
        '  "reason": one sentence explaining the score\n'
        "Be concise. Focus on technical skills and role relevance."
    )

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=OPENAI_API_KEY)

    def score_job(self, job: dict, cv_summary: str) -> ScoringResult | None:
        """
        Score a single job dict against the CV summary.
        Returns None if the API call fails (job stays unscored, retried next run).
        """
        jd_core = _extract_jd_core(job.get("raw_jd_text") or "")
        if len(jd_core.strip()) < 30:
            jd_core = f"{job['title']} at {job['company']}"

        user_msg = (
            f"CANDIDATE PROFILE:\n{cv_summary}\n\n"
            f"JOB: {job['title']} at {job['company']}\n"
            f"JD (key sections):\n{jd_core}"
        )

        for attempt, max_tok in enumerate([350, 250], start=1):
            try:
                # On retry, shrink JD further to avoid truncation
                if attempt == 2:
                    words = jd_core.split()
                    jd_core = " ".join(words[:300]) + " ..."
                    user_msg = (
                        f"CANDIDATE PROFILE:\n{cv_summary}\n\n"
                        f"JOB: {job['title']} at {job['company']}\n"
                        f"JD (key sections):\n{jd_core}"
                    )

                response = self._client.chat.completions.create(
                    model=SCORING_MODEL,
                    messages=[
                        {"role": "system", "content": self._SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0,
                    max_tokens=max_tok,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content or "{}"
                data = json.loads(raw)

                return ScoringResult(
                    job_id=job["id"],
                    fit_score=max(0, min(100, int(data.get("score", 0)))),
                    matched_skills=[s.strip() for s in data.get("matched", []) if s],
                    missing_skills=[s.strip() for s in data.get("missing", []) if s],
                    reasoning=(data.get("reason") or "")[:500],
                )
            except json.JSONDecodeError:
                if attempt == 1:
                    logger.warning(f"[ScoringAgent] JSON truncated for job {job['id']} — retrying with shorter JD")
                    continue
                logger.error(f"[ScoringAgent] JSON parse failed after retry for job {job['id']} '{job['title']}'")
                return None
            except Exception as e:
                logger.error(f"[ScoringAgent] Failed to score job {job['id']} "
                             f"'{job['title']}': {e}")
                return None
        return None

    def run(self, limit: int = 0) -> list[ScoringResult]:
        """
        Score all unscored jobs in the DB.
        - limit: max jobs to score in this run (0 = all). Use to control costs.
        Returns list of ScoringResult for jobs successfully scored this run.
        """
        cv_row = get_cv()
        if not cv_row:
            logger.warning("[ScoringAgent] No CV in DB — upload a CV before scoring.")
            return []

        cv = cv_row["cv_parsed_json"]
        cv_summary = _build_cv_summary(cv)

        unscored = get_unscored_jobs()
        if limit > 0:
            unscored = unscored[:limit]

        if not unscored:
            logger.info("[ScoringAgent] No unscored jobs found.")
            return []

        logger.info(f"[ScoringAgent] Scoring {len(unscored)} jobs with {SCORING_MODEL} ...")
        results: list[ScoringResult] = []

        for i, job in enumerate(unscored, 1):
            result = self.score_job(job, cv_summary)
            if result:
                insert_scored_job(
                    job_id=result.job_id,
                    fit_score=result.fit_score,
                    matched_skills=result.matched_skills,
                    missing_skills=result.missing_skills,
                    reasoning=result.reasoning,
                )
                results.append(result)
                flag = "✓" if result.fit_score >= SHORTLIST_THRESHOLD else " "
                logger.info(
                    f"  [{i}/{len(unscored)}] {flag} {result.fit_score:>3}/100  "
                    f"{job['title'][:45]:<45} @ {job['company'][:25]}"
                )

        shortlisted = [r for r in results if r.fit_score >= SHORTLIST_THRESHOLD]
        logger.info(
            f"[ScoringAgent] Done. {len(results)} scored, "
            f"{len(shortlisted)} shortlisted (>= {SHORTLIST_THRESHOLD})"
        )
        return results
