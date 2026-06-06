"""
CareerOps AI — Gap Report Agent
=================================
Produces a single market-level gap analysis across ALL scored jobs.

Design:
- NOT per-job (too expensive, not needed)
- Aggregates matched/missing skill counts from the entire scored_jobs table
- Collects top job titles and industry signals from the scored set
- One gpt-4o-mini call → rich market analysis JSON
- Cached to DB (gap_reports table) — only regenerated when new jobs have been scored

Token cost: ~600-800 tokens in, ~400 out ≈ $0.00018 per report

Output JSON fields:
  market_demand    — top skills employers are asking for right now
  your_strengths   — candidate's strongest matching areas
  top_gaps         — skills appearing most in missing_skills
  upskill_recs     — concrete learning recommendations per gap
  market_trends    — 2-3 sentence overview of market direction
  score_summary    — quick stats (avg score, shortlisted %, etc.)

Usage:
    from agents.gap_report_agent import GapReportAgent
    agent = GapReportAgent()
    report = agent.run()
    agent.print_report(report)
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone

from openai import OpenAI

from config import OPENAI_API_KEY, GAP_SUMMARY_MODEL, SHORTLIST_THRESHOLD
from database.db import get_all_scored_jobs, save_gap_report, get_latest_gap_report

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a career strategist. Given aggregated skill data from a job search, "
    "return a JSON object ONLY (no markdown) with exactly these keys:\n"
    '  "market_demand": array of strings — top 8 skills employers want most right now\n'
    '  "your_strengths": array of strings — top 6 skills the candidate already has that match demand\n'
    '  "top_gaps": array of objects with {"skill": str, "priority": "high|medium|low", "reason": str}\n'
    '  "upskill_recs": array of objects with {"skill": str, "resource": str, "effort": str} — max 5\n'
    '  "market_trends": string — 2-3 sentences on current market direction for these roles\n'
    '  "score_summary": string — 1 sentence on overall candidate competitiveness\n'
    "Base everything strictly on the data provided. Be specific, actionable, and concise.\n"
    "IMPORTANT: Do NOT include natural language proficiency (e.g., German, French, Spanish) "
    "as a skill gap or recommendation. Focus exclusively on technical skills, tools, "
    "frameworks, cloud platforms, methodologies, and software engineering practices."
)


class GapReportAgent:
    """
    Generates a market-level gap analysis from all scored jobs.
    Caches result in DB; only regenerates when new jobs have been scored since last report.
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = OpenAI(api_key=OPENAI_API_KEY)

    # ── Data aggregation ───────────────────────────────────────────────────

    def _aggregate(self) -> dict:
        """
        Pull all scored jobs and count skill frequencies from SHORTLISTED jobs only.
        Returns a compact summary dict ready to be sent to the LLM.
        """
        jobs = get_all_scored_jobs()
        if not jobs:
            return {}

        matched_counter: Counter = Counter()
        missing_counter: Counter = Counter()
        titles: Counter = Counter()
        scores: list[int] = []
        shortlisted = 0

        for j in jobs:
            scores.append(j["fit_score"])
            if j["fit_score"] >= SHORTLIST_THRESHOLD:
                shortlisted += 1
                # Only count skills from RELEVANT (shortlisted) jobs
                for s in j.get("matched_skills", []):
                    matched_counter[s.lower().strip()] += 1
                for s in j.get("missing_skills", []):
                    missing_counter[s.lower().strip()] += 1
                titles[j["title"]] += 1

        avg_score = round(sum(scores) / len(scores), 1) if scores else 0

        # Include user's CV skills for LLM context
        from database.db import get_cv
        cv_skills: list[str] = []
        cv = get_cv()
        if cv:
            parsed = cv.get("cv_parsed_json", {})
            if isinstance(parsed, str):
                parsed = json.loads(parsed)
            cv_skills = parsed.get("skills", [])

        return {
            "total_jobs_scored": len(jobs),
            "shortlisted": shortlisted,
            "avg_fit_score": avg_score,
            "top_matched_skills": matched_counter.most_common(12),
            "top_missing_skills": missing_counter.most_common(12),
            "common_job_titles": titles.most_common(6),
            "cv_skills": cv_skills,
        }

    # ── LLM call ──────────────────────────────────────────────────────────

    def _generate(self, agg: dict) -> dict | None:
        """Call gpt-4o-mini once to turn aggregated stats into a market analysis."""
        cv_skills_str = ", ".join(agg.get("cv_skills", [])) or "Not available"
        user_msg = (
            f"Job search data:\n"
            f"  Total jobs scored      : {agg['total_jobs_scored']}\n"
            f"  Shortlisted (>={SHORTLIST_THRESHOLD}%) : {agg['shortlisted']}\n"
            f"  Average fit score      : {agg['avg_fit_score']}%\n\n"
            f"Candidate's skills from CV:\n  {cv_skills_str}\n\n"
            f"Skills matched in relevant (shortlisted) jobs (skill, count):\n"
            + "\n".join(f"  {s}, {c}" for s, c in agg["top_matched_skills"])
            + "\n\nSkills missing most often in relevant jobs (skill, count):\n"
            + "\n".join(f"  {s}, {c}" for s, c in agg["top_missing_skills"])
            + "\n\nCommon job titles in search:\n"
            + "\n".join(f"  {t}" for t, _ in agg["common_job_titles"])
        )

        try:
            response = self._client.chat.completions.create(
                model=GAP_SUMMARY_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                max_tokens=600,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            report = json.loads(raw)
            report["generated_at"] = datetime.now(timezone.utc).isoformat()
            report["stats"] = {
                "total_scored": agg["total_jobs_scored"],
                "shortlisted": agg["shortlisted"],
                "avg_score": agg["avg_fit_score"],
            }
            return report
        except Exception as e:
            logger.error(f"[GapReport] LLM call failed: {e}")
            return None

    # ── Public API ─────────────────────────────────────────────────────────

    def run(self, force: bool = False) -> dict | None:
        """
        Generate (or return cached) gap report.
        force=True regenerates even if a recent report exists.
        """
        if not force:
            cached = get_latest_gap_report()
            if cached:
                logger.info("[GapReport] Using cached report from DB")
                return cached

        logger.info("[GapReport] Aggregating scored jobs ...")
        agg = self._aggregate()
        if not agg:
            logger.warning("[GapReport] No scored jobs found — cannot generate report")
            return None

        logger.info(
            f"[GapReport] Scoring data: {agg['total_jobs_scored']} jobs, "
            f"avg score={agg['avg_fit_score']}, shortlisted={agg['shortlisted']}"
        )
        report = self._generate(agg)
        if report:
            save_gap_report(report)
            logger.info("[GapReport] Report generated and saved to DB")
        return report

    def print_report(self, report: dict) -> None:
        """Pretty-print the gap report to console."""
        sep = "═" * 70
        sep2 = "─" * 70

        print(f"\n{sep}")
        print("  CareerOps AI — Market Gap Report")
        print(sep)

        stats = report.get("stats", {})
        print(f"\n  Jobs scored   : {stats.get('total_scored', '?')}")
        print(f"  Shortlisted   : {stats.get('shortlisted', '?')}")
        print(f"  Average score : {stats.get('avg_score', '?')}%")
        print(f"\n  {report.get('score_summary', '')}")

        print(f"\n{sep2}")
        print("  Market Demand  (skills employers want most)")
        print(sep2)
        for i, skill in enumerate(report.get("market_demand", []), 1):
            print(f"  {i:>2}. {skill}")

        print(f"\n{sep2}")
        print("  Your Strengths  (you already have these)")
        print(sep2)
        for skill in report.get("your_strengths", []):
            print(f"   ✓  {skill}")

        print(f"\n{sep2}")
        print("  Top Skill Gaps  (most frequently missing)")
        print(sep2)
        priority_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}
        for gap in report.get("top_gaps", []):
            icon = priority_icon.get(gap.get("priority", "low"), "•")
            print(f"  {icon}  {gap.get('skill','?')}")
            print(f"       {gap.get('reason','')}")

        print(f"\n{sep2}")
        print("  Upskill Recommendations")
        print(sep2)
        for rec in report.get("upskill_recs", []):
            print(f"  →  {rec.get('skill','?')}")
            print(f"     Resource : {rec.get('resource','')}")
            print(f"     Effort   : {rec.get('effort','')}")

        print(f"\n{sep2}")
        print("  Market Trends")
        print(sep2)
        print(f"  {report.get('market_trends', '')}")

        generated = report.get("generated_at", "")
        if generated:
            print(f"\n  Generated : {generated[:19].replace('T', ' ')} UTC")
        print(f"{sep}\n")
