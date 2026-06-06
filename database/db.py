"""
CareerOps AI — Database connection helper and query functions.
All database access goes through this module.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

from config import DB_PATH
from database.schema import ALL_TABLES, PRAGMAS


# ── Connection ─────────────────────────────────────────────────────────────

@contextmanager
def get_conn():
    """Context manager that yields a WAL-mode SQLite connection."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(PRAGMAS)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all tables if they don't exist. Safe to call on every startup."""
    with get_conn() as conn:
        for statement in ALL_TABLES:
            conn.execute(statement)


# ── CV Store ───────────────────────────────────────────────────────────────

def save_cv(cv_text: str, cv_parsed: dict) -> int:
    """Insert (or replace) the user's CV. Returns the new row id."""
    with get_conn() as conn:
        conn.execute("DELETE FROM cv_store")
        cur = conn.execute(
            "INSERT INTO cv_store (cv_text, cv_parsed_json, uploaded_at) VALUES (?, ?, ?)",
            (cv_text, json.dumps(cv_parsed), _now()),
        )
        return cur.lastrowid


def get_cv() -> Optional[dict]:
    """Return the latest CV row as a dict, or None if not uploaded."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM cv_store ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["cv_parsed_json"] = json.loads(result["cv_parsed_json"])
        return result


# ── Jobs ───────────────────────────────────────────────────────────────────

def wipe_job_data() -> None:
    """Delete all jobs, scored_jobs, and gap_reports. Called on new CV upload."""
    with get_conn() as conn:
        conn.execute("DELETE FROM scored_jobs")
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM gap_reports")


def job_exists(url: str) -> bool:
    """Return True if a job with this URL is already in the database."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM jobs WHERE url = ?", (url,)
        ).fetchone()
        return row is not None


def update_job_jd(url: str, raw_jd_text: str, salary: str = "", location: str = "") -> None:
    """Update the JD text (and optionally salary/location) for an existing job."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE jobs SET raw_jd_text = ?, salary = COALESCE(NULLIF(?, ''), salary), "
            "location = COALESCE(NULLIF(?, ''), location) WHERE url = ?",
            (raw_jd_text, salary, location, url),
        )


def insert_job(
    source: str,
    title: str,
    company: str,
    url: str,
    raw_jd_text: str,
    salary: str = "",
    location: str = "",
    date_posted: str = "",
) -> int:
    """Insert a new job listing. Returns the new row id."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO jobs
                (source, title, company, url, salary, location,
                 date_posted, date_scraped, raw_jd_text, seen)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (source, title, company, url, salary, location, date_posted, _now(), raw_jd_text),
        )
        return cur.lastrowid


def get_unscored_jobs() -> list[dict]:
    """Return all jobs that have not yet been scored."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT j.* FROM jobs j
            LEFT JOIN scored_jobs s ON s.job_id = j.id
            WHERE s.id IS NULL
            ORDER BY j.id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_jobs() -> list[dict]:
    """Return all jobs."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


# ── Scored Jobs ────────────────────────────────────────────────────────────

def insert_scored_job(
    job_id: int,
    fit_score: int,
    matched_skills: list[str],
    missing_skills: list[str],
    reasoning: str,
) -> int:
    """Insert a scoring result for a job. Returns the new row id."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO scored_jobs
                (job_id, fit_score, matched_skills, missing_skills,
                 reasoning, status, scored_at)
            VALUES (?, ?, ?, ?, ?, 'Discovered', ?)
            """,
            (
                job_id,
                fit_score,
                json.dumps(matched_skills),
                json.dumps(missing_skills),
                reasoning,
                _now(),
            ),
        )
        return cur.lastrowid


def get_shortlisted_jobs(threshold: int) -> list[dict]:
    """Return scored jobs at or above the given threshold, joined with job details."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                j.id, j.source, j.title, j.company, j.url,
                j.salary, j.location, j.date_posted, j.raw_jd_text,
                s.id AS scored_id, s.fit_score, s.matched_skills,
                s.missing_skills, s.reasoning, s.company_brief,
                s.cover_letter, s.status, s.date_applied, s.notes, s.scored_at
            FROM scored_jobs s
            JOIN jobs j ON j.id = s.job_id
            WHERE s.fit_score >= ?
            ORDER BY s.fit_score DESC
            """,
            (threshold,),
        ).fetchall()
        results = []
        for r in rows:
            row = dict(r)
            row["matched_skills"] = json.loads(row["matched_skills"])
            row["missing_skills"] = json.loads(row["missing_skills"])
            row["company_brief"] = (
                json.loads(row["company_brief"]) if row["company_brief"] else None
            )
            results.append(row)
        return results


def update_scored_job_status(scored_id: int, status: str, date_applied: str = "") -> None:
    """Update the application status for a scored job."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE scored_jobs SET status = ?, date_applied = ? WHERE id = ?",
            (status, date_applied or None, scored_id),
        )


def save_company_brief(scored_id: int, company_brief: dict) -> None:
    """Store a generated company brief against a scored job."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE scored_jobs SET company_brief = ? WHERE id = ?",
            (json.dumps(company_brief), scored_id),
        )


def save_cover_letter(scored_id: int, cover_letter: str) -> None:
    """Store a generated cover letter against a scored job."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE scored_jobs SET cover_letter = ? WHERE id = ?",
            (cover_letter, scored_id),
        )


def update_notes(scored_id: int, notes: str) -> None:
    """Update the free-text notes for an application."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE scored_jobs SET notes = ? WHERE id = ?",
            (notes, scored_id),
        )


def get_company_brief_cached(company: str) -> Optional[dict]:
    """
    Return existing company brief for a company name if already researched.
    Avoids duplicate research API calls for the same company.
    """
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT s.company_brief
            FROM scored_jobs s
            JOIN jobs j ON j.id = s.job_id
            WHERE LOWER(j.company) = LOWER(?)
              AND s.company_brief IS NOT NULL
            LIMIT 1
            """,
            (company,),
        ).fetchone()
        if row and row["company_brief"]:
            return json.loads(row["company_brief"])
        return None


def get_all_scored_jobs() -> list[dict]:
    """Return all scored jobs joined with job details (no score threshold)."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT j.id, j.title, j.company, j.url, j.location, j.source,
                   s.id AS scored_id, s.fit_score, s.matched_skills,
                   s.missing_skills, s.reasoning, s.status, s.scored_at
            FROM scored_jobs s
            JOIN jobs j ON j.id = s.job_id
            ORDER BY s.fit_score DESC
            """
        ).fetchall()
        results = []
        for r in rows:
            row = dict(r)
            row["matched_skills"] = json.loads(row["matched_skills"])
            row["missing_skills"] = json.loads(row["missing_skills"])
            results.append(row)
        return results


# ── Gap Report ─────────────────────────────────────────────────────────────

def save_gap_report(report: dict) -> int:
    """Persist a gap report JSON to DB. Returns new row id."""
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO gap_reports (report_json, generated_at) VALUES (?, ?)",
            (json.dumps(report), _now()),
        )
        return cur.lastrowid


def get_latest_gap_report() -> Optional[dict]:
    """Return the most recently generated gap report, or None."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT report_json FROM gap_reports ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            return json.loads(row["report_json"])
        return None


def get_missing_skills_frequency(threshold: int, since_date: str = "") -> list[dict]:
    """
    Count frequency of each missing skill across all shortlisted jobs.
    Returns list of {skill, count} sorted descending.
    """
    rows = get_shortlisted_jobs(threshold)
    counts: dict[str, int] = {}
    for r in rows:
        if since_date and r.get("scored_at", "") < since_date:
            continue
        for skill in r["missing_skills"]:
            skill_lower = skill.lower().strip()
            counts[skill_lower] = counts.get(skill_lower, 0) + 1
    return sorted(
        [{"skill": k, "count": v} for k, v in counts.items()],
        key=lambda x: x["count"],
        reverse=True,
    )


# ── Stats ──────────────────────────────────────────────────────────────────

def get_stats() -> dict:
    """Return high-level counts for dashboard display."""
    with get_conn() as conn:
        total_jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        total_scored = conn.execute("SELECT COUNT(*) FROM scored_jobs").fetchone()[0]
        total_applied = conn.execute(
            "SELECT COUNT(*) FROM scored_jobs WHERE status = 'Applied'"
        ).fetchone()[0]
        total_interviews = conn.execute(
            "SELECT COUNT(*) FROM scored_jobs WHERE status = 'Interview'"
        ).fetchone()[0]
        has_cv = conn.execute("SELECT COUNT(*) FROM cv_store").fetchone()[0] > 0
    return {
        "total_jobs": total_jobs,
        "total_scored": total_scored,
        "total_applied": total_applied,
        "total_interviews": total_interviews,
        "has_cv": has_cv,
    }


# ── Helpers ────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
