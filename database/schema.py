"""
CareerOps AI — SQLite schema definitions.
All CREATE TABLE statements and initial PRAGMA setup live here.
"""

PRAGMAS = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
"""

CREATE_JOBS = """
CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source       TEXT    NOT NULL,
    title        TEXT    NOT NULL,
    company      TEXT    NOT NULL,
    url          TEXT    NOT NULL UNIQUE,
    salary       TEXT,
    location     TEXT,
    date_posted  TEXT,
    date_scraped TEXT    NOT NULL,
    raw_jd_text  TEXT,
    seen         INTEGER NOT NULL DEFAULT 0
);
"""

CREATE_SCORED_JOBS = """
CREATE TABLE IF NOT EXISTS scored_jobs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    fit_score       INTEGER NOT NULL,
    matched_skills  TEXT    NOT NULL DEFAULT '[]',
    missing_skills  TEXT    NOT NULL DEFAULT '[]',
    reasoning       TEXT,
    company_brief   TEXT,
    cover_letter    TEXT,
    status          TEXT    NOT NULL DEFAULT 'Discovered',
    date_applied    TEXT,
    notes           TEXT    DEFAULT '',
    scored_at       TEXT    NOT NULL
);
"""

CREATE_CV_STORE = """
CREATE TABLE IF NOT EXISTS cv_store (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    cv_text        TEXT    NOT NULL,
    cv_parsed_json TEXT    NOT NULL,
    uploaded_at    TEXT    NOT NULL
);
"""

CREATE_GAP_REPORTS = """
CREATE TABLE IF NOT EXISTS gap_reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    report_json  TEXT    NOT NULL,
    generated_at TEXT    NOT NULL
);
"""

ALL_TABLES = [CREATE_JOBS, CREATE_SCORED_JOBS, CREATE_CV_STORE, CREATE_GAP_REPORTS]
