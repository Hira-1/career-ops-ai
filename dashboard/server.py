"""CareerOps AI — Flask API + HTML dashboard server."""
import sys, json, subprocess, logging

logging.basicConfig(level=logging.INFO)
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, request, send_from_directory, Response
from database.db import (
    init_db, get_stats, get_all_scored_jobs, get_shortlisted_jobs,
    get_latest_gap_report, get_cv, save_cv, update_scored_job_status,
    update_notes, save_cover_letter
)
from config import SHORTLIST_THRESHOLD

app = Flask(__name__, static_folder=str(Path(__file__).parent), static_url_path="")
init_db()

# ── Serve the HTML dashboard ────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(str(Path(__file__).parent), "index.html")

# ── API: dashboard data (all in one call for speed) ─────────────────────────
@app.route("/api/data")
def api_data():
    stats   = get_stats()
    all_jobs = get_all_scored_jobs()
    gap_raw  = get_latest_gap_report()
    cv_row   = get_cv()

    # enrich with full details (company_brief, cover_letter, notes, salary, date_posted)
    try:
        full = get_shortlisted_jobs(0)          # threshold=0 → all
        full_map = {r["scored_id"]: r for r in full}
    except Exception:
        full_map = {}

    jobs_out = []
    sc = {}
    for j in all_jobs:
        sid  = j["scored_id"]
        status = j.get("status") or "Discovered"
        sc[status] = sc.get(status, 0) + 1
        full_j = full_map.get(sid, {})
        jobs_out.append({
            "id":             j["id"],
            "scored_id":      sid,
            "title":          j.get("title", ""),
            "company":        j.get("company", ""),
            "url":            j.get("url", ""),
            "location":       j.get("location", ""),
            "source":         j.get("source", ""),
            "salary":         full_j.get("salary", ""),
            "date_posted":    full_j.get("date_posted", ""),
            "fit_score":      j.get("fit_score", 0),
            "matched_skills": j.get("matched_skills", []),
            "missing_skills": j.get("missing_skills", []),
            "reasoning":      j.get("reasoning", ""),
            "status":         status,
            "notes":          full_j.get("notes", "") or "",
            "cover_letter":   full_j.get("cover_letter", "") or "",
            "company_brief":  full_j.get("company_brief") or {},
            "raw_jd_text":    full_j.get("raw_jd_text", ""),
            "shortlisted":    j.get("fit_score", 0) >= SHORTLIST_THRESHOLD,
        })

    sln = sum(1 for j in all_jobs if j["fit_score"] >= SHORTLIST_THRESHOLD)
    scores = [j["fit_score"] for j in all_jobs]
    top_score = max(scores, default=0)
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0

    cv_info = {}
    if cv_row:
        p = cv_row.get("cv_parsed_json") or {}
        cv_info = {
            "uploaded_at": (cv_row.get("uploaded_at") or "")[:16].replace("T", " "),
            "summary":     p.get("summary", ""),
            "skills":      p.get("skills", []),
            "job_titles":  p.get("job_titles", []),
            "years_of_experience": p.get("years_of_experience", 0),
            "education":   p.get("education", []),
        }

    # collect unique sources from actual jobs
    sources = sorted({j.get("source","").capitalize() for j in all_jobs if j.get("source")})

    return jsonify({
        "stats":     {**stats, "shortlisted": sln, "top_score": top_score, "avg_score": avg_score},
        "jobs":      jobs_out,
        "gap":       gap_raw or {},
        "cv":        cv_info,
        "pipeline":  sc,
        "threshold": SHORTLIST_THRESHOLD,
        "sources":   sources,
    })

# ── API: update job status ───────────────────────────────────────────────────
@app.route("/api/status", methods=["POST"])
def api_status():
    d = request.json or {}
    update_scored_job_status(d["scored_id"], d["status"])
    return jsonify({"ok": True})

# ── API: save notes ──────────────────────────────────────────────────────────
@app.route("/api/notes", methods=["POST"])
def api_notes():
    d = request.json or {}
    update_notes(d["scored_id"], d["notes"])
    return jsonify({"ok": True})

# ── API: generate cover letter ───────────────────────────────────────────────
@app.route("/api/cover_letter", methods=["POST"])
def api_cover_letter():
    d = request.json or {}
    scored_id = d["scored_id"]
    try:
        from agents.cover_letter_agent import CoverLetterAgent
        letter = CoverLetterAgent().generate(scored_id)
        save_cover_letter(scored_id, letter)
        return jsonify({"ok": True, "cover_letter": letter})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# ── API: run pipeline ────────────────────────────────────────────────────────
@app.route("/api/pipeline", methods=["POST"])
def api_pipeline():
    try:
        logger = logging.getLogger(__name__)
        r = subprocess.run(
            [sys.executable, "-m", "pipeline.runner"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300
        )
        if r.returncode == 0:
            return jsonify({"ok": True, "output": r.stdout[-500:]})
        logger.error("Pipeline STDERR: %s", r.stderr[-2000:])
        logger.error("Pipeline STDOUT: %s", r.stdout[-1000:])
        return jsonify({"ok": False, "error": r.stderr[-500:] or "Pipeline exited with non-zero code"}), 500
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# ── API: regenerate gap report ───────────────────────────────────────────────
@app.route("/api/regen_gap", methods=["POST"])
def api_regen_gap():
    try:
        from agents.gap_report_agent import GapReportAgent
        GapReportAgent().run(force=True)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# ── API: upload CV ───────────────────────────────────────────────────────────
@app.route("/api/upload_cv", methods=["POST"])
def api_upload_cv():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file"}), 400
    f = request.files["file"]
    try:
        from parsers.cv_parser import parse_cv_from_bytes
        from database.db import wipe_job_data
        parse_cv_from_bytes(f.read())
        wipe_job_data()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=5000, debug=True, use_reloader=False)
