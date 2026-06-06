"""
CareerOps AI — CV Parser.

Flow:
  1. PyMuPDF extracts raw text from the uploaded PDF (free, no API).
  2. OpenAI gpt-4o-mini parses the raw text into structured ParsedCV JSON.
  3. Result is validated by Pydantic and stored in SQLite cv_store table.

The OpenAI call happens only once per CV upload — result is cached in DB.
"""

import json
import logging
import re
from pathlib import Path

import fitz  # PyMuPDF
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from config import OPENAI_API_KEY, SCORING_MODEL
from database.db import save_cv, get_cv
from models.schemas import ParsedCV

logger = logging.getLogger(__name__)

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


# ── PDF Text Extraction (free, no API) ────────────────────────────────────

def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract plain text from a PDF using PyMuPDF.
    Returns the raw text string.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"CV file not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported. Got: {path.suffix}")

    doc = fitz.open(str(path))
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    doc.close()

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError("PDF appears to be empty or image-only (no extractable text).")

    cleaned = _clean_pdf_text(full_text)
    logger.info(f"Extracted {len(full_text)} chars → cleaned to {len(cleaned)} chars from {path.name}")
    return cleaned


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    """
    Extract plain text from PDF bytes.
    Returns cleaned text string.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    doc.close()

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError("PDF appears to be empty or image-only (no extractable text).")

    cleaned = _clean_pdf_text(full_text)
    logger.info(f"Extracted {len(full_text)} chars → cleaned to {len(cleaned)} chars from uploaded PDF")
    return cleaned


def _clean_pdf_text(raw: str) -> str:
    """
    Clean raw PDF-extracted text without losing any real content.

    Strategy (no truncation):
    - Collapse 3+ consecutive blank lines into 2 (PDF layout artifact)
    - Remove lines that are purely decorative (dashes, dots, underscores)
    - Strip trailing whitespace per line
    - Normalize unicode whitespace characters to standard space
    - Preserve ALL words, sentences, and sections intact
    """
    # Normalize unicode whitespace (non-breaking spaces, em spaces, etc.)
    text = re.sub(r"[\u00a0\u2002\u2003\u2009\u200b]", " ", raw)

    # Normalize Windows line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip trailing whitespace from each line
    lines = [line.rstrip() for line in text.split("\n")]

    # Remove purely decorative lines (lines with only dashes, dots, underscores, pipes, =)
    lines = [
        line for line in lines
        if not re.fullmatch(r"[\-\_\=\.\|\*\s]{3,}", line)
    ]

    # Collapse 3+ consecutive blank lines into exactly 2
    cleaned_lines = []
    blank_count = 0
    for line in lines:
        if line.strip() == "":
            blank_count += 1
            if blank_count <= 2:
                cleaned_lines.append(line)
        else:
            blank_count = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


# ── OpenAI Structured Parse ────────────────────────────────────────────────

_PARSE_SYSTEM_PROMPT = """You are a CV parsing assistant. Extract structured information from the CV text provided.
Return ONLY valid JSON matching this exact schema — no markdown, no explanation:

{
  "skills": ["list of technical and soft skills"],
  "job_titles": ["list of job titles held or targeted"],
  "years_of_experience": <integer>,
  "education": ["degrees, certifications, institutions"],
  "summary": "2-3 sentence professional summary"
}

Rules:
- skills: include programming languages, frameworks, tools, methodologies, soft skills
- job_titles: include both current/past titles and any target roles mentioned
- years_of_experience: estimate from work history dates; use 0 if unclear
- education: include degree name + institution on one line each
- summary: synthesize the candidate's profile in 2-3 sentences"""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _call_openai_parse(cv_text: str) -> ParsedCV:
    """Call OpenAI to parse CV text into structured JSON. Retries up to 3 times."""
    client = _get_client()
    response = client.chat.completions.create(
        model=SCORING_MODEL,
        messages=[
            {"role": "system", "content": _PARSE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Parse this CV:\n\n{cv_text}"},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw_json = response.choices[0].message.content
    parsed_dict = json.loads(raw_json)
    return ParsedCV(**parsed_dict)


# ── Public API ─────────────────────────────────────────────────────────────

def parse_cv_from_path(pdf_path: str | Path) -> dict:
    """
    Parse a CV PDF from a file path.
    Extracts text, calls OpenAI, validates with Pydantic, stores in DB.
    Returns the parsed CV dict.
    """
    raw_text = extract_text_from_pdf(pdf_path)
    return _parse_and_store(raw_text)


def parse_cv_from_bytes(pdf_bytes: bytes) -> dict:
    """
    Parse a CV PDF from bytes (e.g., from file upload).
    Extracts text, calls OpenAI, validates with Pydantic, stores in DB.
    Returns the parsed CV dict.
    """
    raw_text = extract_text_from_bytes(pdf_bytes)
    return _parse_and_store(raw_text)


def _parse_and_store(raw_text: str) -> dict:
    """Shared logic: OpenAI parse → Pydantic validate → store in DB → return dict."""
    logger.info("Sending CV text to OpenAI for structured parsing...")
    parsed: ParsedCV = _call_openai_parse(raw_text)
    parsed_dict = parsed.model_dump()

    row_id = save_cv(raw_text, parsed_dict)
    logger.info(f"CV parsed and stored (row id={row_id}). "
                f"Skills found: {len(parsed_dict['skills'])}, "
                f"Experience: {parsed_dict['years_of_experience']} years")
    return parsed_dict


def get_parsed_cv() -> dict | None:
    """
    Return the currently stored parsed CV dict, or None if no CV uploaded yet.
    Does NOT make any API call — reads from DB only.
    """
    cv_row = get_cv()
    if cv_row is None:
        return None
    return cv_row["cv_parsed_json"]


def get_cv_skills_set() -> set[str]:
    """
    Return the CV's skills as a lowercase set for fast keyword matching.
    Used by the pre-filter to avoid unnecessary scoring API calls.
    """
    parsed = get_parsed_cv()
    if not parsed:
        return set()
    return {s.lower().strip() for s in parsed.get("skills", [])}
