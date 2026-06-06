"""
CareerOps AI — Pydantic v2 models for all LLM-structured outputs.
Every AI call must return data validated against one of these models.
"""

from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ── CV Parsing ─────────────────────────────────────────────────────────────

class ParsedCV(BaseModel):
    """Structured output from the CV parsing agent."""

    skills: list[str] = Field(
        default_factory=list,
        description="Technical and soft skills extracted from the CV",
    )
    job_titles: list[str] = Field(
        default_factory=list,
        description="Job titles / roles the candidate has held or targets",
    )
    years_of_experience: int = Field(
        default=0,
        description="Estimated total years of professional experience",
    )
    education: list[str] = Field(
        default_factory=list,
        description="Degrees, certifications, and institutions",
    )
    summary: str = Field(
        default="",
        description="2–3 sentence professional summary extracted from the CV",
    )

    @field_validator("skills", "job_titles", "education", mode="before")
    @classmethod
    def ensure_list(cls, v):
        if isinstance(v, str):
            return [v]
        return v or []

    @field_validator("years_of_experience", mode="before")
    @classmethod
    def clamp_years(cls, v):
        try:
            return max(0, int(v))
        except (TypeError, ValueError):
            return 0


# ── Job Scoring ────────────────────────────────────────────────────────────

class ScoringResult(BaseModel):
    """Structured output from the scoring agent for a single job."""

    fit_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall fit score 0–100 based on CV vs job description",
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Skills from the CV that appear or are implied in the JD",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Skills required by the JD that are absent from the CV",
    )
    reasoning: str = Field(
        ...,
        description="One concise sentence explaining the score",
    )

    @field_validator("fit_score", mode="before")
    @classmethod
    def clamp_score(cls, v):
        try:
            return max(0, min(100, int(v)))
        except (TypeError, ValueError):
            return 0

    @field_validator("matched_skills", "missing_skills", mode="before")
    @classmethod
    def ensure_list(cls, v):
        return v if isinstance(v, list) else []


# ── Company Research ───────────────────────────────────────────────────────

class CompanyBrief(BaseModel):
    """Structured output from the research agent for a single company."""

    what_they_build: str = Field(
        default="",
        description="1–2 sentences on the company's product or service",
    )
    team_size: str = Field(
        default="Unknown",
        description="Estimated team size, e.g. '50–200 employees'",
    )
    funding_stage: str = Field(
        default="Unknown",
        description="Funding stage if found, e.g. 'Series B', 'Bootstrapped'",
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Technology signals found in job listings or website",
    )
    recent_news: list[str] = Field(
        default_factory=list,
        description="2–3 recent news snippets or notable facts",
    )
    employee_sentiment: str = Field(
        default="",
        description="Brief summary of employee reviews if available",
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Any concerns found: layoffs, poor reviews, legal issues, etc.",
    )

    @field_validator("tech_stack", "recent_news", "red_flags", mode="before")
    @classmethod
    def ensure_list(cls, v):
        return v if isinstance(v, list) else []


# ── Cover Letter ───────────────────────────────────────────────────────────

class CoverLetter(BaseModel):
    """Structured output from the writer agent."""

    content: str = Field(
        ...,
        description="Full cover letter text, ready to copy-paste",
    )
    word_count: int = Field(
        default=0,
        description="Word count of the cover letter",
    )

    def model_post_init(self, __context) -> None:
        if self.word_count == 0 and self.content:
            self.word_count = len(self.content.split())


# ── Gap Report Summary ─────────────────────────────────────────────────────

class GapReportSummary(BaseModel):
    """LLM-generated plain-English summary of the skills gap chart."""

    summary: str = Field(
        ...,
        description="2–3 sentence plain-English insight about the top missing skills",
    )
    top_skill: str = Field(
        default="",
        description="The single most impactful missing skill to close",
    )
    opportunity_unlock: str = Field(
        default="",
        description="Estimated % of additional opportunities if top skill is learned",
    )
