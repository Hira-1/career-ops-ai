"""
Tests for agents/research_agent.py

Unit tests (no API/network):
  - _search_company fallback on DDGS error
  - _summarise JSON parsing from mocked response
  - run() skips jobs already having a brief
  - run() deduplicates same company across multiple jobs

Integration test (real network + OpenAI):
  - Researches companies for the first 2 shortlisted jobs
"""

import json
import os
import pytest
from unittest.mock import MagicMock, patch


# ── Unit tests ─────────────────────────────────────────────────────────────

class TestSearchCompany:
    def test_returns_string(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        with patch("agents.research_agent.DDGS") as MockDDGS:
            MockDDGS.return_value.__enter__.return_value.text.return_value = [
                {"title": "Acme Corp", "body": "Acme builds automation software."}
            ]
            from agents.research_agent import CompanyResearchAgent
            agent = CompanyResearchAgent.__new__(CompanyResearchAgent)
            corpus, website_url = agent._search_company("Acme Corp")
        assert "Acme" in corpus
        assert isinstance(corpus, str)
        assert isinstance(website_url, str)

    def test_handles_ddgs_error_gracefully(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        with patch("agents.research_agent.DDGS") as MockDDGS:
            MockDDGS.return_value.__enter__.return_value.text.side_effect = Exception("Rate limited")
            from agents.research_agent import CompanyResearchAgent
            agent = CompanyResearchAgent.__new__(CompanyResearchAgent)
            corpus, website_url = agent._search_company("Some Company")
        assert corpus == ""
        assert website_url == ""


class TestSummarise:
    def test_parses_valid_response(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.research_agent.OPENAI_API_KEY", "sk-fake")
        brief_data = {
            "description": "Acme builds RPA tools.",
            "tech_stack": ["Python", "UiPath"],
            "culture": "Remote-first, fast-paced.",
            "funding": "Series B",
            "red_flags": [],
        }
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps(brief_data)

        with patch("agents.research_agent.OpenAI") as MockOpenAI:
            MockOpenAI.return_value.chat.completions.create.return_value = mock_response
            from agents.research_agent import CompanyResearchAgent
            agent = CompanyResearchAgent()

        result = agent._summarise("Acme Corp", "Acme Corp is a great company.")
        assert result is not None
        assert result["description"] == "Acme builds RPA tools."
        assert "Python" in result["tech_stack"]
        assert result["company"] == "Acme Corp"

    def test_empty_corpus_returns_none(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        with patch("agents.research_agent.OpenAI"):
            from agents.research_agent import CompanyResearchAgent
            agent = CompanyResearchAgent.__new__(CompanyResearchAgent)
        result = agent._summarise("Acme", "")
        assert result is None


class TestRunDeduplication:
    def test_skips_jobs_with_existing_brief(self, monkeypatch):
        """Jobs that already have a company_brief should be skipped."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setattr("agents.research_agent.OPENAI_API_KEY", "sk-fake")

        fake_jobs = [
            {"scored_id": 1, "company": "Acme", "company_brief": {"description": "exists"}},
            {"scored_id": 2, "company": "Acme", "company_brief": None},
        ]

        with patch("agents.research_agent.OpenAI"), \
             patch("agents.research_agent.get_shortlisted_jobs", return_value=fake_jobs), \
             patch("agents.research_agent.get_company_brief_cached", return_value=None), \
             patch("agents.research_agent.save_company_brief") as mock_save, \
             patch.object(__import__("agents.research_agent", fromlist=["CompanyResearchAgent"])
                          .CompanyResearchAgent, "_search_company", return_value=("some snippets", "")), \
             patch.object(__import__("agents.research_agent", fromlist=["CompanyResearchAgent"])
                          .CompanyResearchAgent, "_summarise",
                          return_value={"company": "Acme", "description": "ok"}):
            from agents.research_agent import CompanyResearchAgent
            agent = CompanyResearchAgent()
            results = agent.run()

        # Only job 2 (no brief) should be researched
        assert len(results) == 1
        assert results[0]["scored_id"] == 2


# ── Integration test ────────────────────────────────────────────────────────

@pytest.mark.integration
class TestResearchAgentIntegration:
    def test_research_shortlisted_companies(self):
        """
        Researches up to 2 shortlisted companies (limits network + API spend).
        Verifies brief fields and DB persistence.
        """
        import config
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set")

        from database.db import init_db, get_shortlisted_jobs
        from agents.research_agent import CompanyResearchAgent

        init_db()
        shortlisted = get_shortlisted_jobs(65)
        if not shortlisted:
            pytest.skip("No shortlisted jobs in DB — run pipeline first")

        # Deduplicate by company name - one job per unique company without a brief (max 2)
        from database.db import save_company_brief
        seen_companies: set[str] = set()
        need_research: list[dict] = []
        for j in shortlisted:
            if not j.get("company_brief") and j["company"] not in seen_companies:
                seen_companies.add(j["company"])
                need_research.append(j)
            if len(need_research) == 2:
                break
        if not need_research:
            pytest.skip("All shortlisted jobs already have company briefs")

        print(f"\n  Researching {len(need_research)} unique companies ...")

        agent = CompanyResearchAgent()
        for job in need_research:
            brief = agent.research_company(job["company"])
            if brief:
                # Save for every scored job sharing this company name
                for j in shortlisted:
                    if j["company"] == job["company"]:
                        save_company_brief(j["scored_id"], brief)

            print(f"\n  Company : {job['company']}")
            if brief:
                print(f"     Description : {brief.get('description', '')}")
                tech = ", ".join(brief.get("tech_stack", [])) or "N/A (non-tech)"
                print(f"     Tech stack  : {tech}")
                print(f"     Culture     : {brief.get('culture', '')}")
                print(f"     Funding     : {brief.get('funding', '')}")
                if brief.get("website"):
                    print(f"     Website     : {brief.get('website')}")
                if brief.get("red_flags"):
                    print(f"     Red flags   : {', '.join(brief['red_flags'])}")
            else:
                print("     (no brief generated)")

        # Verify at least one brief was saved
        refreshed = get_shortlisted_jobs(65)
        briefs_in_db = [j for j in refreshed if j.get("company_brief")]
        assert len(briefs_in_db) > 0, "At least one brief should be saved in DB"

        for job in briefs_in_db[:2]:
            brief = job["company_brief"]
            assert "description" in brief
            assert "tech_stack" in brief
            assert isinstance(brief["tech_stack"], list)
