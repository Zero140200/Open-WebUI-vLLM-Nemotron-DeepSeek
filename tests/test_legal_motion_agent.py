"""Actual LangGraph flow with synthetic responses; no external research or GPU."""
import asyncio
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_service as agent
import legal_motion as motion

PLAN = {"searches": [{"topic": "rule-3850", "court": "florida-appeals"}]}
PRIVATE = "PRIVATE_SYNTHETIC_RECORD_SENTINEL"
QUOTE = "Synthetic source text for reproducible citation validation only."
REPORT = {"retrieved_utc": "2027-01-01T00:00:00Z", "searches": [
    {"topic": "rule-3850", "court": "florida-appeals", "retrieved": 1, "leads": []}],
    "authorities": [{"id": "A1", "name": "Synthetic v. Fixture", "citations": ["1 F.4th 2"],
                    "court": "Synthetic Court", "date": "2025-01-01", "status": "Published",
                    "url": "https://www.courtlistener.com/opinion/1234/example/",
                    "opinion_type": "lead-opinion", "passages": [QUOTE], "ocr": False,
                    "text_sha256": "0"*64, "full_text_in_model": True,
                    "treatment_status": "unverified", "treatment_leads": []}]}
AUDIT = {"authorities": [{"id": "A1", "quotation": QUOTE, "assessment": "Synthetic fixture.", "role": "uncertain"}]}
REQUEST = {"request": {"transcript": PRIVATE, "final_tokens": 4096, "model": motion.ALIAS}}


class GraphTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_sequence_and_private_plan_boundary(self):
        calls = []

        async def model(alias, prompt, budget, *, stage):
            self.assertIn(PRIVATE, prompt)
            calls.append((alias, stage))
            if stage == "legal-plan":
                return json.dumps(PLAN)
            if stage == "legal-audit":
                self.assertIn(QUOTE, prompt)
                return json.dumps(AUDIT)
            self.assertIn(QUOTE, prompt)
            return "A provisional argument [A1]."

        async def research(plan):
            self.assertEqual(plan, PLAN)
            self.assertNotIn(PRIVATE, json.dumps(plan))
            calls.append(("router", "discover"))
            return REPORT

        graph = agent.compile_motion_graph(None, model, research)
        result = await graph.ainvoke(REQUEST)
        self.assertIn("Synthetic v. Fixture, 1 F.4th 2", result["final"]["text"])
        self.assertEqual(calls, [("nemotron", "legal-plan"), ("router", "discover"),
                                 ("qwen", "legal-audit"), ("deepseek", "legal-draft")])

    async def test_unsafe_plan_no_research(self):
        async def model(*args, **kwargs):
            return json.dumps({"searches": [{"topic": PRIVATE, "court": "all"}]})
        async def research(plan):
            self.fail("Invalid plan reached research")
        with self.assertRaises(agent.WorkflowError):
            await agent.compile_motion_graph(None, model, research).ainvoke(REQUEST)

    async def test_fake_quote_stops_before_drafting(self):
        async def model(alias, prompt, budget, *, stage):
            if stage == "legal-plan":
                return json.dumps(PLAN)
            if stage == "legal-audit":
                return json.dumps({"authorities": [dict(AUDIT["authorities"][0], quotation="Invented and unsupported opinion quote")]})
            self.fail("Draft ran after failed audit")
        async def research(plan):
            return REPORT
        with self.assertRaises(agent.WorkflowError):
            await agent.compile_motion_graph(None, model, research).ainvoke(REQUEST)


if __name__ == "__main__":
    unittest.main()
