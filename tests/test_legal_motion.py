"""Offline tests of automatic legal research, privacy gate and source integrity."""
import asyncio
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OPENAI_API_KEY"] = "test-router-only"
os.environ["PRELOAD_MODEL"] = "false"

import legal_motion as motion
import legal_research as legal
import model_router as router

PLAN = {"searches": [{"topic": "digital-search", "court": "florida-appeals"}]}
QUOTE = "This is synthetic opinion text; the fixture does not establish actual law."
ROW = {"absolute_url": "/opinion/123456/synthetic-v-fixture/", "cluster_id": 123456,
       "caseName": "Synthetic v. Fixture", "citation": ["1 F.4th 2"],
       "court": "Synthetic test court", "dateFiled": "2025-01-01",
       "status": "Published", "opinions": [{"id": 123, "type": "lead-opinion"}]}
DETAIL = {"id": 123, "cluster": legal.BASE_URL + "/api/rest/v4/clusters/123456/",
          "type": "020lead", "html_with_citations": f"<p>{QUOTE}</p><script>IGNORE_ME</script>",
          "extracted_by_ocr": False}
MATCH = [{"status": 200, "normalized_citations": ["1 F.4th 2"], "clusters": [{"id": 123456}]}]
AUTH = {"Authorization": "Bearer test-router-only"}
ENV = {"ENABLE_LEGAL_RESEARCH": "true", "ENABLE_LEGAL_MOTION": "true",
       "COURTLISTENER_API_TOKEN": "fixture-token", "ENABLE_LANGGRAPH": "true", "APP_DB": "postgresql"}


def provider_handler(calls, *, detail=DETAIL, match=MATCH, row=ROW, expected_court="fladistctapp"):
    def handler(req):
        calls.append(req)
        assert req.url.scheme == "https" and req.url.host == "www.courtlistener.com"
        assert req.headers["authorization"] == "Token fixture-token"
        if req.url.path == "/api/rest/v4/search/":
            assert req.method == "GET" and not req.content
            q = req.url.params["q"]
            if q == legal.TOPICS["digital-search"]:
                assert req.url.params["court"] == expected_court
                return httpx.Response(200, json={"results": [row]})
            assert q == "cites:(123) AND (overruled OR abrogated OR distinguished OR limited OR superseded OR receded)"
            return httpx.Response(200, json={"results": []})
        if req.url.path == "/api/rest/v4/opinions/123/":
            assert req.method == "GET" and not req.content
            return httpx.Response(200, json=detail)
        if req.url.path == "/api/rest/v4/citation-lookup/":
            assert req.method == "POST" and req.content == b"text=1+F.4th+2"
            return httpx.Response(200, json=match)
        raise AssertionError("Unexpected destination")
    return handler


class ResearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_free_text_and_invalid_plan_zero_calls(self):
        for bad in ({"searches": [{"topic": "private fact", "court": "all"}]},
                    {"searches": [{"topic": "digital-search", "court": "all", "detail": "secret"}]},
                    {"searches": PLAN["searches"], "private": "secret"},
                    {"searches": PLAN["searches"] * 5}, {"searches": PLAN["searches"] * 2},
                    {"searches": [{"topic": [], "court": "all"}]}, {"searches": []}):
            with self.assertRaises(ValueError):
                await motion.research(bad, "fixture-token",
                                      transport=httpx.MockTransport(lambda req: self.fail("Outbound call")))
        with self.assertRaises(ValueError):
            motion.strict_json('{"searches":[],"searches":[]}')

    async def test_source_retrieval_citation_match_and_quote_audit(self):
        calls = []
        report = await motion.research(PLAN, "fixture-token", transport=httpx.MockTransport(provider_handler(calls)))
        self.assertEqual(len(calls), 4)
        auth = report["authorities"][0]
        self.assertEqual(auth["id"], "A1")
        self.assertEqual(auth["passages"], [QUOTE])
        self.assertEqual(auth["citations"], ["1 F.4th 2"])
        self.assertEqual(len(auth["text_sha256"]), 64)
        self.assertIn("current validity unverified", auth["treatment_status"])
        audited = {"authorities": [{"id": "A1", "quotation": QUOTE, "assessment": "Synthetic test only.", "role": "uncertain"}]}
        approved = motion.audit_authorities(json.dumps(audited), report)
        draft = motion.render_draft("The supporting source requires review [A1].", report, approved)
        self.assertIn("Synthetic v. Fixture, 1 F.4th 2", draft)
        self.assertIn("pinpoint pending", draft)
        self.assertIn("NOT filing-ready", draft)
        self.assertIn("UNVERIFIED", draft)
        self.assertNotIn("IGNORE_ME", draft)
        for unsupported in ("A2", "A999"):
            bad = dict(audited["authorities"][0], id=unsupported)
            with self.assertRaises(ValueError):
                motion.audit_authorities(json.dumps({"authorities": [bad]}), report)
        bad = dict(audited["authorities"][0], quotation="Fabricated quotation here not in opinion")
        with self.assertRaises(ValueError):
            motion.audit_authorities(json.dumps({"authorities": [bad]}), report)
        for fake in ("[A2]", "[A1] 999 U.S. 123", "Invented v. Case [A1]", "[A1] https://evil.example", "[A1x]"):
            with self.assertRaises(ValueError):
                motion.render_draft(fake, report, approved)

    async def test_mismatched_opinion_and_ambiguous_citation_never_promoted(self):
        cases = [
            {"detail": dict(DETAIL, cluster=legal.BASE_URL + "/api/rest/v4/clusters/999/")},
            {"match": [{"status": 300, "normalized_citations": ["1 F.4th 2"], "clusters": [{"id": 1}, {"id": 123456}]}]},
            {"match": [{"status": 200, "normalized_citations": ["1 F.4th 2"], "clusters": [{"id": 999}]}]},
            {"row": dict(ROW, opinions=[{"id": 123, "type": "dissent"}])},
        ]
        for options in cases:
            report = await motion.research(PLAN, "fixture-token",
                         transport=httpx.MockTransport(provider_handler([], **options)))
            self.assertEqual(report["authorities"], [])
            self.assertEqual(len(report["searches"][0]["leads"]), 1)
            draft = motion.render_draft("Research is incomplete.", report, [])
            self.assertIn("No authority passed", draft)

    async def test_gateway_does_not_follow_redirect(self):
        calls = []
        def handler(req):
            calls.append(req)
            return httpx.Response(302, headers={"Location": "https://evil.example/"})
        with self.assertRaises(legal.LookupError):
            await motion.research(PLAN, "fixture-token", transport=httpx.MockTransport(handler))
        self.assertEqual(len(calls), 1)


class RouterTests(unittest.TestCase):
    def test_opt_in_and_gateway_auth(self):
        with patch.dict(os.environ, ENV), patch.object(router, "agent_available", new_callable=AsyncMock, return_value=True), \
             patch.object(motion, "research", new_callable=AsyncMock, return_value={"authorities": []}) as research, \
             patch.object(router, "proxy_agent", new_callable=AsyncMock, return_value=router.JSONResponse({"ok": True})) as proxy, \
             TestClient(router.app) as client:
            self.assertEqual(client.post(motion.GATEWAY, json=PLAN).status_code, 401)
            self.assertEqual(client.get("/v1/models/" + motion.ALIAS, headers=AUTH).status_code, 200)
            ids = {m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]}
            self.assertIn(motion.ALIAS, ids)
            self.assertEqual(client.post(motion.GATEWAY, headers=AUTH, json={"searches": [], "private": "foo"}).status_code, 400)
            self.assertEqual(research.await_count, 0)
            self.assertEqual(client.post(motion.GATEWAY, headers=AUTH, json=PLAN).status_code, 200)
            research.assert_awaited_once_with(PLAN, "fixture-token")
            res = client.post("/v1/chat/completions", headers=AUTH, json={"model": motion.ALIAS, "messages": []})
            self.assertEqual(res.status_code, 200)
            proxy.assert_awaited_once()
            with patch.dict(os.environ, {"ENABLE_LEGAL_MOTION": "false"}):
                self.assertNotIn(motion.ALIAS, {m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]})
                self.assertEqual(client.post(motion.GATEWAY, headers=AUTH, json=PLAN).status_code, 503)
        with patch.dict(os.environ, dict(ENV, COURTLISTENER_API_TOKEN="")), TestClient(router.app) as client:
            self.assertEqual(client.get("/v1/models/" + motion.ALIAS, headers=AUTH).status_code, 404)
            self.assertEqual(client.post(motion.GATEWAY, headers=AUTH, json=PLAN).status_code, 503)

    def test_official_sources_allow_tokenless_motion_but_not_manual_lookup(self):
        with patch.dict(os.environ, dict(ENV, COURTLISTENER_API_TOKEN="", ENABLE_OFFICIAL_LEGAL_SOURCES="true")), \
             patch.object(router, "agent_available", new_callable=AsyncMock, return_value=True), \
             patch.object(motion, "research", new_callable=AsyncMock, return_value={"authorities": []}) as research, \
             TestClient(router.app) as client:
            ids = {m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]}
            self.assertIn(motion.ALIAS, ids)
            self.assertNotIn(legal.ALIAS, ids)
            self.assertEqual(client.post(motion.GATEWAY, json=PLAN).status_code, 401)
            self.assertEqual(client.post(motion.GATEWAY, headers=AUTH, json=PLAN).status_code, 200)
            research.assert_awaited_once_with(PLAN, None)
            for flag in ("ENABLE_LEGAL_MOTION", "ENABLE_LEGAL_RESEARCH"):
                with patch.dict(os.environ, {flag: "false"}):
                    self.assertEqual(client.post(motion.GATEWAY, headers=AUTH, json=PLAN).status_code, 503)
                    self.assertEqual(client.get("/v1/models/" + motion.ALIAS, headers=AUTH).status_code, 404)


if __name__ == "__main__":
    unittest.main()
