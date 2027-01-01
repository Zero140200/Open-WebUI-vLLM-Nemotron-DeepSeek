"""Offline legal-lookup tests: no token, network, GPU, or private records."""
import asyncio
import datetime as dt
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["OPENAI_API_KEY"] = "test-router-only"
os.environ["PRELOAD_MODEL"] = "false"
os.environ["ENABLE_LANGGRAPH"] = "false"
import legal_research as legal
import model_router as router

FAKE = {
    "count": 1,
    "results": [{
        "absolute_url": "/opinion/123456/synthetic-v-fixture/",
        "caseName": "Synthetic v. Fixture",
        "citation": ["1 F.4th 2"],
        "court": "Synthetic test court",
        "dateFiled": "2025-01-02",
        "status": "Published",
        "opinions": [{"snippet": "SECRET_SYNTHETIC_SNIPPET_NOT_FORWARDED"}],
    }],
}
AUTH = {"Authorization": "Bearer test-router-only"}
ENABLED = {"ENABLE_LEGAL_RESEARCH": "true", "COURTLISTENER_API_TOKEN": "fake-test-token"}


def payload(text, **extra):
    return {"model": legal.ALIAS, "messages": [{"role": "user", "content": text}], **extra}


class ParserTest(unittest.TestCase):
    def test_catalog_and_topic(self):
        self.assertIsNone(legal.parse_request(payload(legal.CATALOG_COMMAND)))
        p = legal.parse_request(payload("PUBLIC LEGAL SEARCH: rule-3850 florida-appeals recent"))
        params = legal.params_for(p, today=dt.date(2026, 12, 29))
        self.assertEqual(params["court"], "fladistctapp")
        self.assertEqual(params["type"], "o")
        self.assertIn("dateFiled:[2024-12-29 TO 2026-12-29]", params["q"])
        self.assertIn(legal.TOPICS["rule-3850"], params["q"])
        c = legal.parse_request(payload("PUBLIC LEGAL CITATION: 466 u.s. 668"))
        self.assertEqual(c.query, 'citation:"466 U.S. 668"')
        self.assertNotIn("court", legal.params_for(c))

    def test_deny_arbitrary_mixed_and_injected_text(self):
        for value in (
            "Find case law", "PUBLIC LEGAL SEARCH: unlimited free text",
            "PUBLIC LEGAL SEARCH: rule-3850\nPRIVATE_SYNTHETIC_TEXT",
            "PUBLIC LEGAL SEARCH: rule-3850 florida-fourth PRIVATE",
            "PUBLIC LEGAL SEARCH: rule-3850 https://invalid.example",
            " PUBLIC LEGAL SEARCH: rule-3850",
            "PUBLIC LEGAL CITATION: 466 U.S. 668 confidential",
            "PUBLIC LEGAL CITATION: 123-456-789",
            "PUBLIC LEGAL SEARCH: rule-3850\u200b",
            "PUBLIC LEGAL SEARCH: rule-3850 " + "A"*120,
        ):
            with self.subTest(value=value), self.assertRaises(legal.LookupError):
                legal.parse_request(payload(value))
        for extra in ({"files": ["synthetic"]}, {"tools": [{"type": "function"}]},
                      {"attachments": ["synthetic"]}, {"web_search": True},
                      {"knowledge": ["synthetic"]}):
            with self.assertRaises(legal.LookupError):
                legal.parse_request(payload("PUBLIC LEGAL SEARCH: rule-3850", **extra))
        for messages in (
            [{"role": "assistant", "content": "PUBLIC LEGAL SEARCH: rule-3850"}],
            [{"role": "user", "content": "private history"}, {"role": "user", "content": legal.CATALOG_COMMAND}],
            [{"role": "user", "content": [{"type": "text", "text": legal.CATALOG_COMMAND}]}],
            [{"role": "user", "content": legal.CATALOG_COMMAND, "images": ["fake"]}],
        ):
            with self.assertRaises(legal.LookupError):
                legal.parse_request({"model": legal.ALIAS, "messages": messages})

    def test_ignored_system_is_never_query_data(self):
        data = payload("PUBLIC LEGAL SEARCH: suppression")
        data["messages"].insert(0, {"role": "system", "content": "PRIVATE_SYNTHETIC_CONTEXT"})
        self.assertEqual(legal.params_for(legal.parse_request(data))["q"], legal.TOPICS["suppression"])


class HTTPTest(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_destination_and_no_extra_data(self):
        called = []
        def handler(req):
            called.append(req)
            self.assertEqual(req.method, "GET")
            self.assertEqual(str(req.url.copy_with(query=None)), legal.SEARCH_URL)
            self.assertEqual(req.headers["authorization"], "Token fake-test-token")
            self.assertEqual(dict(req.url.params), {"type": "o", "q": legal.TOPICS["digital-search"],
                                                   "court": "fladistctapp"})
            self.assertEqual(req.content, b"")
            return httpx.Response(200, json=FAKE)
        data = payload("PUBLIC LEGAL SEARCH: digital-search florida-appeals",
                       metadata={"private": "PRIVATE_SYNTHETIC_METADATA"})
        data["messages"].insert(0, {"role": "system", "content": "PRIVATE_SYNTHETIC_CONTEXT"})
        result = await legal.fetch_cases(legal.parse_request(data), "fake-test-token",
                                         transport=httpx.MockTransport(handler))
        self.assertEqual(result, FAKE)
        self.assertEqual(len(called), 1)

    async def test_provider_failure_and_redirect_no_leak(self):
        lookup = legal.parse_request(payload("PUBLIC LEGAL SEARCH: rule-3850"))
        for status, expected in ((401, 502), (403, 502), (429, 429), (302, 502), (500, 502)):
            called = []
            def handler(req):
                called.append(req)
                return httpx.Response(status, headers={"Location": "https://invalid.example/"},
                                      text="SYNTHETIC_SECRET_BODY")
            with self.assertRaises(legal.LookupError) as err:
                await legal.fetch_cases(lookup, "fake-test-token", transport=httpx.MockTransport(handler))
            self.assertEqual(err.exception.status, expected)
            self.assertEqual(len(called), 1)
            self.assertNotIn("SYNTHETIC_SECRET_BODY", str(err.exception))
            self.assertNotIn("fake-test-token", str(err.exception))

    async def test_bad_schema_non_json_and_size_limit(self):
        lookup = legal.parse_request(payload("PUBLIC LEGAL SEARCH: rule-3850"))
        bad = [httpx.Response(200, json={"detail": "secret"}),
               httpx.Response(200, json={"results": ["bad"]}),
               httpx.Response(200, text="not JSON"),
               httpx.Response(200, headers={"Content-Type": "application/json"}, content=b"x"*100)]
        with patch.object(legal, "MAX_BODY", 64):
            for resp in bad:
                with self.assertRaises(legal.LookupError) as err:
                    await legal.fetch_cases(lookup, "fake-test-token",
                                            transport=httpx.MockTransport(lambda _: resp))
                self.assertEqual(err.exception.status, 502)

    def test_render_links_untrusted_metadata_and_no_snippet(self):
        bad = dict(FAKE["results"][0], absolute_url="https://evil.invalid/tracking")
        bad2 = dict(FAKE["results"][0], absolute_url="/opinion/12/slug/",
                    caseName='<img src="https://evil.invalid/p"> [click](https://evil.invalid/)',
                    status="Unknown\n# pretend verified")
        data = {"results": [bad, bad2] + FAKE["results"] * 12}
        answer = legal.render_results(data, legal.Lookup("public", "florida-fourth"))
        self.assertIn("UNVERIFIED RESEARCH LEADS", answer)
        self.assertIn("florida-appeals", answer)
        self.assertIn("Displayed 8 result(s)", answer)
        self.assertIn("https://www.courtlistener.com/opinion/123456/synthetic-v-fixture/", answer)
        self.assertNotIn("evil.invalid", answer)
        self.assertNotIn("<img", answer)
        self.assertNotIn("SECRET_SYNTHETIC_SNIPPET", answer)
        empty = legal.render_results({"results": []}, legal.Lookup("public"))
        self.assertIn("does not establish", empty)


class RouterTest(unittest.TestCase):
    def test_default_off_and_no_provider_calls(self):
        with patch.dict(os.environ, {"ENABLE_LEGAL_RESEARCH": "false", "COURTLISTENER_API_TOKEN": "test"}), \
             patch.object(legal, "fetch_cases", new_callable=AsyncMock) as api, TestClient(router.app) as client:
            self.assertNotIn(legal.ALIAS, {m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]})
            self.assertEqual(client.get("/v1/models/" + legal.ALIAS, headers=AUTH).status_code, 404)
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH,
                                         json=payload(legal.CATALOG_COMMAND)).status_code, 503)
            self.assertEqual(api.await_count, 0)

    def test_opt_in_auth_catalog_rejection_and_streaming(self):
        with patch.dict(os.environ, ENABLED), \
             patch.object(legal, "fetch_cases", new_callable=AsyncMock, return_value=FAKE) as api, \
             patch.object(router.worker, "ensure", side_effect=AssertionError("No GPU model should load")), \
             TestClient(router.app) as client:
            self.assertEqual(client.get("/v1/models").status_code, 401)
            ids = {m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]}
            self.assertEqual(ids, {"deepseek", "nemotron", "qwen", legal.ALIAS})
            self.assertEqual(client.get("/v1/models/" + legal.ALIAS, headers=AUTH).status_code, 200)
            url = "/v1/chat/completions"
            self.assertEqual(client.post(url, json=payload(legal.CATALOG_COMMAND)).status_code, 401)
            text = client.post(url, headers=AUTH, json=payload(legal.CATALOG_COMMAND)).json()
            self.assertIn(legal.SEARCH_PREFIX, text["choices"][0]["message"]["content"])
            rejected = client.post(url, headers=AUTH, json=payload("PUBLIC LEGAL SEARCH: rule-3850\nprivate"))
            self.assertEqual(rejected.status_code, 400)
            self.assertEqual(client.post("/v1/completions", headers=AUTH, json=payload(legal.CATALOG_COMMAND)).status_code, 400)
            self.assertEqual(api.await_count, 0)
            answer = client.post(url, headers=AUTH, json=payload("PUBLIC LEGAL SEARCH: rule-3850 florida-appeals"))
            self.assertEqual(answer.status_code, 200)
            self.assertIn("UNVERIFIED RESEARCH LEADS", answer.json()["choices"][0]["message"]["content"])
            with client.stream("POST", url, headers=AUTH, json=payload("PUBLIC LEGAL CITATION: 466 U.S. 668", stream=True)) as response:
                self.assertEqual(response.status_code, 200)
                raw = response.read().decode()
                self.assertIn("data: [DONE]", raw)
                events = [json.loads(line[6:]) for line in raw.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                self.assertEqual(events[0]["choices"][0]["delta"]["role"], "assistant")
                self.assertIn("UNVERIFIED RESEARCH LEADS", events[1]["choices"][0]["delta"]["content"])
                self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(api.await_count, 2)

    def test_missing_token_no_discovery_and_startup_privacy_defaults(self):
        for token in ("", "REPLACE_WITH_PRIVATE_TOKEN", "has whitespace"):
            with patch.dict(os.environ, {"ENABLE_LEGAL_RESEARCH": "true", "COURTLISTENER_API_TOKEN": token}):
                self.assertIsNone(legal.configured_token())
        startup = (ROOT / "start.sh").read_text()
        self.assertIn("ENABLE_WEB_SEARCH=false", startup)
        self.assertIn("ENABLE_DIRECT_CONNECTIONS=false", startup)
        self.assertIn("unset COURTLISTENER_API_TOKEN", startup)
        self.assertIn('COURTLISTENER_API_TOKEN="$legal_lookup_token" /opt/webui/bin/python -m uvicorn model_router:app', startup)
        self.assertIn('"COURTLISTENER_API_TOKEN"}}', (ROOT / "model_router.py").read_text())


if __name__ == "__main__":
    unittest.main()
