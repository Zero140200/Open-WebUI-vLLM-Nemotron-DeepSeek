"""Synthetic official-source search fixtures; real PDF extraction; no external network."""
import asyncio
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
import legal_motion as motion
import official_legal as official
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

DATE = __import__("datetime").date.today().year - 1
RECENT = official.COURTS["florida-fourth"][1]
PDF = "https://flcourts-media.flcourts.gov/content/download/12345/opinion/Opinion_2025-1234.pdf"
RULE_PDF = "https://www-media.floridabar.org/uploads/2026/12/Criminal-Procedure-Rules.pdf"
RULE_QUOTE = "This synthetic rule text is a fixture for the public source validation test only."
CASE_QUOTE = "This synthetic opinion discusses ineffective assistance of counsel and postconviction relief for a Rule 3.850 motion."
PLAN = {"searches": [{"topic": "rule-3850", "court": "florida-fourth"}]}
PRIVATE = "PRIVATE_SYNTHETIC_SOURCE_MARKER"


def pdf_bytes(lines):
    writer = PdfWriter()
    for text in lines:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
             NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
        stream = DecodedStreamObject()
        content = "BT /F1 11 Tf 50 700 Td " + " 0 -15 Td ".join("(" + line.replace("(", "\\(").replace(")", "\\)") + ") Tj" for line in text.splitlines()) + " ET"
        stream.set_data(content.encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def handler(calls):
    def answer(req):
        url = str(req.url)
        calls.append(url)
        assert req.method == "GET" and not req.content
        assert "authorization" not in req.headers and "cookie" not in req.headers
        assert PRIVATE not in url
        if url == RECENT:
            return httpx.Response(200, headers=html_headers(), text=f'<table><tr><td><a href="{PDF}">Opinion_2025-1234.pdf</a></td><td>Synthetic v. Fixture</td><td>12/01/26</td></tr></table>')
        if url == PDF:
            return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=pdf_bytes([CASE_QUOTE, "Additional fixture text only."]))
        if url == official.BAR:
            return httpx.Response(200, headers=html_headers(), text=f'<a href="{RULE_PDF}">Chapter 3 – Rules of Criminal Procedure</a>')
        if url == RULE_PDF:
            return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=pdf_bytes([
                "RULE 3.850.  MOTION TO VACATE ............. 45",
                "RULE 3.850.  MOTION TO VACATE\n" + RULE_QUOTE + " This additional sample exceeds the minimum required body length.",
                "RULE 3.851. NEXT RULE\nUnrelated text."]))
        if url == official.RULE_AMENDMENTS:
            return httpx.Response(200, headers=html_headers(), text="<p>Approved amendments index synthetic empty result</p>")
        if url == official.SENATE:
            return httpx.Response(200, headers=html_headers(), text=f"<h1>{DATE} Florida Statutes</h1>")
        if url.startswith(official.SENATE + "/") and url.endswith("/0090.702"):
            yr = url.split("/")[-2]
            body = "Identical synthetic statutory text for public edition comparison; this is not real law."
            return httpx.Response(200, headers=html_headers(), text=f"<h1>{yr} Florida Statutes</h1><p>F.S. 90.702</p><p>90.702 Testimony by experts. — {body}</p><p>History.—fixture.</p>")
        raise AssertionError("unexpected destination " + url)
    return answer


def html_headers():
    return {"Content-Type": "text/html"}


class OfficialTest(unittest.IsolatedAsyncioTestCase):
    def test_urls_strict_and_plan_only_public_years(self):
        for url in (PDF.replace("https://", "http://"), PDF.replace("flcourts-media.flcourts.gov", "flcourts-media.flcourts.gov.evil.example"),
                    "https://www.flsenate.gov/Laws/Statutes/2026/0999.999", PDF+"?private=foo",
                    "https://flcourts-media.flcourts.gov@evil.example/content/download/1/opinion/Opinion_a.pdf",
                    "https://flcourts-media.flcourts.gov/content/download/12345/opinion/../Opinion_a.pdf",
                    "https://www.supremecourt.gov/unknown.pdf", "https://media.ca11.uscourts.gov/opinions/unpub/files/202612345.pdf",
                    "https://www.uscourts.gov/sites/default/files/../../../etc/file.pdf"):
            self.assertIsNone(official.allowed_url(url), url)
        self.assertEqual(official.opinion_url(PDF), PDF)
        with patch.dict(os.environ, {official.FLAG: "true"}):
            self.assertEqual(motion.validate_plan(dict(PLAN, statute_years=[2019])), dict(PLAN, statute_years=[2019]))
            for yrs in [[2019, PRIVATE], [2019, 2019], [True], [1900], [2019, 2020, 2021]]:
                with self.assertRaises(ValueError):
                    motion.validate_plan(dict(PLAN, statute_years=yrs))
            with self.assertRaises(ValueError):
                motion.validate_plan(dict(PLAN, private=PRIVATE))
        with patch.dict(os.environ, {official.FLAG: "false"}), self.assertRaises(ValueError):
            motion.validate_plan(dict(PLAN, statute_years=[2019]))

    async def test_official_independent_opinion_and_rule_real_pdf(self):
        calls = []
        result = await official.research(PLAN, motion.TOPICS, [], transport=httpx.MockTransport(handler(calls)))
        kinds = {a["source_kind"] for a in result["authorities"]}
        self.assertIn("official-opinion", kinds)
        self.assertIn("official-rule", kinds)
        rule = next(a for a in result["authorities"] if a["source_kind"] == "official-rule")
        rule["id"] = "A1"
        self.assertIn(RULE_QUOTE, rule["passages"][0])
        self.assertEqual(rule["passage_pages"], [2])
        report = {"authorities": [rule], "searches": [], "retrieved_utc": "fixture", "official_coverage": result["coverage"]}
        reviewed = motion.audit_authorities(json.dumps({"authorities": [
            {"id": "A1", "quotation": RULE_QUOTE, "assessment": "Synthetic local assessment.", "role": "uncertain"}]}), report)
        self.assertEqual(reviewed[0]["pdf_page"], 2)
        draft = motion.render_draft("The reviewed rule requires further review [A1].", report, reviewed)
        self.assertIn("source PDF page 2", draft)
        self.assertIn("Official-source research coverage", draft)
        self.assertNotIn("Reporter citation: matched", draft)
        self.assertIn(RULE_PDF, calls)
        self.assertIn(PDF, calls)

    async def test_statute_current_and_historical_comparison(self):
        calls = []
        plan = {"searches": [{"topic": "expert-evidence", "court": "florida-fourth"}], "statute_years": [2019]}
        result = await official.research(plan, motion.TOPICS, [], transport=httpx.MockTransport(handler(calls)))
        statutes = [a for a in result["authorities"] if a["source_kind"] == "official-statute"]
        self.assertEqual({a["date"] for a in statutes}, {str(DATE), "2019"})
        self.assertEqual(result["comparisons"][0]["result"], "normalized section text identical")
        self.assertTrue(any("/2019/0090.702" in call for call in calls))
        self.assertTrue(any(f"/{DATE}/0090.702" in call for call in calls))

    async def test_no_redirect_cookie_or_unapproved_path(self):
        calls = []
        def redirect(req):
            calls.append(str(req.url))
            return httpx.Response(302, headers={"Location": "https://evil.example/", "Set-Cookie": "secret=1"})
        client = official.Client(httpx.MockTransport(redirect))
        with self.assertRaises(official.RetrievalError):
            await client.get(official.BAR)
        with self.assertRaises(official.RetrievalError):
            await client.get("https://evil.example/")
        self.assertEqual(calls, [official.BAR])

    async def test_courtlistener_unavailable_official_results_remain(self):
        calls = []
        def mixed(req):
            if req.url.host == "www.courtlistener.com":
                return httpx.Response(503)
            return handler(calls)(req)
        with patch.dict(os.environ, {official.FLAG: "true"}):
            output = await motion.research(PLAN, "fixture-token", transport=httpx.MockTransport(mixed))
        self.assertIn("unavailable", output["searches"][0]["status"])
        self.assertTrue(output["authorities"])
        self.assertTrue(all(a["id"].startswith("A") for a in output["authorities"]))
        self.assertTrue(output["official_coverage"])

    async def test_official_only_without_provider_token(self):
        calls = []
        with patch.dict(os.environ, {official.FLAG: "true"}):
            result = await motion.research(PLAN, None, transport=httpx.MockTransport(handler(calls)))
        self.assertTrue(result["authorities"])
        self.assertIn("not configured", result["searches"][0]["status"])
        self.assertTrue(all("courtlistener" not in url for url in calls))
        with patch.dict(os.environ, {official.FLAG: "false"}):
            with self.assertRaises(motion.legal.LookupError):
                await motion.research(PLAN, None, transport=httpx.MockTransport(lambda req: self.fail("unexpected request")))

    async def test_courtlistener_timeout_preserves_official_phase(self):
        calls = []
        async def mixed(req):
            if req.url.host == "www.courtlistener.com":
                await asyncio.sleep(10)
            return handler(calls)(req)
        with patch.dict(os.environ, {official.FLAG: "true"}), patch.object(motion, "COURTLISTENER_TIMEOUT", 0.01):
            result = await motion.research(PLAN, "fixture-token", transport=httpx.MockTransport(mixed))
        self.assertIn("timed out", result["searches"][0]["status"])
        self.assertTrue(result["authorities"])
        self.assertIn(PDF, calls)

    async def test_official_pdf_match_never_replaces_principal_opinion(self):
        # The opinion detail, rather than search result, supplies the public PDF.
        from test_legal_motion import ROW, DETAIL, provider_handler
        source_text = CASE_QUOTE + " The provider labels this as the principal opinion."
        row = dict(ROW, opinions=[{"id": 123, "type": "lead-opinion"}])
        detail = dict(DETAIL, html_with_citations=f"<p>{source_text}</p>", download_url=PDF)
        calls = []
        provider_calls = []
        # Match the test provider's existing fixed digital-search template.
        plan = {"searches": [{"topic": "digital-search", "court": "florida-fourth"}]}
        def mixed(req):
            if req.url.host == "www.courtlistener.com":
                return provider_handler(provider_calls, detail=detail, row=row, expected_court="fladistctapp4")(req)
            if str(req.url) == PDF:
                return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=pdf_bytes([
                    source_text, "Dissent: digital evidence forensic search search warrant forensic extraction cell phone. " * 3]))
            if str(req.url) in (official.SENATE, official.BAR, official.RULE_AMENDMENTS):
                return httpx.Response(503)
            return handler(calls)(req)
        with patch.dict(os.environ, {official.FLAG: "true"}):
            result = await motion.research(plan, "fixture-token", transport=httpx.MockTransport(mixed))
        original = result["authorities"][0]
        self.assertEqual(original["passages"], [source_text])
        self.assertEqual(original["official_url"], PDF)
        self.assertEqual(original["passage_pages"], [1])
        self.assertIn("official_pdf_text_sha256", original)
        self.assertNotEqual(original["text_sha256"], original["official_pdf_text_sha256"])
        self.assertNotIn("Dissent:", " ".join(original["passages"]))
        self.assertIn("download_url", provider_calls[1].url.params["fields"])


if __name__ == "__main__":
    unittest.main()
