"""Restricted public-law research and machine-checkable draft authority register.

Only enum topic/court choices cross the agent/router boundary. Provider URLs,
queries and opinion IDs are constructed here, never taken from model text.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import html
import json
import os
import re
from html.parser import HTMLParser

import httpx
import legal_research as legal
import official_legal

ALIAS = "langgraph-legal-motion"
GATEWAY = "/internal/legal-motion/research"
MAX_SEARCHES = 4
MAX_AUTHORITIES = 6
MAX_PER_SEARCH = 2
MAX_EXCERPT = 4200
GATEWAY_TIMEOUT = 540
OFFICIAL_TIMEOUT = 210
COURTLISTENER_TIMEOUT = 270
# Additional fixed topics are exclusively used by the automatic workflow.
TOPICS = dict(legal.TOPICS, **{
    "digital-acquisition": '("cell phone" OR cellphone OR "digital evidence") AND ("forensic extraction" OR "forensic search" OR "search warrant")',
    "newly-discovered-evidence": '"newly discovered evidence" AND ("postconviction relief" OR "new trial")',
    "failure-to-investigate": '"ineffective assistance of counsel" AND ("failure to investigate" OR "failure to impeach")',
    "charging-notice": '("amended information" OR "charging document") AND (notice OR prejudice OR variance)',
    "prosecutorial-misconduct": '"prosecutorial misconduct" AND (prejudice OR due process)',
    "sufficiency": '("sufficiency of the evidence" OR "judgment of acquittal") AND ("criminal" OR "conviction")',
    "human-trafficking": '"human trafficking" AND ("elements" OR "commercial sexual activity")',
    "sex-offense-elements": '("lewd or lascivious" OR "lewd and lascivious") AND ("elements" OR "sufficiency")',
    "motion-property": '("return of property" OR "seized property") AND ("criminal" OR "search warrant")',
    "cumulative-prejudice": '("cumulative error" OR "cumulative prejudice") AND ("ineffective assistance" OR "postconviction")',
})
COURTS = dict(legal.COURTS, **{key: "fladistctapp" for key in official_legal.DCA_KEYS if key not in legal.COURTS})
PRIMARY_TYPES = {"combined-opinion", "unanimous-opinion", "lead-opinion", "plurality-opinion", "on-the-merits"}
AUTHORITY_MARK = re.compile(r"\[A([1-9][0-9]*)\]")
RAW_CITATION = re.compile(r"\b\d{1,4}\s+(?:U\.\s*S\.|S\.\s*Ct\.|F\.\s*(?:[234]d|4th|Supp\.(?:\s*[23]d)?)|So\.\s*[23]d)\s*\d+", re.I)
RAW_STATUTE = re.compile(r"\b(?:Fla\.\s*Stat\.|\d+\s+U\.\s*S\.\s*C\.\s*§|Fla\.\s*R\.\s*(?:Crim|App)\.\s*P\.)", re.I)
RAW_CASE_NAME = re.compile(r"\b[A-Z][A-Za-z.'’\-]+\s+(?:v\.|vs\.)\s+[A-Z][A-Za-z.'’\-]+")
RAW_URL = re.compile(r"(?i)https?://|www\.|<\s*(?:img|iframe|a|script)\b|!\[")


def enabled():
    return os.getenv("ENABLE_LEGAL_MOTION", "false").lower() == "true"


def strict_json(text):
    """Reject ambiguous duplicate keys and non-JSON wrappers."""
    def unique(items):
        result = {}
        for key, val in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = val
        return result
    if not isinstance(text, str):
        raise ValueError("Expected JSON text")
    return json.loads(text, object_pairs_hook=unique)


def validate_plan(value):
    # Reject rather than sanitize: arbitrary queries, facts, names and URLs are forbidden.
    if not isinstance(value, dict) or "searches" not in value or set(value) - ({"searches", "statute_years"} if official_legal.enabled() else {"searches"}):
        raise ValueError("Research plan must contain only searches.")
    searches = value["searches"]
    if not isinstance(searches, list) or not 1 <= len(searches) <= MAX_SEARCHES:
        raise ValueError("Select one to four predefined legal topic/court pairs.")
    clean = []
    for item in searches:
        if (not isinstance(item, dict) or set(item) != {"topic", "court"}
                or not isinstance(item["topic"], str) or item["topic"] not in TOPICS
                or not isinstance(item["court"], str) or item["court"] not in COURTS):
            raise ValueError("Only exact public legal topic and court keys are accepted.")
        if item in clean:
            raise ValueError("Duplicate legal search.")
        clean.append({"topic": item["topic"], "court": item["court"]})
    result = {"searches": clean}
    if "statute_years" in value:
        years = value["statute_years"]
        if (not isinstance(years, list) or len(years) > 2
                or any(type(y) is not int or not official_legal.FISCAL_YEAR_MIN <= y <= dt.date.today().year for y in years)
                or len(set(years)) != len(years)):
            raise ValueError("Select at most two valid public statutory edition years.")
        result["statute_years"] = years
    return result


class PlainOpinion(HTMLParser):
    """Extract plain text only; drop embedded scripts/styles and all attributes."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self.hidden += 1
        if tag in {"p", "div", "br", "li", "blockquote", "h1", "h2", "tr"} and not self.hidden:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head"} and self.hidden:
            self.hidden -= 1
        if tag in {"p", "div", "li", "blockquote", "tr"} and not self.hidden:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def opinion_text(body):
    html = body.get("html_with_citations")
    if isinstance(html, str) and html.strip():
        parser = PlainOpinion()
        parser.feed(html)
        parser.close()
        text = "".join(parser.parts)
    else:
        text = body.get("plain_text")
    if not isinstance(text, str):
        return ""
    # Normalization is documented: exact quote checks use normalized source text.
    return " ".join(text.split())


def numeric_id(value):
    return value if type(value) is int and 0 < value < 10**16 else None


def source_rows(data):
    for row in data.get("results", []):
        if not isinstance(row, dict):
            continue
        path = row.get("absolute_url")
        match = legal.OPINION_PATH.fullmatch(path) if isinstance(path, str) else None
        if not match:
            continue
        cluster = int(match.group(1))
        if row.get("cluster_id") is not None and numeric_id(row.get("cluster_id")) != cluster:
            continue
        citations = row.get("citation")
        if not isinstance(citations, list):
            citations = []
        yield row, {
            "cluster_id": cluster,
            "name": legal.safe_text(row.get("caseName") or row.get("caseNameFull")),
            "citations": [legal.safe_text(c, 100) for c in citations[:5] if isinstance(c, str)],
            "court": legal.safe_text(row.get("court") or row.get("court_id")),
            "date": legal.safe_text(row.get("dateFiled")),
            "status": legal.safe_text(row.get("status")),
            "url": legal.BASE_URL + path,
        }


def excerpt(text, topic):
    # Full source fetched; only bounded contiguous passages are sent to models.
    # No fabricated page labels. Select context near fixed public topic terms.
    if len(text) <= MAX_EXCERPT:
        return [text], True
    terms = set(re.findall(r"[a-z]{5,}", TOPICS[topic].lower())) - {"criminal", "motion", "evidence", "court"}
    windows = [text[i:i+1600] for i in range(0, len(text), 1200)]
    ranked = sorted(range(len(windows)), key=lambda i: (-sum(windows[i].lower().count(t) for t in terms), i))
    selected = sorted(set([0] + ranked[:2]))[:3]
    result = []
    remaining = MAX_EXCERPT
    for i in selected:
        if remaining > 0:
            piece = windows[i][:remaining]
            result.append(piece)
            remaining -= len(piece)
    return result, False


async def get_opinion(opinion_id, cluster, token, *, transport=None):
    """Retrieve only an ID taken from an actual public search response."""
    if not numeric_id(opinion_id) or not numeric_id(cluster):
        raise legal.LookupError("Invalid public opinion identifier.", 502)
    url = f"{legal.BASE_URL}/api/rest/v4/opinions/{opinion_id}/"
    async with httpx.AsyncClient(timeout=httpx.Timeout(15, connect=5), trust_env=False,
                                 follow_redirects=False, transport=transport) as client:
        async with client.stream("GET", url, params={
            "fields": "id,cluster,type,html_with_citations,plain_text,extracted_by_ocr,download_url"
        }, headers={"Authorization": f"Token {token}", "Accept": "application/json",
                    "User-Agent": "Private-Legal-Discovery/1.0"}) as response:
            if response.status_code != 200 or "application/json" not in response.headers.get("content-type", "").lower():
                raise legal.LookupError("Public opinion text unavailable.", 502)
            buf = bytearray()
            async for chunk in response.aiter_bytes():
                if len(buf) + len(chunk) > legal.MAX_BODY:
                    raise legal.LookupError("Public opinion exceeds size cap.", 502)
                buf.extend(chunk)
    body = json.loads(buf)
    expected = f"{legal.BASE_URL}/api/rest/v4/clusters/{cluster}/"
    if (not isinstance(body, dict) or numeric_id(body.get("id")) != opinion_id
            or body.get("cluster") not in (expected, f"/api/rest/v4/clusters/{cluster}/")):
        raise legal.LookupError("Public opinion identity did not match search result.", 502)
    return body



async def verify_citations(meta, token, *, transport=None):
    """Verify provider-supplied reporter citations against the same public cluster.
    No private draft, user input, or model-generated citation is ever posted.
    Unsupported, ambiguous, or unmatched citations remain unverified.
    """
    candidates = []
    for cite in meta["citations"]:
        match = legal.CITATION.fullmatch(cite)
        if match:
            volume, reporter, page = match.groups()
            candidates.append(f"{volume} {legal.REPORTERS[reporter.lower()]} {page}")
    if not candidates:
        return []
    candidates = list(dict.fromkeys(candidates))[:5]
    async with httpx.AsyncClient(timeout=httpx.Timeout(15, connect=5), trust_env=False,
                                 follow_redirects=False, transport=transport) as client:
        async with client.stream("POST", legal.BASE_URL + "/api/rest/v4/citation-lookup/",
                                 data={"text": "; ".join(candidates)},
                                 headers={"Authorization": f"Token {token}", "Accept": "application/json",
                                          "User-Agent": "Private-Legal-Discovery/1.0"}) as response:
            if response.status_code != 200 or "application/json" not in response.headers.get("content-type", "").lower():
                return []
            buf = bytearray()
            async for chunk in response.aiter_bytes():
                if len(buf) + len(chunk) > legal.MAX_BODY:
                    return []
                buf.extend(chunk)
    data = json.loads(buf)
    if not isinstance(data, list):
        return []
    verified = []
    for row in data:
        if not isinstance(row, dict) or row.get("status") != 200:
            continue
        choices = row.get("clusters")
        if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
                or numeric_id(choices[0].get("id")) != meta["cluster_id"]):
            continue
        normalized = row.get("normalized_citations")
        if not isinstance(normalized, list):
            continue
        for candidate in candidates:
            if candidate in normalized and candidate not in verified:
                verified.append(candidate)
    return verified


async def courtlistener_research(plan, token, result, *, transport=None):
    """Populate the shared result with completed, citation-matched public records."""
    seen = set()
    for query in plan["searches"]:
        topic, court = query["topic"], query["court"]
        # A court filter is a discovery aid, not a binding-status determination.
        provider_court = court if court in legal.COURTS else "florida-appeals"
        try:
            data = await legal.fetch_cases(legal.Lookup(TOPICS[topic], provider_court), token, transport=transport)
            status = "searched" if provider_court == court else "searched Florida DCA parent"
        except legal.LookupError:
            if not official_legal.enabled():
                raise
            data = {"results": []}
            status = "CourtListener unavailable; official sources checked separately"
        report = dict(query, status=status, leads=[], retrieved=0)
        attempts = 0
        result["searches"].append(report)
        for row, meta in list(source_rows(data))[:legal.MAX_RESULTS]:
            report["leads"].append({k: meta[k] for k in ("name", "citations", "court", "url")})
            if (len(result["authorities"]) >= MAX_AUTHORITIES or report["retrieved"] >= MAX_PER_SEARCH
                    or attempts >= MAX_PER_SEARCH or meta["cluster_id"] in seen):
                continue
            opinions = row.get("opinions")
            if not isinstance(opinions, list):
                continue
            # Only principal opinions; do not present a dissent as a holding.
            candidate = next((o for o in opinions[:25] if isinstance(o, dict)
                              and isinstance(o.get("type"), str) and o["type"] in PRIMARY_TYPES and numeric_id(o.get("id"))), None)
            if candidate is None:
                continue
            oid = candidate["id"]
            seen.add(meta["cluster_id"])
            attempts += 1
            try:
                body = await get_opinion(oid, meta["cluster_id"], token, transport=transport)
                full = opinion_text(body)
                if not full:
                    raise ValueError("empty opinion")
            except (legal.LookupError, httpx.HTTPError, ValueError, TypeError):
                # Metadata still visible as a lead; no fictional quotation or citation approval.
                continue
            try:
                verified = await verify_citations(meta, token, transport=transport)
            except (httpx.HTTPError, ValueError, TypeError):
                verified = []
            if not verified:
                # Full text can be discovered without an unambiguous reporter
                # match; never promote that source into the cited register.
                continue
            passages, complete = excerpt(full, topic)
            authority = dict(meta, citations=verified, id=f"A{len(result['authorities'])+1}", opinion_id=oid,
                             topic=topic, opinion_type=candidate["type"],
                             detail_type=legal.safe_text(body.get("type")),
                             ocr=body.get("extracted_by_ocr") is True,
                             text_sha256=hashlib.sha256(full.encode()).hexdigest(),
                             full_text_in_model=complete, passages=passages,
                             treatment_status="not comprehensively verified", treatment_leads=[])
            if official_legal.enabled():
                # Prefer the verified opinion-detail record. A search result may omit the URL.
                authority["download_url"] = (official_legal.opinion_url(body.get("download_url"))
                                             or official_legal.opinion_url(candidate.get("download_url")))
            # Bounded citation graph search: these are possible adverse-treatment leads,
            # not a citator verdict. The ID comes from the public provider, not the model.
            try:
                cited = await legal.fetch_cases(legal.Lookup(
                    f'cites:({oid}) AND (overruled OR abrogated OR distinguished OR limited OR superseded OR receded)'),
                    token, transport=transport)
                authority["treatment_leads"] = [m for _, m in list(source_rows(cited))[:3]]
                authority["treatment_status"] = "limited citing-case search completed; current validity unverified"
            except legal.LookupError:
                authority["treatment_status"] = "citing-case search unavailable; current validity unverified"
            result["authorities"].append(authority)
            report["retrieved"] += 1


async def research(plan, token, *, transport=None):
    """Validate before any request; independently bound the two source phases."""
    plan = validate_plan(plan)
    official_enabled = official_legal.enabled()
    result = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "searches": [], "authorities": []}
    if not token and not official_enabled:
        raise legal.LookupError("Public legal research is unavailable.", 503)
    if token:
        try:
            await asyncio.wait_for(courtlistener_research(plan, token, result, transport=transport),
                                   timeout=COURTLISTENER_TIMEOUT)
        except asyncio.TimeoutError:
            if not official_enabled:
                raise
            for report in result["searches"]:
                report["status"] += "; CourtListener phase timed out (partial results retained)"
    # Report each requested pair even when no CourtListener token was configured
    # or the first phase exhausted its time budget. No unauthenticated API calls.
    completed = {(x["topic"], x["court"]) for x in result["searches"]}
    for query in plan["searches"]:
        if (query["topic"], query["court"]) not in completed:
            result["searches"].append(dict(query, leads=[], retrieved=0,
                status="CourtListener not configured; official sources only" if not token else
                       "CourtListener phase timed out before search; official sources checked separately"))
    if official_enabled:
        official = {"authorities": [], "coverage": [], "comparisons": [], "verified_opinions": {}}
        try:
            await asyncio.wait_for(official_legal.research(plan, TOPICS, result["authorities"],
                                    transport=transport, output=official), timeout=OFFICIAL_TIMEOUT)
        except asyncio.TimeoutError:
            official["coverage"].append({"status": "Official source phase timed out; partial coverage only."})
        for source in result["authorities"]:
            source.pop("download_url", None)
            found = official["verified_opinions"].get(source["id"])
            if found:
                source.update(found)
        for item in official["authorities"]:
            item["id"] = f"A{len(result['authorities'])+1}"
            result["authorities"].append(item)
        result["official_coverage"] = official["coverage"]
        result["statute_comparisons"] = official["comparisons"]
    return result


def audit_authorities(raw, report):
    """Accept only exact normalized quotations from retrieved passages and real IDs."""
    value = strict_json(raw)
    if not isinstance(value, dict) or set(value) != {"authorities"} or not isinstance(value["authorities"], list):
        raise ValueError("Invalid authority review format.")
    by_id = {a["id"]: a for a in report["authorities"]}
    accepted = []
    used = set()
    for item in value["authorities"]:
        if not isinstance(item, dict) or set(item) != {"id", "quotation", "assessment", "role"}:
            raise ValueError("Invalid authority review entry.")
        aid, quote, assessment, role = (item[k] for k in ("id", "quotation", "assessment", "role"))
        if (not all(isinstance(x, str) for x in (aid, quote, assessment, role))
                or aid not in by_id or aid in used or role not in {"supporting", "adverse", "distinguishable", "uncertain"}
                or not 20 <= len(quote) <= 500 or not 1 <= len(assessment) <= 900):
            raise ValueError("Authority review failed source validation.")
        quote = " ".join(quote.split())
        if not any(quote in passage for passage in by_id[aid]["passages"]):
            raise ValueError("Authority quotation did not match retrieved opinion text.")
        if RAW_URL.search(assessment) or RAW_CITATION.search(assessment) or RAW_STATUTE.search(assessment):
            raise ValueError("Unverified citation or URL in authority review.")
        used.add(aid)
        entry = dict(id=aid, quotation=quote, assessment=assessment, role=role)
        source = by_id[aid]
        page_map = source.get("passage_pages", [])
        matched_pages = {page for passage, page in zip(source["passages"], page_map)
                         if quote in passage and type(page) is int and page > 0}
        if len(matched_pages) == 1:
            entry["pdf_page"] = matched_pages.pop()
        accepted.append(entry)
    return accepted


def safe_markdown(value):
    return re.sub(r"([\\`*_{}\[\]()#!|])", r"\\\1", html.escape(value, quote=False))


def render_draft(draft, report, accepted):
    """Deterministic output: only reviewed source IDs may become legal citations."""
    reviewed = {a["id"]: a for a in accepted}
    sources = {a["id"]: a for a in report["authorities"]}
    if not isinstance(draft, str) or not draft.strip() or RAW_CITATION.search(draft) or RAW_STATUTE.search(draft) or RAW_CASE_NAME.search(draft) or RAW_URL.search(draft):
        raise ValueError("Draft includes a raw case citation, case name, URL, or invalid content.")
    markers = {f"A{i}" for i in AUTHORITY_MARK.findall(draft)}
    if not markers <= reviewed.keys() or (reviewed and not markers):
        raise ValueError("Draft referenced an unaudited authority or omitted all reviewed authorities.")
    if re.search(r"\[A[0-9][^\]]*\]", AUTHORITY_MARK.sub("", draft)):
        raise ValueError("Draft contains a malformed authority marker.")
    def attach_citation(match):
        source = sources["A" + match.group(1)]
        refs = "; ".join(source["citations"]) or "reporter citation unavailable"
        reviewed_item = reviewed[source["id"]]
        pdf_page = reviewed_item.get("pdf_page")
        if source.get("source_kind") == "official-statute":
            pinpoint = "edition/effective date review pending"
        elif pdf_page:
            pinpoint = f"source PDF page {pdf_page}; reporter pinpoint/effective status pending"
        else:
            pinpoint = "pinpoint pending"
        return f"({source['name']}, {refs} [{source['id']}]; {pinpoint})"
    draft = AUTHORITY_MARK.sub(attach_citation, draft)
    lines = ["# Provisional motion draft — NOT filing-ready",
             "Automated research is bounded; no conclusion about current validity or binding status. "
             "Review official opinions, rules, statutes, source record, reporter pinpoints and adverse treatment before filing.",
             draft.strip(), "\n## Public authority register (source-matched quotations, not a citator)"]
    for item in accepted:
        source = sources[item["id"]]
        refs = "; ".join(source["citations"]) or "Reporter citation unavailable"
        lines += [f"**[{item['id']}] {source['name']} — {refs} ({source['court']}, {source['date']})**",
                  f"- [Public source]({source['url']}) | publisher/provider status: {source['status']} | type: {source['opinion_type']}",
                  f"- Review role: {item['role']}; locally assessed: {safe_markdown(item['assessment'])}",
                  f"- Source-matched text: {safe_markdown(item['quotation'])}",
                  ("- Citation basis: official publisher text; reporter citation/finality or law effective date is not independently verified."
                   if source.get("source_kind", "").startswith("official-")
                   else "- Reporter citation: matched to public cluster by citation lookup; reporter pinpoint: UNVERIFIED (PDF page is not reporter pagination)."),
                  (f"- Source PDF page (machine-matched quotation): {item['pdf_page']}." if item.get("pdf_page")
                   else "- Exact source PDF page not established; review original."),
                  (f"- [Official opinion copy with long-text overlap]({source['official_url']})" if source.get("official_url")
                   else "- No separate official-opinion match recorded." if not source.get("source_kind") else "- Official publisher source listed above."),
                  f"- Treatment: {source['treatment_status']}.",
                  f"- Text supplied to reviewers: {'complete' if source['full_text_in_model'] else 'selected excerpts'}; OCR flag: {source['ocr']}.",
                  f"- Normalized opinion SHA-256: `{source['text_sha256']}`"]
        if source.get("artifact_sha256"):
            lines.append(f"- Public PDF byte SHA-256: `{source['artifact_sha256']}`")
        if source.get("official_pdf_text_sha256"):
            lines.append(f"- Official PDF normalized full-text SHA-256 (separate from principal opinion): `{source['official_pdf_text_sha256']}`")
        for lead in source["treatment_leads"]:
            lines.append(f"  - Possible treatment lead (unreviewed): [{lead['name']}]({lead['url']})")
    if not accepted:
        lines.append("No authority passed local source validation. Do not cite unverified cases.")
    lines += ["\n## Research coverage", f"Retrieved UTC: {report['retrieved_utc']}"]
    for search in report["searches"]:
        lines.append(f"- {search['topic']} / {search['court']}: {search['retrieved']} citation-matched opinions; {len(search['leads'])} metadata leads; {search.get('status', 'searched')}.")
        for lead in search["leads"]:
            lines.append(f"  - [{lead['name']}]({lead['url']}) — discovery lead only")
    if "official_coverage" in report:
        lines.append("## Official-source research coverage")
        for row in report["official_coverage"]:
            link = row.get("url")
            display = f"[Official source]({link})" if official_legal.allowed_url(link) else "Official source phase"
            counts = (f"; {row['indexed']} linked PDFs, {row['text_examined']} examined, {row['matched']} topic matches"
                      if "indexed" in row else "")
            lines.append(f"- {display}: {row['status']}{counts}.")
        for comp in report.get("statute_comparisons", []):
            lines.append(f"- Florida Statutes § {comp['section']}, editions {', '.join(map(str, comp['editions']))}: {comp['result']}.")
    lines.append("Search coverage is incomplete; a missing result does not establish that no authority exists. Florida DCA parent tagging may omit district-specific detail.")
    return "\n\n".join(lines)
