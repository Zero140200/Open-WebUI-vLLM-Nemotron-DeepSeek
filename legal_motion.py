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

ALIAS = "langgraph-legal-motion"
GATEWAY = "/internal/legal-motion/research"
MAX_SEARCHES = 4
MAX_AUTHORITIES = 6
MAX_PER_SEARCH = 2
MAX_EXCERPT = 4200
GATEWAY_TIMEOUT = 300
# Additional fixed topics are exclusively used by the automatic workflow.
TOPICS = dict(legal.TOPICS, **{
    "digital-acquisition": '("cell phone" OR cellphone OR "digital evidence") AND ("forensic extraction" OR "forensic search" OR "search warrant")',
    "newly-discovered-evidence": '"newly discovered evidence" AND ("postconviction relief" OR "new trial")',
    "failure-to-investigate": '"ineffective assistance of counsel" AND ("failure to investigate" OR "failure to impeach")',
    "charging-notice": '("amended information" OR "charging document") AND (notice OR prejudice OR variance)',
    "prosecutorial-misconduct": '"prosecutorial misconduct" AND (prejudice OR due process)',
    "sufficiency": '("sufficiency of the evidence" OR "judgment of acquittal") AND ("criminal" OR "conviction")',
    "cumulative-prejudice": '("cumulative error" OR "cumulative prejudice") AND ("ineffective assistance" OR "postconviction")',
})
COURTS = legal.COURTS
PRIMARY_TYPES = {"combined-opinion", "unanimous-opinion", "lead-opinion", "plurality-opinion", "on-the-merits"}
AUTHORITY_MARK = re.compile(r"\[A([1-9][0-9]*)\]")
RAW_CITATION = re.compile(r"\b\d{1,4}\s+(?:U\.\s*S\.|S\.\s*Ct\.|F\.\s*(?:[234]d|4th|Supp\.(?:\s*[23]d)?)|So\.\s*[23]d)\s*\d+", re.I)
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
    if not isinstance(value, dict) or set(value) != {"searches"}:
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
    return {"searches": clean}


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
            "fields": "id,cluster,type,html_with_citations,plain_text,extracted_by_ocr"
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


async def research(plan, token, *, transport=None):
    """All-or-nothing plan validation; bounded provider calls, fixed destination."""
    plan = validate_plan(plan)
    result = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "searches": [], "authorities": []}
    seen = set()
    for query in plan["searches"]:
        topic, court = query["topic"], query["court"]
        # A court filter is a discovery aid, not a binding-status determination.
        data = await legal.fetch_cases(legal.Lookup(TOPICS[topic], court), token, transport=transport)
        report = dict(query, status="searched", leads=[], retrieved=0)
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
        if RAW_URL.search(assessment) or RAW_CITATION.search(assessment):
            raise ValueError("Unverified citation or URL in authority review.")
        used.add(aid)
        accepted.append(dict(id=aid, quotation=quote, assessment=assessment, role=role))
    return accepted


def safe_markdown(value):
    return re.sub(r"([\\`*_{}\[\]()#!|])", r"\\\1", html.escape(value, quote=False))


def render_draft(draft, report, accepted):
    """Deterministic output: only reviewed source IDs may become legal citations."""
    reviewed = {a["id"]: a for a in accepted}
    sources = {a["id"]: a for a in report["authorities"]}
    if not isinstance(draft, str) or not draft.strip() or RAW_CITATION.search(draft) or RAW_CASE_NAME.search(draft) or RAW_URL.search(draft):
        raise ValueError("Draft includes a raw case citation, case name, URL, or invalid content.")
    markers = {f"A{i}" for i in AUTHORITY_MARK.findall(draft)}
    if not markers <= reviewed.keys() or (reviewed and not markers):
        raise ValueError("Draft referenced an unaudited authority or omitted all reviewed authorities.")
    if re.search(r"\[A[0-9][^\]]*\]", AUTHORITY_MARK.sub("", draft)):
        raise ValueError("Draft contains a malformed authority marker.")
    def attach_citation(match):
        source = sources["A" + match.group(1)]
        refs = "; ".join(source["citations"]) or "reporter citation unavailable"
        return f"({source['name']}, {refs} [{source['id']}]; pinpoint pending)"
    draft = AUTHORITY_MARK.sub(attach_citation, draft)
    lines = ["# Provisional motion draft — NOT filing-ready",
             "Automated research is bounded; no conclusion about current validity or binding status. "
             "Review official opinions, rules, statutes, source record, reporter pinpoints and adverse treatment before filing.",
             draft.strip(), "\n## Public authority register (source-matched quotations, not a citator)"]
    for item in accepted:
        source = sources[item["id"]]
        refs = "; ".join(source["citations"]) or "Reporter citation unavailable"
        lines += [f"**[{item['id']}] {source['name']} — {refs} ({source['court']}, {source['date']})**",
                  f"- [Public opinion]({source['url']}) | provider status: {source['status']} | type: {source['opinion_type']}",
                  f"- Review role: {item['role']}; locally assessed: {safe_markdown(item['assessment'])}",
                  f"- Source-matched text: {safe_markdown(item['quotation'])}",
                  "- Reporter citation: matched to public cluster by citation lookup; reporter pinpoint: UNVERIFIED (normalized opinion text is not page-number verification).",
                  f"- Treatment: {source['treatment_status']}.",
                  f"- Text supplied to reviewers: {'complete' if source['full_text_in_model'] else 'selected excerpts'}; OCR flag: {source['ocr']}.",
                  f"- Normalized opinion SHA-256: `{source['text_sha256']}`"]
        for lead in source["treatment_leads"]:
            lines.append(f"  - Possible treatment lead (unreviewed): [{lead['name']}]({lead['url']})")
    if not accepted:
        lines.append("No authority passed local source validation. Do not cite unverified cases.")
    lines += ["\n## Research coverage", f"Retrieved UTC: {report['retrieved_utc']}"]
    for search in report["searches"]:
        lines.append(f"- {search['topic']} / {search['court']}: {search['retrieved']} citation-matched opinions; {len(search['leads'])} metadata leads.")
        for lead in search["leads"]:
            lines.append(f"  - [{lead['name']}]({lead['url']}) — discovery lead only")
    lines.append("Search coverage is incomplete; a missing result does not establish that no authority exists. Florida DCA parent tagging may omit district-specific detail.")
    return "\n\n".join(lines)
