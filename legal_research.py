"""Explicit, bounded public case-law discovery; never pass a chat to a provider."""
import datetime as dt
import json
import os
import re
from dataclasses import dataclass

import httpx

ALIAS = "legal-authority-lookup"
BASE_URL = "https://www.courtlistener.com"
SEARCH_URL = BASE_URL + "/api/rest/v4/search/"
MAX_BODY = 2_000_000
MAX_RESULTS = 8
TOPICS = {
    "digital-search": '(cellphone OR "cell phone" OR "digital evidence") AND ("search warrant" OR "warrantless search")',
    "warrant-scope": '"search warrant" AND (particularity OR overbreadth OR "scope of the warrant")',
    "suppression": '("motion to suppress" OR "exclusionary rule")',
    "warrant-exceptions": '"search warrant" AND ("independent source" OR "inevitable discovery" OR exigency OR consent)',
    "ineffective-assistance": '"ineffective assistance of counsel" AND (deficiency OR prejudice)',
    "suppression-counsel": '"ineffective assistance of counsel" AND ("motion to suppress" OR "Fourth Amendment")',
    "rule-3850": '("rule 3.850" OR "Florida Rule of Criminal Procedure 3.850")',
    "postconviction-procedure": '("postconviction relief" OR "postconviction motion") AND (timeliness OR "procedural bar" OR "evidentiary hearing")',
    "disclosure": '(Brady OR Giglio) AND (materiality OR disclosure OR impeachment)',
    "authentication": '(authentication OR authenticity) AND ("electronic communications" OR "digital evidence" OR screenshot)',
    "hearsay": 'hearsay AND ("text messages" OR "electronic communications" OR screenshot)',
    "expert-evidence": '(Daubert OR "expert testimony") AND (reliability OR methodology)',
    "juror-bias": '("juror bias" OR "juror nondisclosure" OR "juror misconduct")',
    "federal-habeas": '("habeas corpus" OR "28 U.S.C. 2254") AND (exhaustion OR "procedural default" OR timeliness)',
}
# CourtListener's parent Florida DCA identifier includes older opinions that may
# not be tagged to the individual district. A fourth-specific search is not exhaustive.
COURTS = {
    "all": None,
    "florida-supreme": "fla",
    "florida-appeals": "fladistctapp",
    "florida-fourth": "fladistctapp4",
    "us-supreme": "scotus",
    "eleventh-circuit": "ca11",
}
REPORTERS = {
    "u.s.": "U.S.", "s. ct.": "S. Ct.", "f.2d": "F.2d", "f.3d": "F.3d",
    "f.4th": "F.4th", "f. supp.": "F. Supp.", "f. supp. 2d": "F. Supp. 2d",
    "f. supp. 3d": "F. Supp. 3d", "so. 2d": "So. 2d", "so. 3d": "So. 3d",
}
REPORTER_PATTERN = "|".join(re.escape(k) for k in sorted(REPORTERS, key=len, reverse=True))
CITATION = re.compile(r"([1-9][0-9]{0,3}) (" + REPORTER_PATTERN + r") ([1-9][0-9]{0,4})", re.IGNORECASE)
OPINION_PATH = re.compile(r"/opinion/([1-9][0-9]{0,15})/[a-z0-9-]{1,240}/?", re.ASCII)
CATALOG_COMMAND = "PUBLIC LEGAL CATALOG"
SEARCH_PREFIX = "PUBLIC LEGAL SEARCH: "
CITATION_PREFIX = "PUBLIC LEGAL CITATION: "


class LookupError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Lookup:
    # All query content is built from local constants or narrowly validated
    # reporter citation components, never a raw message or an LLM-generated query.
    query: str
    scope: str = "all"
    recent: bool = False


def configured_token():
    if os.getenv("ENABLE_LEGAL_RESEARCH", "false").lower() != "true":
        return None
    token = os.getenv("COURTLISTENER_API_TOKEN", "")
    if (not token or len(token) > 256 or token.startswith("REPLACE_")
            or not re.fullmatch(r"[!-~]+", token)):
        return None
    return token


def catalog():
    return (
        "## Public legal authority lookup\n\n"
        "This is a case-law discovery service, not an AI model or citator. "
        "Start a fresh chat with no files, tools, knowledge attachments, or case details for each request. "
        "Only approved public search patterns are sent to CourtListener.\n\n"
        "**Syntax:** `PUBLIC LEGAL SEARCH: <topic> [court] [recent]`\n\n"
        "Topics: " + ", ".join(f"`{k}`" for k in TOPICS) + ".\n\n"
        "Courts: " + ", ".join(f"`{k}`" for k in COURTS) + ". "
        "Omit the court for all jurisdictions; add `recent` after a court for the previous 730 days.\n\n"
        "Example: `PUBLIC LEGAL SEARCH: rule-3850 florida-appeals`\n\n"
        "Example: `PUBLIC LEGAL CITATION: 466 U.S. 668`\n\n"
        "Reporter lookup accepts common U.S., federal and Southern reporter citations only. "
        "A Florida fourth-specific search may miss opinions cataloged under the Florida DCA parent. "
        "Review the original opinion, precedential status, subsequent treatment and applicability before using any result."
    )


def parse_request(data):
    """Accept exactly one user message; never forward system text or attachments."""
    if data.get("model") != ALIAS:
        raise LookupError("Select the dedicated legal-authority-lookup model.")
    # WebUI may add an initial system message; it is never used. Reject other
    # history/roles or rich content rather than guessing at the actual user text.
    messages = data.get("messages")
    if not isinstance(messages, list) or len(messages) not in (1, 2):
        raise LookupError("Start a fresh chat without history; use PUBLIC LEGAL CATALOG for commands.")
    if len(messages) == 2 and (
        not isinstance(messages[0], dict) or messages[0].get("role") != "system"
        or not isinstance(messages[0].get("content"), str)
    ):
        raise LookupError("Conversation history and tool messages are not accepted.")
    if any(data.get(k) for k in (
        "tools", "functions", "tool_choice", "function_call", "files", "attachments",
        "images", "documents", "contexts", "knowledge", "web_search",
    )):
        raise LookupError("Remove tools, files, and knowledge attachments before public lookup.")
    msg = messages[-1]
    if not isinstance(msg, dict) or msg.get("role") != "user" or set(msg) - {"role", "content"}:
        raise LookupError("Only one plain user message is accepted.")
    content = msg.get("content")
    if not isinstance(content, str) or len(content) > 128 or not re.fullmatch(r"[ -~]+", content):
        raise LookupError("Use one exact public catalog command, without other text or files.")
    if content == CATALOG_COMMAND:
        return None
    if content.startswith(SEARCH_PREFIX):
        components = content[len(SEARCH_PREFIX):].split(" ")
        if (len(components) in (1, 2, 3) and components[0] in TOPICS
                and (len(components) == 1 or components[1] in COURTS)
                and (len(components) != 3 or components[2] == "recent")):
            return Lookup(TOPICS[components[0]], components[1] if len(components) > 1 else "all",
                          len(components) == 3)
    if content.startswith(CITATION_PREFIX):
        match = CITATION.fullmatch(content[len(CITATION_PREFIX):])
        if match:
            volume, reporter, page = match.groups()
            return Lookup(f'citation:"{volume} {REPORTERS[reporter.lower()]} {page}"')
    raise LookupError("Command not in the public catalog. Start a fresh chat and enter PUBLIC LEGAL CATALOG.")


def params_for(lookup, *, today=None):
    query = lookup.query
    if lookup.recent:
        end = today or dt.datetime.now(dt.timezone.utc).date()
        start = end - dt.timedelta(days=730)
        query = f"({query}) AND dateFiled:[{start.isoformat()} TO {end.isoformat()}]"
    params = {"type": "o", "q": query}
    if COURTS[lookup.scope]:
        params["court"] = COURTS[lookup.scope]
    return params


async def fetch_cases(lookup, token, *, transport=None):
    """Fixed HTTPS endpoint, one bounded request, no redirects, no user URL."""
    params = params_for(lookup)
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=5.0), trust_env=False,
            follow_redirects=False, transport=transport,
        ) as client:
            async with client.stream(
                "GET", SEARCH_URL, params=params,
                headers={"Authorization": f"Token {token}", "Accept": "application/json",
                         "User-Agent": "Private-Legal-Discovery/1.0"},
            ) as response:
                if response.status_code == 429:
                    raise LookupError("CourtListener API rate limit reached; retry later.", 429)
                if response.status_code in (401, 403):
                    raise LookupError("CourtListener API access rejected. Check the private token and API entitlement.", 502)
                if response.status_code != 200:
                    raise LookupError("CourtListener search failed; no results were verified.", 502)
                if "application/json" not in response.headers.get("content-type", "").lower():
                    raise LookupError("CourtListener returned an unexpected response type.", 502)
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > MAX_BODY:
                        raise LookupError("CourtListener result exceeded the response limit.", 502)
                    body.extend(chunk)
        data = json.loads(body)
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise LookupError("CourtListener returned an unexpected search schema.", 502)
        if data["results"] and not any(isinstance(row, dict) for row in data["results"]):
            raise LookupError("CourtListener returned unusable search metadata.", 502)
        return data
    except (httpx.HTTPError, ValueError, TypeError, UnicodeError):
        # Never expose URL, headers, token, provider error body, traceback or prompt.
        raise LookupError("CourtListener request could not be completed; no legal authority was verified.", 502) from None


def safe_text(value, max_len=180):
    """Render untrusted provider metadata as non-executable, bounded text."""
    if not isinstance(value, str):
        return "Not provided"
    # Keep Unicode letters, digits and limited punctuation only. No HTML,
    # Markdown links, backticks, line breaks, URLs, or embedded image syntax.
    value = re.sub(r"(?i)\b(?:https?://|www\.)\S+", "", value)
    value = " ".join(value.split())
    value = "".join(c for c in value if c.isalnum() or c in " .,:;'’‐–-")
    return value[:max_len].strip() or "Not provided"


def render_results(data, lookup):
    rows = data["results"]
    today = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    lines = ["## CourtListener case-law discovery", "",
             f"Retrieved (UTC): {today} | Court scope: {lookup.scope}",
             "", "**UNVERIFIED RESEARCH LEADS — not a citator or legal conclusion.**", ""]
    n = 0
    for row in rows:
        if n >= MAX_RESULTS:
            break
        if not isinstance(row, dict):
            continue
        path = row.get("absolute_url")
        match = OPINION_PATH.fullmatch(path) if isinstance(path, str) else None
        if not match:
            continue  # never print or follow an arbitrary or off-domain URL
        n += 1
        name = safe_text(row.get("caseName") or row.get("caseNameFull"))
        citations = row.get("citation")
        citation_text = ", ".join(safe_text(c, 100) for c in citations[:5] if isinstance(c, str)) if isinstance(citations, list) else safe_text(citations)
        lines += [
            f"{n}. **{name}**",
            f"   - Citation(s): {citation_text or 'Not provided'}",
            f"   - Court: {safe_text(row.get('court') or row.get('court_id') or row.get('courtId'))}",
            f"   - Date filed: {safe_text(row.get('dateFiled'))}",
            f"   - Provider status: {safe_text(row.get('status'))} (not independently verified)",
            f"   - [Open public case record]({BASE_URL}{path})", "",
        ]
    if n == 0:
        lines.append("No displayable opinion records returned. This does not establish that no relevant authority exists.")
    else:
        lines.append(f"Displayed {n} result(s) from one bounded API response. Search coverage and ranking are incomplete.")
    if lookup.scope == "florida-fourth":
        lines.append("Also search florida-appeals and verify the deciding district on each original opinion; historical district tagging may be incomplete.")
    lines += ["", "Open the opinion, confirm the citation and pinpoint, check current/subsequent treatment and adverse authorities, then import the public source into the private knowledge base. No result is automatically approved for filing."]
    return "\n".join(lines)


async def lookup_response(data):
    token = configured_token()
    if token is None:
        raise LookupError("Public legal lookup is disabled or not configured.", 503)
    lookup = parse_request(data)
    if lookup is None:
        return catalog()  # local-only; no API request
    return render_results(await fetch_cases(lookup, token), lookup)
