"""Bounded searches of approved public official-law sources.

No private texts, model-supplied URLs, search terms, cookies or API credentials
are sent. Query topics select fixed resources; relevance ranking occurs locally.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

FLAG = "ENABLE_OFFICIAL_LEGAL_SOURCES"
MAX_HTML = 2_000_000
MAX_PDF = 12_000_000
MAX_OFFICIAL = 6
MAX_EXCERPT = 2200
MAX_INDEX_PDFS = 12
MAX_CALLS = 42
FL_HOSTS = {"supremecourt.flcourts.gov", "flcourts-media.flcourts.gov"} | {
    f"{i}dca.flcourts.gov" for i in range(1, 7)
}
SC_HOST = "www.supremecourt.gov"
CA_HOST = "media.ca11.uscourts.gov"
BAR = "https://www.floridabar.org/Rules/CTproc/"
SENATE = "https://www.flsenate.gov/Laws/Statutes"
RULE_AMENDMENTS = "https://supremecourt.flcourts.gov/case-information/opinions/Amendments-to-Approved-Rules"
COURTS = {
    "florida-supreme": ("Florida Supreme Court", "https://supremecourt.flcourts.gov/case-information/opinions/most-recent-opinions"),
    "us-supreme": ("U.S. Supreme Court", "https://www.supremecourt.gov/opinions/slipopinion"),
    "eleventh-circuit": ("U.S. Court of Appeals, Eleventh Circuit", "https://media.ca11.uscourts.gov/opinions/pub/searchpage.php?begin=0&numBegin=1"),
}
COURTS.update({f"florida-{key}": (f"Florida District Court of Appeal ({i})",
              f"https://{i}dca.flcourts.gov/Opinions/Most-Recent-Written-Opinions?searchtype=opinions")
              for i, key in enumerate(("first", "second", "third", "fourth", "fifth", "sixth"), 1)})
DCA_KEYS = ["florida-fourth", "florida-first", "florida-second", "florida-third", "florida-fifth", "florida-sixth"]
# Fixed public statute/rule identifiers. No case-specific information is embedded.
FL_SECTIONS = {
    "digital-search": ("0933.02", "0933.05"), "digital-acquisition": ("0933.02", "0933.05"),
    "warrant-scope": ("0933.05", "0933.07"), "suppression": ("0933.05",),
    "warrant-exceptions": ("0933.02",), "authentication": ("0090.901",),
    "hearsay": ("0090.801", "0090.803"), "expert-evidence": ("0090.702",),
    "human-trafficking": ("0787.06",), "sex-offense-elements": ("0800.04",),
}
# Rule number plus collection. Current compilation is not proof of historical applicability.
FL_RULES = {
    "rule-3850": ("3.850",), "postconviction-procedure": ("3.850",),
    "ineffective-assistance": ("3.850",), "suppression-counsel": ("3.190", "3.850"),
    "failure-to-investigate": ("3.850",), "cumulative-prejudice": ("3.850",),
    "newly-discovered-evidence": ("3.850", "3.600"),
    "digital-search": ("3.190",), "digital-acquisition": ("3.190",),
    "warrant-scope": ("3.190",), "suppression": ("3.190",),
    "warrant-exceptions": ("3.190",), "disclosure": ("3.220",),
    "charging-notice": ("3.140",), "juror-bias": ("3.300", "3.310"),
    "sufficiency": ("3.380",), "federal-habeas": ("9.141",),
    "motion-property": ("3.190",),
}
FED_RULES = {
    "federal-habeas": ("rules-governing-section-2254-and-section-2255-proceedings", "4"),
    "digital-search": ("federal-rules-criminal-procedure", "41"),
    "digital-acquisition": ("federal-rules-criminal-procedure", "41"),
    "warrant-scope": ("federal-rules-criminal-procedure", "41"),
    "suppression": ("federal-rules-criminal-procedure", "12"),
    "disclosure": ("federal-rules-criminal-procedure", "16"),
    "authentication": ("federal-rules-evidence", "901"),
    "expert-evidence": ("federal-rules-evidence", "702"),
    "hearsay": ("federal-rules-evidence", "801"),
}
USCOURTS_BASE = "https://www.uscourts.gov/forms-rules/current-rules-practice-procedure/"
FISCAL_YEAR_MIN = 1997


def enabled():
    return os.getenv(FLAG, "false").lower() == "true"


def normalize(text):
    return " ".join(text.split())


def safe_label(text, limit=180):
    # All display labels come from public metadata only, not executable markup.
    return "".join(c for c in normalize(text) if c.isalnum() or c in " .,:;'-–’§/()")[:limit].strip()


def clean_url(value):
    if not isinstance(value, str) or len(value) > 800 or not value.isascii() or any(c.isspace() for c in value):
        return None
    try:
        p = urlsplit(value)
        if p.scheme != "https" or p.username or p.password or p.port or p.netloc != p.hostname:
            return None
    except ValueError:
        return None
    if not re.fullmatch(r"/[A-Za-z0-9_./-]*", p.path) or "//" in p.path or ".." in p.path.split("/"):
        return None
    return urlunsplit((p.scheme, p.netloc, p.path, p.query, ""))


def opinion_url(value):
    u = clean_url(value)
    if not u:
        return None
    p = urlsplit(u)
    if p.query:
        return None
    if p.hostname in FL_HOSTS and re.fullmatch(r"/content/download/\d+/(?:opinion|file)/Opinion_[A-Za-z0-9_.-]+\.pdf", p.path, re.I):
        return u
    if p.hostname == SC_HOST and re.fullmatch(r"/opinions/\d{2}pdf/[A-Za-z0-9_.-]+\.pdf", p.path):
        return u
    if p.hostname == CA_HOST and re.fullmatch(r"/opinions/pub/files/[A-Za-z0-9_.-]+\.pdf", p.path):
        return u
    return None


def rule_pdf_url(value):
    u = clean_url(value)
    if not u:
        return None
    p = urlsplit(u)
    if p.query:
        return None
    if p.hostname == "www-media.floridabar.org" and re.fullmatch(r"/uploads/\d{4}/\d{2}/[A-Za-z0-9_.-]+\.pdf", p.path, re.I):
        return u
    if p.hostname == "www.uscourts.gov" and re.fullmatch(r"/(?:sites/default/files|file)/[A-Za-z0-9_./-]+\.pdf", p.path, re.I):
        return u
    return None


def allowed_url(value):
    u = clean_url(value)
    if u in {BAR, SENATE, RULE_AMENDMENTS} or u in {x[1] for x in COURTS.values()}:
        return u
    if u in {USCOURTS_BASE + rule[0] for rule in FED_RULES.values()}:
        return u
    if opinion_url(u) or rule_pdf_url(u):
        return u
    if not u:
        return None
    p = urlsplit(u)
    if p.query:
        return None
    # Exact fixed section names plus validated public edition years.
    sections = {s for values in FL_SECTIONS.values() for s in values}
    if p.hostname == "www.flsenate.gov":
        match = re.fullmatch(r"/Laws/Statutes/(\d{4})/(\d{4}\.\d{2,4})", p.path)
        if match and FISCAL_YEAR_MIN <= int(match[1]) <= dt.date.today().year and match[2] in sections:
            return u
    if p.hostname == "uscode.house.gov" and re.fullmatch(r"/us/usc/t28/s(?:2244|2254)/", p.path):
        return u
    if p.hostname == "www.govinfo.gov":
        match = re.fullmatch(r"/content/pkg/USCODE-(\d{4})-title28/html/USCODE-\1-title28-partVI-chap153-sec(?:2244|2254)\.htm", p.path)
        if match and FISCAL_YEAR_MIN <= int(match[1]) <= dt.date.today().year:
            return u
    return None


class PageParser(HTMLParser):
    """Collect plain text and links with containing table-row text."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text = []
        self.links = []
        self.row = None
        self.anchor = None
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        info = dict(attrs)
        if tag in {"script", "style", "head", "noscript"}:
            self.hidden += 1
        if self.hidden:
            return
        if tag == "tr":
            self.row = {"text": [], "links": []}
        if tag == "a" and isinstance(info.get("href"), str):
            self.anchor = {"href": info["href"], "text": []}
        if tag in {"br", "p", "div", "td", "tr", "li", "h1", "h2", "h3", "h4"}:
            self.text.append(" ")
            if self.row is not None:
                self.row["text"].append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head", "noscript"} and self.hidden:
            self.hidden -= 1
            return
        if self.hidden:
            return
        if tag == "a" and self.anchor is not None:
            link = (self.anchor["href"], normalize("".join(self.anchor["text"])))
            if self.row is None:
                self.links.append((*link, ""))
            else:
                self.row["links"].append(link)
            self.anchor = None
        if tag == "tr" and self.row is not None:
            context = normalize("".join(self.row["text"]))
            self.links.extend((url, label, context) for url, label in self.row["links"])
            self.row = None
        if tag in {"p", "div", "td", "tr", "li", "h1", "h2", "h3", "h4"}:
            self.text.append(" ")

    def handle_data(self, data):
        if self.hidden:
            return
        self.text.append(data)
        if self.row is not None:
            self.row["text"].append(data)
        if self.anchor is not None:
            self.anchor["text"].append(data)


class RetrievalError(Exception):
    pass


class Client:
    def __init__(self, transport=None):
        self.transport = transport
        self.calls = 0
        self.lock = asyncio.Semaphore(3)
        self.cache = {}

    async def get(self, url, *, pdf=False):
        url = allowed_url(url)
        if not url or pdf != bool(opinion_url(url) or rule_pdf_url(url)):
            raise RetrievalError("URL outside official resource catalog")
        if url in self.cache:
            return self.cache[url]
        if self.calls >= MAX_CALLS:
            raise RetrievalError("Official request budget exhausted")
        self.calls += 1
        try:
            async with self.lock, httpx.AsyncClient(timeout=httpx.Timeout(14, connect=5),
                        trust_env=False, follow_redirects=False, transport=self.transport) as client:
                async with client.stream("GET", url, headers={"Accept": "application/pdf" if pdf else "text/html",
                      "User-Agent": "PrivateLegalResearch/1.0"}) as response:
                    # Never follow redirects or attach any auth/session credentials.
                    if response.status_code != 200:
                        raise RetrievalError("Official source unavailable")
                    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if mime not in ({"application/pdf", "application/octet-stream"} if pdf else {"text/html", "application/xhtml+xml"}):
                        raise RetrievalError("Unexpected official source type")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > (MAX_PDF if pdf else MAX_HTML):
                            raise RetrievalError("Official source size limit")
            result = bytes(data)
            if pdf and not result.startswith(b"%PDF-"):
                raise RetrievalError("Invalid public PDF")
            if not pdf or len(result) <= 2_000_000:
                self.cache[url] = result
            return result
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise RetrievalError("Official public request failed") from None

    async def page(self, url):
        data = await self.get(url)
        parser = PageParser()
        parser.feed(data.decode("utf-8", errors="replace"))
        parser.close()
        return parser

    async def pdf(self, url):
        data = await self.get(url, pdf=True)
        # A bounded worker handles untrusted public PDF bytes, with no secrets
        # in its environment, no shell, and resource/time limits.
        proc = await asyncio.create_subprocess_exec(sys.executable, "-I",
             str(Path(__file__).with_name("legal_pdf_worker.py")), stdin=asyncio.subprocess.PIPE,
             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
             env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(data), 35)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            raise
        if proc.returncode != 0 or len(stdout) > 8_000_000:
            raise RetrievalError("Public PDF could not be extracted")
        try:
            pages = json.loads(stdout)
            if not isinstance(pages, list) or not all(isinstance(x, str) for x in pages):
                raise ValueError
        except ValueError:
            raise RetrievalError("Invalid extracted PDF")
        return pages, hashlib.sha256(data).hexdigest()


def unique(items):
    return list(dict.fromkeys(items))


def ordered_scopes(searches):
    scopes = []
    for search in searches:
        key = search["court"]
        if key == "all":
            scopes += ["florida-supreme"] + DCA_KEYS + ["us-supreme", "eleventh-circuit"]
        elif key == "florida-appeals":
            scopes += DCA_KEYS
        elif key in COURTS:
            scopes.append(key)
    return unique(scopes)


def topic_score(text, query):
    # Match quoted legal phrases and meaningful terms from the fixed catalog.
    lower = text.lower()
    phrases = re.findall(r'"([^"]+)"', query.lower())
    score = sum(3 for phrase in phrases if phrase in lower)
    terms = set(re.findall(r"[a-z]{5,}", query.lower())) - {
        "criminal", "motion", "evidence", "court", "search", "warrant", "relief", "counsel",
    }
    return score + sum(1 for term in terms if re.search(r"\b" + re.escape(term) + r"\b", lower))


def page_passages(pages, query, *, max_chars=MAX_EXCERPT):
    windows = []
    for page, text in enumerate(pages, 1):
        text = normalize(text)
        for i in range(0, len(text), 900):
            part = text[i:i+1150]
            if len(part) >= 20:
                windows.append((topic_score(part, query), page, i, part))
    windows.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen, page_nums = [], []
    for _, number, _, text in windows[:2]:
        remaining = max_chars - sum(map(len, chosen))
        if remaining >= 20:
            chosen.append(text[:remaining])
            page_nums.append(number)
    return chosen, page_nums


def public_links(parser, base, checker):
    result = []
    seen = set()
    for href, label, row in parser.links:
        url = checker(urljoin(base, href))
        if url and url not in seen:
            seen.add(url)
            result.append((url, label, row))
    return result


def record(*, kind, name, citation, court, url, topic, text, passages, pages=None,
           artifact_hash=None, edition="", status="Official source retrieved; applicability unverified"):
    return {"source_kind": kind, "name": safe_label(name), "citations": [safe_label(citation)],
            "court": safe_label(court), "date": safe_label(edition or "retrieved edition"),
            "status": status, "url": url, "topic": topic, "opinion_type": kind,
            "ocr": False, "text_sha256": hashlib.sha256(normalize(text).encode()).hexdigest(),
            "artifact_sha256": artifact_hash, "full_text_in_model": False, "passages": passages,
            "passage_pages": pages or [None]*len(passages),
            "treatment_status": "current validity/effective date not comprehensively verified",
            "treatment_leads": []}


def statute_text(page, section, year):
    text = normalize("".join(page.text))
    number = section.lstrip("0")
    if not re.search(rf"\b{year}\s+Florida Statutes\b", text, re.I):
        raise RetrievalError("Statute edition did not match")
    match = re.search(r"F\.S\.\s*" + re.escape(number) + r"\s+" + re.escape(number) + r"\b", text, re.I)
    if not match:
        raise RetrievalError("Statute section identity did not match")
    body = text[match.end()-len(number):]
    # Florida Senate section pages mark the legislative history at the end.
    end = re.search(r"\bHistory\s*[.—–-]", body)
    if not end:
        raise RetrievalError("Statute body boundary unrecognized")
    body = body[:end.start()].strip()
    if len(body) < 50:
        raise RetrievalError("Statute text missing")
    return body


def rule_text_pages(pages, number):
    start = re.compile(r"(?im)^\s*RULE\s+" + re.escape(number) + r"\.?\s+(?=\S)")
    next_rule = re.compile(r"(?im)^\s*RULE\s+\d+(?:\.\d+)?\.?\s+(?=\S)")
    selected, labels = [], []
    for i, text in enumerate(pages):
        m = start.search(text)
        if not m or re.search(r"\.{4,}", text) or len(normalize(text[m.start():])) < 80:
            continue  # skip table of contents and empty/ambiguous entries
        portion = text[m.start():]
        following = next_rule.search(portion, max(1, m.end()-m.start()))
        if following:
            portion = portion[:following.start()]
        text1 = normalize(portion)
        if len(text1) < 80:
            continue
        selected.append(text1[:MAX_EXCERPT])
        labels.append(i+1)
        if not following and i+1 < len(pages) and len(text1) < MAX_EXCERPT:
            nxt = pages[i+1]
            m2 = next_rule.search(nxt)
            part = normalize(nxt[:m2.start()] if m2 else nxt)[:MAX_EXCERPT-len(text1)]
            if len(part) >= 20:
                selected.append(part); labels.append(i+2)
        break
    if not selected:
        raise RetrievalError("Specific rule text was not located")
    return selected, labels


def matched_public_opinion(source, pages):
    # Exact long text overlap protects against mismatched provider download URLs.
    full = normalize(" ".join(pages)).lower()
    for part in source["passages"]:
        words = normalize(part).lower().split()
        for i in range(0, max(0, len(words)-15), 12):
            segment = " ".join(words[i:i+16])
            if len(segment) >= 80 and segment in full:
                return True
    return False


async def research(plan, topics, courtlistener_sources, *, transport=None, pdf_reader=None, output=None):
    """Search official indexes and fixed rule/statute sections; report coverage gaps."""
    c = Client(transport)
    if pdf_reader is not None:
        c.pdf = pdf_reader  # local synthetic testing only
    if output is None:
        output = {"authorities": [], "coverage": [], "comparisons": [], "verified_opinions": {}}
    searches = plan["searches"]
    keys = unique([x["topic"] for x in searches])
    def note(url, status, **kw):
        output["coverage"].append(dict(url=url, status=status, **kw))
    async def guard_pdf(url):
        try:
            return await c.pdf(url)
        except (RetrievalError, asyncio.TimeoutError, OSError):
            return None
    async def guard_page(url):
        try:
            return await c.page(url)
        except (RetrievalError, asyncio.TimeoutError, ValueError):
            return None

    # Discover latest statutory edition from the publisher instead of assuming
    # January 1 changes the yearly codification. Historical years are public
    # edition choices, not dates of private case events.
    statute_pairs = unique([(k, s) for k in keys for s in FL_SECTIONS.get(k, ())])
    if statute_pairs:
        page = await guard_page(SENATE)
        year = None
        if page:
            match = re.search(r"\b(20\d{2}|19\d{2})\s+Florida Statutes\b", normalize("".join(page.text)), re.I)
            if match and FISCAL_YEAR_MIN <= int(match[1]) <= dt.date.today().year:
                year = int(match[1])
        note(SENATE, f"publisher lists edition {year}" if year else "current edition unconfirmed")
        years = unique(([year] if year else []) + plan.get("statute_years", []))
        versions = {}
        for topic, section in statute_pairs[:2]:
            for yr in years:
                if len(output["authorities"]) >= 3:
                    break
                url = f"{SENATE}/{yr}/{section}"
                p = await guard_page(url)
                try:
                    if not p:
                        raise RetrievalError
                    text = statute_text(p, section, yr)
                except RetrievalError:
                    note(url, "statute edition/section unavailable or unconfirmed")
                    continue
                name = f"Florida Statutes section {section.lstrip('0')}"
                item = record(kind="official-statute", name=name, citation=f"Fla. Stat. § {section.lstrip('0')} ({yr})",
                     court="Florida Senate", url=url, topic=topic, text=text, passages=[text[:MAX_EXCERPT]], edition=str(yr),
                     status="Publisher-listed annual edition; effective date must be checked")
                versions.setdefault(section, []).append((yr, item["text_sha256"]))
                output["authorities"].append(item)
                note(url, "edition and statutory section text matched")
        for section, records in versions.items():
            if len(records) > 1:
                output["comparisons"].append({"section": section.lstrip("0"), "editions": [r[0] for r in records],
                    "result": "normalized section text identical" if len({r[1] for r in records}) == 1 else "normalized section text differs; review amendments and effective dates"})

    # Florida Bar current compiled rules are dynamic links; approved court
    # amendments are searched independently below. Keep compilations labeled.
    rules = unique([(k, n) for k in keys for n in FL_RULES.get(k, ())])
    if rules:
        bar = await guard_page(BAR)
        note(BAR, "rule compilation index retrieved" if bar else "rule compilation index unavailable")
        if bar:
            links = public_links(bar, BAR, rule_pdf_url)
            for topic, number in rules[:2]:
                if len(output["authorities"]) >= 4:
                    break
                chapter = "3" if number.startswith("3.") else "9"
                label_phrase = "criminal procedure" if chapter == "3" else "appellate procedure"
                link = next((x for x in links if label_phrase in x[1].lower() and f"chapter {chapter}" in x[1].lower()), None)
                if not link:
                    note(BAR, f"chapter {chapter} PDF link not found"); continue
                result = await guard_pdf(link[0])
                try:
                    if not result:
                        raise RetrievalError
                    pages, digest = result
                    passages, indices = rule_text_pages(pages, number)
                except RetrievalError:
                    note(link[0], f"rule {number} text unavailable or ambiguous"); continue
                entry = record(kind="official-rule", name=f"Florida Rule of {label_phrase.title()} {number}",
                    citation=f"Fla. R. {'Crim.' if chapter == '3' else 'App.'} P. {number}", court="Florida Bar compilation",
                    url=link[0], topic=topic, text=" ".join(pages), passages=passages, pages=indices,
                    artifact_hash=digest, edition="publisher-listed compilation",
                    status="Publisher-linked compilation; check Florida Supreme Court amendments/effective dates")
                output["authorities"].append(entry)
                note(link[0], f"rule {number} heading and page text located")
        amendments = await guard_page(RULE_AMENDMENTS)
        note(RULE_AMENDMENTS, "approved-rule amendment index retrieved" if amendments else "amendment index unavailable")
        if amendments:
            for url, label, context in public_links(amendments, RULE_AMENDMENTS, opinion_url):
                combined = (label + " " + context).lower()
                if len(output["authorities"]) >= 5:
                    break
                if not any(x in combined for x in ("rules of criminal procedure", "rules of appellate procedure")):
                    continue
                result = await guard_pdf(url)
                if not result:
                    note(url, "official amendment PDF unavailable"); continue
                pages, digest = result
                selected_rule = next(((topic, number) for topic, number in rules if re.search(r"\b"+re.escape(number)+r"\b", " ".join(pages))), None)
                if selected_rule is None:
                    continue
                topic, number = selected_rule
                passages, indices = page_passages(pages, '"' + number + '" "effective"')
                if passages:
                    output["authorities"].append(record(kind="official-amendment", name=f"Florida Supreme Court rule amendment (Rule {number})",
                        citation=f"Official amendment PDF {Path(urlsplit(url).path).stem}", court="Florida Supreme Court",
                        url=url, topic=topic, text=" ".join(pages), passages=passages, pages=indices, artifact_hash=digest,
                        status="Amendment source retrieved; effective date and rule version must be checked"))
                    note(url, "rule number located in amendment PDF")
                    break

    # For federal topics fetch the current House US Code section and selected
    # historical GovInfo editions, plus relevant national court-rule PDF.
    if "federal-habeas" in keys:
        for section in ("2254", "2244"):
            if len(output["authorities"]) >= 5:
                break
            urls = [(f"https://uscode.house.gov/us/usc/t28/s{section}/", "publisher current")]
            urls += [(f"https://www.govinfo.gov/content/pkg/USCODE-{yr}-title28/html/USCODE-{yr}-title28-partVI-chap153-sec{section}.htm", str(yr))
                    for yr in plan.get("statute_years", [])]
            for url, edition in urls:
                if len(output["authorities"]) >= 5:
                    break
                page = await guard_page(url)
                text = normalize("".join(page.text)) if page else ""
                heading = {"2254": "State custody; remedies in Federal courts", "2244": "Finality of determination"}[section]
                # Require the exact section heading and opening subsection, not
                # navigation, cross-references or an index entry alone.
                match = re.search(r"(?:§\s*|Sec\.\s*)"+section+r"[. -]*"+re.escape(heading)+r"\s*\(a\)", text, re.I)
                if not match:
                    note(url, "federal statute section text unconfirmed"); continue
                body = text[match.start():]
                end = re.search(r"\b(?:Editorial Notes|Historical and Revision Notes|References in Text|Statutory Notes and Related Subsidiaries)\b", body, re.I)
                if end:
                    body = body[:end.start()]
                if len(body) < 80:
                    note(url, "federal statute text missing"); continue
                part = body[:MAX_EXCERPT]
                output["authorities"].append(record(kind="official-statute", name=f"28 U.S.C. section {section}",
                     citation=f"28 U.S.C. § {section} ({edition})", court="U.S. House / GovInfo", url=url,
                     topic="federal-habeas", text=body, passages=[part], edition=edition, status="Public code edition; effective date must be checked"))
                note(url, "federal code section heading and text located")
    federal_scopes = any(x["court"] in ("all", "us-supreme", "eleventh-circuit") for x in searches)
    if federal_scopes:
        for topic in keys:
            if topic not in FED_RULES or len(output["authorities"]) >= 5:
                continue
            slug, number = FED_RULES[topic]
            index = USCOURTS_BASE + slug
            page = await guard_page(index)
            note(index, "federal rule index retrieved" if page else "federal rule index unavailable")
            if not page:
                continue
            links = public_links(page, index, rule_pdf_url)
            target = "section 2254" if slug.startswith("rules-governing") else slug.replace("-", " ")
            link = next((x for x in links if target in x[1].lower() and "proposed" not in x[1].lower()), None)
            if not link:
                note(index, "published rules PDF link not located"); continue
            result = await guard_pdf(link[0])
            try:
                if not result: raise RetrievalError
                pages, digest = result
                passages, indices = rule_text_pages(pages, number)
            except RetrievalError:
                note(link[0], "selected federal rule text unavailable"); continue
            output["authorities"].append(record(kind="official-rule", name=f"{slug.replace('-', ' ').title()} Rule {number}",
                 citation=f"Rule {number}, {slug.replace('-', ' ')}", court="Administrative Office of the U.S. Courts",
                 url=link[0], topic=topic, text=" ".join(pages), passages=passages, pages=indices,
                 artifact_hash=digest, status="Publisher-linked federal rules pamphlet; recently effective amendments may be separate; check index notices and applicable version"))
            break

    # Independent official decision discovery: read recent official indexes,
    # sample at most 12 public PDFs round-robin by court, rank local full text.
    scopes = ordered_scopes(searches)
    queues = []
    matched = []
    index_pages = await asyncio.gather(*(guard_page(COURTS[key][1]) for key in scopes))
    for key, page in zip(scopes, index_pages):
        court, index = COURTS[key]
        links = public_links(page, index, opinion_url) if page else []
        report = {"url": index, "status": "index retrieved" if page else "official index unavailable",
                  "indexed": len(links), "text_examined": 0, "matched": 0}
        output["coverage"].append(report)
        if links:
            queues.append((court, key, links[:4], report))
    seen = set()
    for i in range(4):
        for court, key, links, report in queues:
            if len(seen) >= MAX_INDEX_PDFS or i >= len(links):
                continue
            url, label, context = links[i]
            if url in seen: continue
            seen.add(url)
            result = await guard_pdf(url)
            if not result: continue
            pages, digest = result
            text = normalize(" ".join(pages))
            if len(text) < 80: continue
            report["text_examined"] += 1
            relevant = [s["topic"] for s in searches if key in ordered_scopes([s])]
            if not relevant: continue
            score, topic = max((topic_score(text, topics[t]), t) for t in relevant)
            if score < 3: continue
            report["matched"] += 1
            passages, indices = page_passages(pages, topics[topic])
            if not passages: continue
            # Use only official index label or docket filename, never infer a
            # party name or a reporter citation from model text.
            filename = Path(urlsplit(url).path).stem
            name = label if " v. " in label.lower() else filename.replace("_", " ")
            date = re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", context)
            matched.append((score, record(kind="official-opinion", name=name, citation=f"Official slip PDF {filename}",
                court=court, url=url, topic=topic, text=text, passages=passages, pages=indices,
                artifact_hash=digest, edition=date.group() if date else "official index release date unconfirmed",
                status="Recent official PDF; opinion type, publication, revision and finality require human verification")))
    # Preserve room for recent-case discovery and report remaining candidates as leads.
    matched.sort(key=lambda pair: -pair[0])
    remaining = MAX_OFFICIAL-len(output["authorities"])
    for _, item in matched[:remaining]:
        output["authorities"].append(item)
    output["coverage"].extend({"url": item["url"], "status": "relevant recent official PDF (discovery lead; not promoted)"}
                              for _, item in matched[remaining:])
    # Verify CourtListener public source links only when they match the strict
    # official opinion path catalog. No input or model URL is used.
    for source in courtlistener_sources[:6]:
        url = opinion_url(source.get("download_url"))
        if not url:
            continue
        result = await guard_pdf(url)
        if result and matched_public_opinion(source, result[0]):
            pages, digest = result
            # The official PDF may bundle a syllabus, concurrences and dissents.
            # Never replace the provider's principal-opinion passages with ranked
            # text from that bundle. Map a page only if the entire original
            # passage occurs verbatim on exactly one physical page.
            normalized_pages = [normalize(p) for p in pages]
            indices = []
            for passage in source["passages"]:
                matches = [i for i, page in enumerate(normalized_pages, 1) if normalize(passage) in page]
                indices.append(matches[0] if len(matches) == 1 else None)
            output["verified_opinions"][source["id"]] = {
                "official_url": url, "artifact_sha256": digest, "passage_pages": indices,
                "official_pdf_text_sha256": hashlib.sha256(normalize(" ".join(pages)).encode()).hexdigest(),
            }
            note(url, "official opinion retrieved; principal-opinion text preserved; exact full-passage PDF page matches only")
        else:
            note(url, "official opinion unavailable or text overlap not established")

    return output
