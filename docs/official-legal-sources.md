# Approved official legal research sources

The dedicated `langgraph-legal-motion` workflow can optionally extend CourtListener research with an independently bounded scan of official legal publishers. This is an additive, opt-in feature, not a general browser or an unrestricted search engine.

## Enable after a successful candidate build

In the private RunPod environment use:

    APP_DB=postgresql
    ENABLE_LANGGRAPH=true
    ENABLE_LEGAL_RESEARCH=true
    ENABLE_LEGAL_MOTION=true
    ENABLE_OFFICIAL_LEGAL_SOURCES=true
    ENABLE_WEB_SEARCH=false
    COURTLISTENER_API_TOKEN=<your existing private token>

There is no additional API key or public port for official sources. If the CourtListener token is absent, the automatic motion selector still works in official-only mode with the three enable flags and official-source opt-in above; no unauthenticated CourtListener request is sent. The manual CourtListener lookup stays disabled. Existing local evidence retrieval, other model aliases, databases, and privacy settings are unchanged. Redeploy a successfully published candidate pinned to its commit SHA; back up important case data first.

## Sources and what the implementation actually retrieves

| Publisher | Discovery/retrieval |
|---|---|
| Florida Supreme Court | Recent opinion index, public opinion PDFs, approved rule amendment index and relevant amendment PDFs |
| Florida District Courts of Appeal 1–6 | Recent written-opinion indexes; sample public opinion PDFs; select Fourth District or all Florida appellate districts by scope |
| U.S. Supreme Court | Current-term slip opinion index and public opinion PDFs |
| U.S. Court of Appeals, Eleventh Circuit | Published-opinion list and published opinion PDFs |
| Florida Senate | Publisher's annual-edition index and fixed relevant sections of Florida Statutes; optional historical editions |
| The Florida Bar | Publisher-linked current criminal and appellate procedure PDF compilations; recognized rule headings and excerpt pages |
| Office of the Law Revision Counsel, U.S. House | Selected current Title 28 habeas statutes (sections 2244 and 2254) |
| GovInfo | Selected historical Title 28 habeas statutes, when an edition is requested |
| Administrative Office of the U.S. Courts | Current national rule indexes and relevant linked federal criminal/evidence/habeas rule PDFs |

The CourtListener connector remains the broad historical case-law discovery method. If CourtListener supplies an official download URL that matches a recognized opinion-PDF path, the workflow can independently retrieve it and check long exact-text overlap with CourtListener material. Only a matched public PDF is attached as a separate official copy; the original principal-opinion passages and their normalized text hash are preserved. A physical page is assigned only when the full original passage matches exactly one PDF page; a separate hash records the entire official PDF text. This avoids accidentally replacing principal-opinion text with a dissent, concurrence or syllabus in the same PDF. This establishes source overlap, not proof of identity, court finality, accurate reporter pagination, or subsequent treatment.

Official recent-index discovery is independent of CourtListener. The system scans the selected indexes, samples up to 12 recent opinion PDFs round-robin and ranks text locally against fixed public legal topic templates. It checks source response type, exact approved destination, bounded bytes and extracted text. Rule and statute excerpts are likewise selected from recognized public sections and PDF rule headings. CourtListener outages or missing credentials do not prevent official-source research when this option is enabled. A 270-second CourtListener phase timeout retains completed citation-matched results and leaves time for the independent official phase. The report distinguishes unavailable indexes, unconfirmed text, sampled and matched PDF counts, and discovery-only leads. No full historical official-court archive crawling, Google/Bing search, general web search, docket scraping, private case search or automatic filing is provided.

For recent opinions available only as slip PDFs, a source PDF identifier is used rather than an invented reporter citation. The independent review must consider whether the located text is from a majority opinion, concurrence, dissent, syllabus, or separate writing; machine text matching is not a holding or finality determination. The source PDF page is an actual 1-based physical page number, verified by exact normalized quotation containment, not necessarily the printed number or Southern Reporter/U.S. Reports page. Original PDFs are linked and hashed, but not automatically placed into the persistent Knowledge collection. Scanned PDFs without usable text, changed website layouts, server restrictions, unavailable links, or unrecognized URLs are reported as unavailable; they are not bypassed.

## Current and historical law

Try a focused synthetic request, such as:

> Determine the applicable rule for a hypothetical postconviction motion and identify current Florida appellate opinions about Rule 3.850. Find the current rule compilation and approved amendments, with source links and page references. Flag any unresolved effective dates.

For a historical statute comparison, explicitly specify statutory edition years, e.g.:

> Research Florida expert-evidence standards. Compare the latest publisher-listed statutory edition against the 2019 and 2020 editions where available, identify text differences, and distinguish publication edition from effective date.

The model can select up to two public statutory edition years from 1997 through the current calendar year. It retrieves the latest edition shown by the Florida Senate (rather than assuming that the calendar year equals the published edition) and compares normalized text hashes for retrieved editions of the same section. Equal hashes establish normalized text equality, not historical legal applicability. Different hashes are a prompt for independent comparison. Current rules pamphlets may lag individual effective amendments; the Florida Supreme Court approved-amendment index supplies further leads. Federal rule site notices and applicable effective dates also need independent review. Historical rule compilations and historical statutes outside the fixed section catalog require manual official-source research. An authority register includes publisher, URL, source/edition status, date or edition if available, exact passages, PDF page when matched, and unresolved current validity/effective date.

## Limits and privacy

- No private case text, names, case numbers, filenames, document contents, history, or model-written free-text queries are sent to an official website. Topic selections, fixed public resource paths, public opinion IDs/citations, and selected public statutory edition years can reveal legal interests. The user has opted into this additional public research.
- Official HTTP requests have no CourtListener token, no cookies or auth, no proxy auto-configuration, and no automatic redirects. Exact HTTPS domains, fixed index/section URLs and narrow PDF path patterns are enforced; only links from a fetched official index or provider public opinion record are eligible for follow-up. No arbitrary URLs are accepted from users or LLMs. The CourtListener token remains restricted to the router. This is an application boundary, not a full infrastructure network sandbox.
- Official processing uses a resource-limited PDF parsing subprocess without provider credentials and without shell execution. It extracts text only, not OCR for scanned PDFs. It does not execute document code. Site layout or link format changes can reduce coverage; review reported errors.
- At most six additional official sources, 42 official requests, 12 recent sampled opinion PDFs, 2,200 characters per selected official source, two historical years and a 210-second official phase are permitted in a run. CourtListener result limits remain unchanged; its phase now has a separate 270-second time cap. The entire legal research gateway is capped at 540 seconds. Narrow the question if context length, source availability or model runtime becomes a constraint.
- These are research aids, not a comprehensive citator. A current publisher page does not conclusively establish that a case remains good law or a statute/rule applied on the relevant date. The draft continues to be expressly **NOT filing-ready** and needs official originals, comprehensive treatment review, and qualified human review.

## Verification

The build gates run `tests/test_official_legal.py`, which uses synthetic HTTP fixtures and actual isolated PDF extraction to validate official URLs, blocked redirects/unapproved destinations, exact source page quotation checks, latest/historical edition matching, and official fallback when CourtListener is unavailable, unconfigured, or times out. The regression also verifies that matching a bundled official PDF preserves the original principal opinion rather than substituting dissenting text. Existing legal-motion and model-routing regressions still run. The Docker context allowlist explicitly includes the legal-motion module, official source adapter and PDF parser.

Live RunPod verification is still required: confirm the new image builds, try the synthetic prompts above, confirm actual official links and source text against official documents, check amendment dates, verify invalid/unavailable sources are honestly flagged, and confirm general web search is disabled. Disable the additional official-source capability by setting `ENABLE_OFFICIAL_LEGAL_SOURCES=false` and restarting. The previously configured CourtListener-only legal motion workflow remains available with a valid token. To disable all external legal research, set `ENABLE_LEGAL_RESEARCH=false` and restart.
