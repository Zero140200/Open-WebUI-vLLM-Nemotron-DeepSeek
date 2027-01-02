# Private legal authorities + dedicated public case-law discovery

This optional feature is a discovery aid, not a source of legal advice, a comprehensive citator, or automatic approval of citations. It leaves the current Open WebUI version, private knowledge architecture, authentication, and general Web Search restrictions unchanged.

## A. Private legal authorities

1. Create or open your private Legal Authorities Knowledge collection (for example, K09 — Legal Authorities). Do not put private evidentiary records in the public lookup chat.
2. Import only lawfully obtained public opinions, statutes, court rules and amendments. Keep original PDF copies, date retrieved, issuing court, official URL and page numbers; OCR scanned sources if necessary and verify the actual indexed text.
3. Use Nemotron, DeepSeek or Qwen for local research/synthesis with the private Knowledge collection attached. Have another model independently review and verify the original opinion, exact quotation, pinpoint, jurisdiction, publication status, applicability, adverse decisions and subsequent treatment. Neither model is a citator.
4. Do not automatically treat model outputs or discovered cases as verified. Keep an authority register with source, retrieval date, disposition, review status, later treatment, applicability and limitations. Never include a citation in a filing solely because it was returned by this search.

## B. Enable dedicated public lookup

1. Wait for a successful candidate image build and the offline tests. Back up the existing source files, app database, Qdrant store and configuration, then redeploy a pinned tested image on the existing mounted volume. Do not deploy an untested candidate to the only copy of your data.
2. Obtain your own CourtListener API token from https://www.courtlistener.com/profile/api-token/ (API privileges/quotas depend on the account; check https://www.courtlistener.com/profile/api-usage/). Do not share credentials in a chat, commit them to GitHub or paste them into logs.
3. Set in the RunPod private template/environment:

       ENABLE_LEGAL_RESEARCH=true
       COURTLISTENER_API_TOKEN=<your private token>

   Keep `ENABLE_WEB_SEARCH=false`. The startup script enforces it and `ENABLE_DIRECT_CONNECTIONS=false` irrespective of incoming values. The new option is disabled by default. The token is passed only to the local router, not intentionally to WebUI, worker subprocesses, retrieval, the graph or the database services. A missing, blank or obvious placeholder token prevents alias discovery. The token is not verified with the external service until the first lookup.
4. After restart and sign-in, refresh the model list. Select **legal-authority-lookup** in a fresh, otherwise empty standard chat. It is a non-LLM service alias, not another neural checkpoint; no GPU switching. If it is missing, verify the candidate image/tag, both private settings, and your model-access settings without displaying the token. Keep general Web Search turned off in the Admin Panel. Do not change the default model or TASK_MODEL_EXTERNAL to the lookup alias.
5. Enter exactly:

       PUBLIC LEGAL CATALOG

   This lists commands locally without a network request. For each subsequent command, start a **new chat** with no history, tools, files, Knowledge attachments, case details or auto-inserted RAG text. Use the actual lookup alias, not an evidence-analysis preset. If Open WebUI injects additional content or unsupported fields, the request should be rejected rather than automatically rewritten. Do not remove the checks.

### Supported commands

    PUBLIC LEGAL SEARCH: rule-3850 florida-appeals
    PUBLIC LEGAL SEARCH: digital-search us-supreme
    PUBLIC LEGAL SEARCH: suppression-counsel eleventh-circuit
    PUBLIC LEGAL SEARCH: disclosure florida-supreme recent
    PUBLIC LEGAL CITATION: 466 U.S. 668

The command syntax is `PUBLIC LEGAL SEARCH: <topic> [court] [recent]`. Only exact topic and court keys in the displayed catalog are accepted. Omit the court or use `all` to search across jurisdictions. `recent` after a court adds a fixed previous-730-day date range. `PUBLIC LEGAL CITATION:` supports a volume, common U.S./federal/Southern reporter abbreviation and first page only. It does not accept party names, docket numbers, arbitrary text, URLs or private identifiers.

Results are limited to eight usable provider records from one API response. They include case name, available citation, court, filing date, reported publication/status, a CourtListener opinion link and UTC retrieval time. A missing or no-result response is not proof that authority does not exist. The lookup does not download full opinions or import them automatically; review source copies separately. A fourth-district-specific search may omit cases cataloged under the Florida DCA parent; also search `florida-appeals` and validate each actual district.

## Public legal source bookmarks

- CourtListener legal search API: https://wiki.free.law/c/courtlistener/help/api/rest/v4/search
- CourtListener court identifiers: https://www.courtlistener.com/help/api/jurisdictions/
- Florida Supreme Court opinions: https://supremecourt.flcourts.gov/case-information/opinions
- Florida court rules: https://www.floridabar.org/Rules/CTproc/
- Florida Legislature: https://www.leg.state.fl.us/
- U.S. Supreme Court: https://www.supremecourt.gov/
- GovInfo: https://www.govinfo.gov/

CourtListener is a case-law discovery source, not a substitute for official statutes, court-rule amendments, certified versions, comprehensive citators or qualified legal review. The API does not guarantee completeness, coverage of subsequent negative treatment, or binding status. For authorities outside the catalog, manually search these public sources using only public legal questions, and import approved public documents. Do not loosen the outbound command parser to permit arbitrary litigation context.

## Privacy model

- The authenticated loopback router accepts only one exact, narrow command (an optional system message is ignored, never forwarded); history, rich content, tool messages and explicit attachments are rejected. Even if a client includes other metadata, the outbound request contains only the allowed case-law query, fixed opinion type, optional preselected court, and provider authentication. No external LLM is contacted.
- The HTTP destination is fixed to CourtListener's HTTPS v4 opinion-search endpoint; redirects, unexpected schemas, oversized responses and errors are rejected. No arbitrary document links are fetched. Returned metadata is sanitized and only validated fixed-host opinion links are rendered; snippets and raw provider errors are not returned.
- The provider can associate public topic/citation queries with your account/IP and may retain them. The server cannot establish that a supplied reporter citation is public or that a topic selection is non-sensitive; only deliberately use public authorities. Your local WebUI may save lookup chats; existing RunPod/provider access, storage, and backup risks remain. This does not create a hard network sandbox around the entire deployment.
- Existing ordinary model chats and `langgraph-evidence` are not routed through this service. The explicitly opt-in [`langgraph-legal-motion`](legal-motion-workflow.md) workflow has a separate restricted research gateway. General Web Search, public chat sharing and direct connections remain disabled at startup. Do not enable general Web Search manually, and do not add third-party functions or tools that can send private material externally.

## Acceptance and rollback

Offline regression tests are run by the existing router test gate:

    python -B tests/test_legal_research.py

They use synthetic data and intercept outbound HTTP. On the live pod use a public catalog command, then a known public citation (e.g. 466 U.S. 668) and a generic topic. Confirm links point to the reported opinions, metadata is accurate, and unauthorized/free-text requests fail without producing results. Verify that normal Nemotron/DeepSeek/Qwen/optional LangGraph chats and private knowledge retrieval still work, that general Web Search is off, and that logs contain no token. Test with no private records or actual case details. API rate-limit, credential/entitlement, connectivity and live Open WebUI UI behavior cannot be proven by offline tests.

Disable the feature by removing the token and setting `ENABLE_LEGAL_RESEARCH=false`; restart or redeploy with the existing persisted data. The alias disappears. No schema migration or auto-import was introduced. Revoking an exposed token is still necessary; removing the environment variable alone does not revoke the remote credential. Keep independent backups.
