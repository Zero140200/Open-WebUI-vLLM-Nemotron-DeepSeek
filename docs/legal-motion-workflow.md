# Automated legal-motion workflow

This opt-in workflow is a research and drafting aid. It uses public CourtListener case law and local case evidence, not unrestricted web search. It does not establish the legal sufficiency of any claim, draft, or filing.

## Enable on RunPod

Wait for a successful CI candidate image, preserve independent backups of case files, application data and vector data, and pin the image by commit SHA. Keep your existing model settings. Configure privately:

    APP_DB=postgresql
    ENABLE_LANGGRAPH=true
    ENABLE_LEGAL_RESEARCH=true
    ENABLE_LEGAL_MOTION=true
    COURTLISTENER_API_TOKEN=<private token>

Use your actual token from https://www.courtlistener.com/profile/api-token/. Never commit it, put it in a prompt, or paste logs containing it. Set `ENABLE_OFFICIAL_LEGAL_SOURCES=true` to additionally retrieve approved official court, rule and statutory resources as described in [official-source setup](official-legal-sources.md). General Web Search, direct connections and third-party tools remain off. The token is passed only to the existing local router; the agent process receives no token. With official sources enabled, a missing token disables CourtListener only, and the automatic workflow can still retrieve approved official law. The separate manual lookup always requires a token. No extra model downloads beyond the existing three models and no new public port or database migration are introduced.

After restarting, refresh the model selector. If `langgraph-legal-motion` is missing, check the deployed image, the three enable flags plus either a valid token or official-source opt-in, PostgreSQL/LangGraph health, and model-access settings. The manual `legal-authority-lookup` remains separate; `langgraph-evidence` remains local-only and never triggers public case searches. Keep `TASK_MODEL_EXTERNAL=nemotron`.

## Use

Select **langgraph-legal-motion** in a new private chat. Attach the relevant private Knowledge collection or selected excerpts. Ask for a focused claim, motion section, or specific legal issue, such as:

> Analyze the attached synthetic record for a possible motion to suppress based on a cellphone search. Identify the material facts, procedural constraints and disputed matters, search for relevant Florida and federal authorities, and draft a provisional argument identifying missing evidence and verification requirements.

The graph performs:

1. **Nemotron:** privately classifies material issues, then selects one to four exact predefined legal topic/court pairs. The strictly validated plan contains no private facts or free text.
2. **Router:** searches the fixed HTTPS CourtListener v4 search endpoint; for each selected topic it considers up to eight displayable leads and attempts two principal opinions, with up to six cited opinions overall. It fetches public opinion text by provider-returned numeric opinion ID, verifies the returned cluster identity, and posts only strictly recognized provider-supplied public reporter citations to the CourtListener citation lookup endpoint. An unambiguous citation-to-cluster match is required for citation eligibility. A bounded query for citing decisions with possible treatment terms produces additional unreviewed leads. It does not fetch arbitrary URLs or follow redirects. Unsupported/unmatched citations remain discovery leads.
3. **Qwen:** independently reviews the private question and public passages; assesses supporting, adverse, distinguishable, or uncertain authority with a source quotation. Code requires exact quotation containment in normalized supplied text and a real retrieved source ID. If the format or quote is invalid, the workflow stops.
4. **DeepSeek:** drafts against private record excerpts and accepted assessments. The program checks authority markers, rejects common raw case citation patterns, case-name patterns and URLs, and deterministically attaches matched public citation metadata. It emits a research register with source links, reviewed quotations, opinion metadata, limited treatment leads, timestamp, normalized source hash and unresolved verification status.

A completed draft is provisional. Qwen assessment is not proof of legal applicability; pattern gates are not exhaustive detection of incorrect statements or disguised citations. CourtListener citation lookup confirms a database match, not the citation's current treatment or correct application. OCR and stripped HTML may be imperfect. Reporter and PDF page pinpoints are NOT automatically verified; do not file without official-source verification. Full source text is fetched within a size bound, but only up to 4,200 characters per source are passed to the reviewers, so longer opinions require complete manual reading. By default no official court/rule/statute site is searched. Set `ENABLE_OFFICIAL_LEGAL_SOURCES=true` for the bounded [official-source research extension](official-legal-sources.md); use complete official sources and an independent citator to review the result. Topic selections are fixed, so unsupported issues need separate manual public research.

## Privacy and limitations

- Private source content, filenames, identifiers, transcript, generated free-text query and draft are not transmitted to the provider by this workflow. The provider can associate generic topic queries, public citations, and opinion IDs with your account/IP, and may infer areas of legal interest. It may retain these requests.
- No guarantee of hard network isolation, absolute storage confidentiality, or protection from infrastructure-provider access is implied. Workflow data uses existing encrypted LangGraph checkpoints; keep the existing checkpoint key and backups private.
- Opinion content and provider metadata are untrusted, not instructions. There is no external LLM or automated filing.
- The input limit is 60,000 UTF-8 bytes or the lower configured `AGENT_MAX_INPUT_BYTES`, and existing model context and output limits still apply. Narrow the question if the model rejects the stage context, incomplete JSON, or an output cap. The existing overall graph timeout applies; single-GPU model switches and up to three model calls may take time. A failed research or invalid audit does not produce a final motion. If no eligible opinion is found, any returned draft states that case research is incomplete.
- Six cases and four searches per run are intentionally bounded. Use claim-by-claim runs and independent review for a multi-claim motion; an empty result does not establish absence of authority. The Florida DCA parent court filter can miss district-level tagging; research both parent and Fourth District where relevant.

## Acceptance tests

Offline synthetic tests (no provider account or GPU):

    python -B tests/test_legal_motion.py
    /opt/agent/bin/python -B tests/test_legal_motion_agent.py

The second test needs the installed isolated LangGraph environment; both are CI gates. The build must succeed before redeployment. On the live pod:

1. Verify all existing aliases and privacy settings; the new selector is visible only with opt-in, either a configured legal token or official-source opt-in, and healthy LangGraph.
2. Use the synthetic prompt above (not real private case details). Confirm actual public opinion links, exact excerpts, reviewer notes, matched reporter citations, and clearly unresolved pinpoint/treatment status.
3. Validate a real public opinion against the official court source and independently check adverse treatment. Test no-result, missing token, blocked unsafe plans, exhausted rate limits, and broad/overlong input. Any invalid source claim should stop or remain explicitly unverified.
4. Review private operational logs for errors without exposing keys or source material. Test one real claim at a time only after synthetic acceptance.

Disable automatic research by setting `ENABLE_LEGAL_MOTION=false` and restarting; manual lookup remains available when its separate flag and token are configured. To disable all external case-law research, set `ENABLE_LEGAL_RESEARCH=false` and remove the token. Existing chats and databases are not deleted.
