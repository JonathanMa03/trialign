# Dashboard specification

Status: research draft for review. The reset branch has no running dashboard, server or application framework. Endpoints, components and routes below are proposed interfaces.

## 1. Overview

The local dashboard lets clinicians and researchers supply eligibility text, inspect preparation, retrieve comparable trials and review explained comparisons. It should expose the evidence and uncertainty needed to judge a result without requiring users to understand model internals.

Deliverables: local interface and job API, input/review/search/comparison views, source inspection, exports, saved analyses, progress/logging and accessibility checks. The workflow must run independently of Modern AutoCrit. Model/provider settings are optional capabilities of the integrated modules.

Current stack: a minimal Python 3.11–3.13 package with no web dependencies. Proposed deployment is a loopback server and browser interface. Framework selection is open; no cloud hosting or authentication service is required for the initial local tool.

## 2. Scope

Owns presentation, explicit user choices, job orchestration API, saved-work discovery, settings and review actions. Source acquisition, grouping, model inference and metric calculations belong to the other modules.

In scope: I/E text/protocol/NCT input, preparation review, one-versus-one/one-versus-many search, counterpart review, comparison summaries, progress/cancellation and readable exports. Training controls may be a separate research view after training exists.

Out of scope initially: patient records, automatic enrollment decisions, clinical treatment advice, public multi-user hosting and a claimed eligibility-population percentage.

## 3. Functional Requirements

| ID / priority | Requirement and behavior | Preconditions → postconditions | Acceptance criteria |
| --- | --- | --- | --- |
| UI-FR-001 / Must Have | Offer three explicit source routes: supplied I/E text, protocol upload and NCT ID. | User selects input mode → validated extraction request. | Only relevant fields are active; submit is blocked for invalid input; selected trial/source is visible before execution. |
| UI-FR-002 / Must Have | Display extracted sections and prepared requirements beside recoverable source evidence. | Extraction/preparation artifact → review view. | Every displayed requirement can open its source, qualifiers, stage, I/E role and unresolved issues. Unknown and declared-empty sections differ visibly. |
| UI-FR-003 / Must Have | Support approve/correct/reject/defer review with explicit provenance and stale-result handling. | Current artifact version → saved decision and updated state. | Edits create a new version, invalidate dependent results and never silently modify completed saved analyses. |
| UI-FR-004 / Must Have | Offer direct A/B comparison and query-to-corpus search with explicit scope and candidate selection. | Available compatible profiles/index → comparison request. | Searchable selectors resolve exact IDs; typed ID text cannot retain an unrelated hidden selection. Candidate list reports source/version and retrieval method. |
| UI-FR-005 / Must Have | Show complete job lifecycle, progress, settings and cancellation. | Valid request → job record/events and terminal state. | Progress remains active through export/report writing. Cancellation stops new work and labels partial output. No hidden runtime or call cutoff. |
| UI-FR-006 / Must Have | Distinguish retrieval similarity, requirement assessments and available trial-level outputs. | Compatible result → summary plus evidence. | Unimplemented or unsupported scores show a reason; missing values are never zero. Direction, mixed cases and coverage are explicit. |
| UI-FR-007 / Must Have | Expose matched, unassigned and unresolved requirements from both trials. | Comparison result → filterable evidence tables and optional links. | Counts reconcile with profile groups; many-to-many membership is inspectable; matching gaps are reviewable rather than treated as confirmed absence. |
| UI-FR-008 / Must Have | Persist local saved analyses and exact settings/provenance, with readable exports. | Completed/partial job → saved artifact and export. | Saved list reads actual repository-local run files; deleted records disappear on refresh. Export preserves methods, uncertainty and review state. |
| UI-FR-009 / Must Have | Start and refresh without silently selecting trials or launching work. | Page load → blank active input and separate saved list. | No automatic comparison, paid request or model download. Settings use declared defaults and explicit edits. |
| UI-FR-010 / Should Have | Provide accessible interactive visuals grounded in result semantics. | Available embeddings/alignments/score contract → labeled visualization. | Colors/links/axes have legends; keyboard/source-table equivalents exist; no visual implies clinical meaning unsupported by its layout. |
| UI-FR-011 / Should Have | Expose only installed/available models and verified provider capabilities. | Capability response → selectable settings. | Unavailable encoders cannot launch; configurable budgets are visible; distinct proposer/critic choices preserve role separation. |

## 4. Non-Functional Requirements

- Local hosting: bind `127.0.0.1` by default. Remote/public use requires a separate authentication and deployment design.
- Proposed responsiveness targets: controls acknowledge within 200 ms absent heavy rendering; job events are shown within two seconds of backend emission; long work never blocks the UI thread. Verify on declared demo hardware.
- Accessibility target: WCAG 2.2 AA where applicable, with keyboard operation, focus visibility, text alternatives and sufficient contrast. Critical outcomes use words/icons as well as color; reduced-motion preference is respected.
- Reliability: page refresh can reconnect to an existing job through the saved/job list without initiating another run. Refresh starts blank; explicit resume/open restores a selected record.
- Privacy/security: secrets stay server-side, never appear in browser storage/logs/exports and are entered through appropriate secret fields if supported. Escape source text; no protocol/provider HTML execution. Uploaded paths are server-generated, with allowlisted file types and size limits.
- Reproducibility: save input/source versions, model/config revisions, scope filters, job status, timestamps, compute/API durations, usage and estimated cost with its price source/date or `unknown`.
- Scale: use bounded tables/virtualized lists for large result sets. Record supported profile/candidate counts; UI truncation must never silently truncate backend analysis.

## 5. Module Architecture

Proposed local application:

```text
Browser views → local job/review API → module services
                   ↓                      ↓
               event stream         immutable artifacts
                   ↓                      ↓
               activity view ← local run catalog
```

Proposed paths: `src/trialign/web/server.py`, `web/api.py`, `web/jobs.py`, `web/storage.py`, `web/static/` or equivalent frontend source. Exact framework/layout is an implementation decision after workflow review.

Suggested navigation, preserving earlier user preferences:

1. **Input and preparation**: source selection, provider/model settings, section/group review and execute action.
2. **Find and compare trials**: corpus search, direct A/B selection, requirement alignments and source review.
3. **Explanation**: available trial comparison outputs, matched/unmatched drivers and coverage.
4. **Activity and saved work**: output logs, effective settings, job details, export and saved records.

Use a fixed header and left navigation. Later views unlock when required artifacts exist; partial failures explain which actions remain available. Keep technical traces in Activity, with concise stage descriptions in the main workflow.

## 6. Interface Specifications

Proposed local HTTP API; no endpoints exist yet. Payload schemas import canonical contracts from the owning modules.

| Endpoint | Contract |
| --- | --- |
| `POST /api/jobs/extraction` | Multipart or JSON discriminated input; returns `202 {job_id, state, links}` after validation. |
| `POST /api/jobs/preparation` | Extraction artifact/version, profile scope and assistance config → job. |
| `POST /api/jobs/search` | Query profile/version, index/version, K and scope → job. |
| `POST /api/jobs/comparison` | A/B profile versions, available model/config IDs → job. |
| `GET /api/jobs/{id}` | Status, progress stage/counts, issues and available artifact IDs. |
| `GET /api/jobs/{id}/events` | SSE with monotonic event IDs, or documented polling equivalent with resume token. |
| `POST /api/jobs/{id}/cancel` | Idempotent cancellation request → current state; terminal jobs unchanged. |
| `GET /api/artifacts/{id}` | Typed artifact metadata/content; source access is explicit and path-restricted. |
| `POST /api/reviews` | Artifact/version, action, patch and actor → new review version; stale input returns `409`. |
| `GET /api/runs` | Current disk-backed saved analyses; missing/deleted files are not resurrected from stale memory. |
| `PATCH /api/runs/{id}` | Optional user note/title metadata with version check; result facts immutable. |
| `GET /api/runs/{id}/export?format=csv|json` | Consistent machine/readable export; XLSX/printable report conditional on selected dependencies. |
| `GET /api/capabilities` | Installed encoders, provider role/model capabilities, limits and defaults; excludes secrets. |

Invalid requests: `400/422`; missing artifact: `404`; stale version/incompatible dependency: `409`; input limit: `413`; unavailable local/provider dependency: `503`. Errors have `code`, readable `message`, optional `field`, `retryable`, and `job_id`. No raw stack trace or credential in user responses.

Use an idempotency token on job creation to prevent repeated clicks/network retries from duplicating paid work. Local mutation routes require same-origin validation and a per-session request token; do not enable wildcard CORS. Source text/IDs are escaped before rendering.

## 7. Data Specifications

`JobRecord`: job ID/type, status, source/profile/config versions, created/started/finished timestamps, effective settings snapshot, stage, completed/total units when known, issues, artifact IDs, usage, duration and error/cancellation reason.

States: `queued|running|cancel_requested|cancelled|needs_review|completed|failed|limited`. `limited` records the visible configured limit. Preparation `needs_review` is a normal terminal outcome, distinct from infrastructure failure. Unknown total work shows an indeterminate indicator; estimated progress must not be presented as measured completion.

Saved analyses use a proposed untracked `runs/` directory, one stable manifest per analysis plus referenced artifacts. Display title: date/time, selected trial IDs or supplied titles, status and optional editable note. Store timestamps in UTC and display local timezone. Filenames are sanitized readable hints; immutable run IDs remain the lookup key. The catalog reads only its versioned run-manifest schema and ignores unrelated files/subdirectories such as evaluation reports. Scan manifests on demand; corrupt entries are reported individually. Restart does not auto-resume paid jobs.

Source/profile IDs and review versions are required in every displayed result. Save method, score version and unresolved/missing counts. A query-to-many run stores one retrieval result and distinct candidate comparisons. UI selection state is separate from saved records and sensitive backend settings.

CSV evidence export must escape spreadsheet formula-leading strings and include trial/requirement IDs, source text/context, role/stage, alignment, assessment, review status and method. Include a metadata summary or companion artifact so a table cannot lose run provenance. Human-friendly rendering may shorten text visually; exports retain the full evidence.

## 8. Dependencies and Integration

Dashboard calls extraction/preparation/encoding service interfaces and reads evaluation reports. It never defines its own preparation rules, relevance labels or scoring formula.

Proposed backend: a small Python HTTP framework with asynchronous jobs or a worker queue appropriate for one local user. Avoid a database/server dependency unless concurrency and persistence measurements justify it. Frontend may use simple HTML/JS or a lightweight framework; plotting library choice is open pending accessibility and interaction needs.

No provider integration is required for deterministic preparation or cached local retrieval. API keys come from server environment or protected local configuration; `.env` support must be deliberately implemented. Provider model discovery can fail and must show its reason. Listing a model does not imply support for every role or parameter.

## 9. Behavioral Specification

### Main flow

1. Start local app with blank active fields and a disk-backed saved list.
2. User selects text, protocol or NCT route and supplies input; effective settings are visible.
3. Extraction/preparation run with stage progress; user checks sections, complete requirements and unresolved context.
4. User chooses profile scope and one-versus-one or corpus search. Confirm IDs/titles/source versions before expensive work.
5. Search returns a shortlist; user selects candidates for detailed comparison, with expected local/provider work disclosed.
6. Comparison views show evidence, method, status, coverage and available scores. Edits create new versions and mark prior displayed results stale.
7. Save/export preserves the analysis and its review history. Returning to a saved result is explicit.

### Visualization contract

- A/B alignment view: distinct trial colors and equal default node sizes; links represent accepted/proposed assignment groups with status legend. Selection is tied to actual selected IDs and retains the trial color. Multi-member groups are inspectable.
- A two-cluster layout may group nodes by trial for readability. Its spacing has no clinical-distance meaning. An embedding projection, if included, is a separate labeled exploratory view with projection method/version and distortion caveat.
- Contribution bars require an approved aggregation contract and exact reconciliation to the displayed score. Unmatched records identify their trial. Pending score design, use evidence tables instead of invented bars or severity values.
- A criterion path is optional after the score/order semantics are agreed. Axes, ordering and denominator must be explicit; tooltip shows the source requirement and actual incremental effect. Do not imply a temporal or clinical trajectory from arbitrary display order.
- Zoom/pan/reset and keyboard alternatives are required for interactive plots. Tables remain the complete accessible evidence view.

Provider settings appear in one clearly labeled panel. Clicking outside commits valid edits and closes it; invalid fields keep the panel open with an error. Opening a panel never launches work. Navigation away during a job does not cancel it; cancellation is an explicit action. Reduced-motion settings disable nonessential animations.

## 10. Error Handling and Observability

Show errors at the affected input/stage with an action: correct ID, review source, select stage, install a model, reconnect provider or retry a recoverable job. Show actual configured budget and limitation reason for `limited` jobs. Partial results retain partial labels and never appear as complete comparisons.

Activity displays extraction/preparation/encoding/retrieval/comparison/export progress, cache use, effective model versions, device, calls/tokens, known/unknown cost, stage timings and warnings. Avoid unexplained model jargon in clinical views; detailed traces are available through Activity. Never fabricate percent progress or a completion ETA.

Server restart marks orphaned running jobs interrupted and offers explicit recovery where supported. Malformed saved files do not crash the catalog. Deleting referenced artifacts makes the saved run incomplete with a reason. Port-in-use startup errors identify the port and how to choose another; the app must not kill an unrelated process automatically.

## 11. Testing and Validation

| Requirement | Validation |
| --- | --- |
| UI-FR-001 | Each input route, invalid NCT, unsupported upload, empty text and displayed resolved source. |
| UI-FR-002 | Source spans, exception/stage context, missing versus empty section and keyboard evidence access. |
| UI-FR-003 | Human review, concurrent `409`, cache invalidation and immutable saved results. |
| UI-FR-004 | Exact pasted IDs, no hidden old selection, filters, fewer-than-K pool and distinct query/candidate versions. |
| UI-FR-005 | Long mock stages through report export, indeterminate totals, cancellation, limit exhaustion, reconnect and duplicate-click idempotency. |
| UI-FR-006 | Unavailable score, undefined metric, directional/mixed status and unsupported scale labels. |
| UI-FR-007 | Multi-member assignments, unmatched from both trials and count reconciliation. |
| UI-FR-008 | Save/restart/rename-note/delete/corrupt-file and full export provenance/formula-injection fixtures. |
| UI-FR-009 | Startup/refresh blank; no provider/model download triggered; saved record opens only explicitly. |
| UI-FR-010 | Color/keyboard/reduced-motion checks, selected-node state, zoom/pan/reset and table alternative. |
| UI-FR-011 | Missing model, provider discovery failure, unsupported role and visible budget settings. |

End-to-end tests use mocked providers and a small reviewed source fixture, with optional local model integration checks. Accessibility testing combines automated checks with keyboard/screen-reader review. Test Chromium and one WebKit/Safari-family browser on the intended local platforms. Do not call paid providers during routine tests.

## 12. Implementation Plan

| Task | Objective / proposed components | Prerequisite | Deliverable / completion criterion |
| --- | --- | --- | --- |
| UI-1 | Agree user journey, clinical language and data contracts. | Research targets and module interface review. | Wireframes cover all three inputs, review, retrieval and comparison without unsupported scores. |
| UI-2 | Implement local jobs, catalog and protected API. | UI-1; service adapters available. | Lifecycle/idempotency/recovery/security contract tests pass. |
| UI-3 | Implement inputs and source/preparation review. | Extraction/preparation contracts. | UI-FR-001–003/009 source-backed fixtures pass. |
| UI-4 | Implement search, comparison evidence and exports. | Compatible encoder/comparison contracts. | UI-FR-004–008 reconcile to backend artifacts; unavailable states are explicit. |
| UI-5 / conditional | Add interactive visuals and provider controls. | Supported artifacts, score contract where needed. | UI-FR-010/011 accessibility/interaction tests pass. |
| UI-6 | Run clinician/researcher walkthrough and resource checks. | Main workflow complete. | Misinterpretations and task completion recorded; terminology/layout revisions verified. |

## 13. Definition of Done

- [ ] All Must Have functional requirements have passing end-to-end or contract tests.
- [ ] Three input routes work without Modern AutoCrit or a hosted service.
- [ ] Exact selections, source versions and scope are visible and preserved.
- [ ] Progress/cancellation continue through final export; limits and failures are understandable.
- [ ] Review edits invalidate dependent results with immutable lineage.
- [ ] Available outputs are task-labeled; no invented score, population percentage or unexplained plot distance.
- [ ] Saved manifests, deletion behavior and readable exports pass restart tests.
- [ ] Secrets, untrusted document content and local mutation endpoints meet the security contract.
- [ ] Keyboard, contrast, reduced-motion and source-table checks pass on target browsers.

## 14. Risks, Assumptions, and Open Questions

- Confirm whether research users need raw protocol PDF display, section editing, batch import and training controls in the first interface.
- The final score/weighting design is open. Contribution bars and criterion paths depend on its definition; early UI should prioritize evidence and retrieval.
- Two trial clusters improve readability but may be mistaken for embedding geometry. Keep layout purpose explicit and evaluate interpretation with users.
- Decide which provider models/roles are required and how private-protocol sharing is approved. Local-only mode must remain functional.
- File persistence is suitable for an initial local user; simultaneous users or remote hosting require access control and storage redesign.
- Manual file edits/deletion are supported only through validated manifests and catalog refresh. Decide whether deleting a manifest also deletes dependent artifacts; default proposal is no cascading deletion without an explicit action.
- Readable CSV/JSON are the initial export contract; XLSX and printable/PDF reports can follow a demonstrated need and dependency choice.
