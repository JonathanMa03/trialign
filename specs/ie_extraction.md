# I/E extraction specification

Status: research draft for review. This document specifies proposed behavior; no extraction module exists on `elig-embed`.

## 1. Overview

TriAlign compares trial eligibility profiles through complete requirements. This module obtains the eligibility text that preparation will interpret. It accepts a supplied I/E section, a protocol, or an NCT ID, and preserves the source evidence needed to check subsequent decisions.

Deliverables: source adapters, a versioned `EligibilityDocument` contract, section extraction, provenance, validation fixtures and extraction diagnostics.

Current stack: Python 3.11–3.13, a minimal `src/trialign/` package and no runtime dependencies. All paths, interfaces and dependencies below are proposed.

Confirmed requirements: standalone operation; three input routes; inclusion/exclusion separation; source preservation. Proposed initial format scope: UTF-8 text and text-bearing PDF protocols, with scanned PDFs reported for OCR or manual transcription. DOCX and OCR are extensions pending format review.

## 2. Scope

Owns source loading, ClinicalTrials.gov retrieval, protocol text extraction, I/E section detection, inclusion/exclusion/shared/unknown boundaries and immutable source snapshots.

Preparation owns requirement grouping, logical interpretation and semantic checking: see [preparationAI.md](preparationAI.md). Extraction must retain nearby scope headings and referenced material as context without deciding their clinical meaning. Encoding, scoring and patient matching are outside this module.

An NCT lookup supplies registered eligibility text. A separately uploaded protocol remains a separate source version; discrepancies are retained for review. An NCT request does not imply that a full protocol is available.

## 3. Functional Requirements

All identifiers are unique across the specification set. Each row states behavior, preconditions, postconditions and acceptance criteria.

| ID / priority | Requirement and behavior | Preconditions → postconditions | Acceptance criteria |
| --- | --- | --- | --- |
| EXT-FR-001 / Must Have | Accept exactly one of supplied I/E text, protocol file, or NCT ID per request. | Valid request → typed source snapshot. | Zero or multiple input routes produce a validation error before network or provider work. Whitespace-only text is rejected. |
| EXT-FR-002 / Must Have | Retrieve an NCT study through a registry adapter and preserve the raw response. | Valid normalized ID → eligibility text, metadata and source version identifiers. | Successful fixture returns the requested ID and eligibility field; missing text is explicit; no replacement trial is selected. |
| EXT-FR-003 / Must Have | Locate all candidate eligibility sections in a supported protocol. | Readable supported file → selected section or a review-needed result. | Repeated headings, appendices and stage-specific sections remain candidates; ambiguous selection is never silently resolved to the first occurrence. |
| EXT-FR-004 / Must Have | Partition extracted content as inclusion, exclusion, shared or unknown, retaining order and nesting. | Source blocks available → section spans and context references. | Every extracted eligibility block has a section assignment or an explicit unresolved assignment. Unheaded text is retained. |
| EXT-FR-005 / Must Have | Preserve recoverable evidence for each section and block. | Snapshot stored → exact-text references and locations. | Every reference resolves to matching text in the immutable text snapshot. PDF page references point to the originating page. |
| EXT-FR-006 / Must Have | Identify unavailable linked content and source limitations. | Cross-reference or extraction issue detected → warning or review-needed status. | A missing appendix, unreadable page or empty section is visible and cannot yield an unqualified ready result. |
| EXT-FR-007 / Must Have | Produce stable identifiers for identical source bytes and extractor configuration; create a new version when either changes. | Complete provenance → immutable document version. | Repeat fixtures yield identical content hashes and section IDs. Explicit refresh preserves earlier snapshots. |
| EXT-FR-008 / Should Have | Accept compatible external extracted text, including Modern AutoCrit output, through an explicit mapping adapter. | Mapping supplied → common extraction contract. | No Modern AutoCrit files, imports, keys or installation are required; missing provenance is marked `external_unverified`. |

## 4. Non-Functional Requirements

- Reproducibility: record source SHA-256, extractor version/configuration, retrieval time, registry update metadata when supplied, and text-normalization mapping. Fetch time alone is not a source version.
- Reliability: persist snapshots atomically. A crash must leave either a complete snapshot or an explicitly incomplete job; never a valid-looking partial file.
- Proposed local resource limits: 25 MiB and 500 pages per PDF, 1 million text characters per request. These are configurable engineering limits for review, not clinical boundaries. Exceeding them produces a typed error; no clipping.
- Proposed network policy: 30-second request timeout, at most three attempts for transient failures, backoff with jitter and `Retry-After` support. Do not retry malformed IDs or permanent not-found responses.
- Security: local operation by default; never send protocols to an LLM from this module. Treat documents as data. Do not execute links, embedded files, scripts or document instructions. Registry requests use an allowlisted HTTPS host; arbitrary URLs are outside the initial interface.
- Compatibility: CPU operation on macOS and Linux. No browser, GPU, cloud deployment or external extraction repository is required.
- Performance: measure PDF extraction time per page and registry latency separately. Quality/latency thresholds need a representative fixture set before a release target is set.

## 5. Module Architecture

Proposed components under `src/trialign/extraction/`:

- `service.py`: input validation and adapter routing.
- `registry.py`: ClinicalTrials.gov adapter.
- `protocol.py`: text-bearing PDF and text readers.
- `sections.py`: heading/list detection and candidate selection.
- `schemas.py`: canonical extraction contracts owned here.
- `storage.py`: immutable source/text snapshots and manifests.

Public service depends on an injected registry client and snapshot store. Parsing functions operate on source blocks without network access. Deterministic rules are the initial section locator; uncertain sections become preparation/review input. A future assisted locator must preserve the same contract and identify its method.

```text
Text / protocol / NCT ID
         ↓
Snapshot + text blocks + locations
         ↓
I/E/shared/unknown section candidates
         ↓
EligibilityDocument → preparation
```

## 6. Interface Specifications

Proposed Python interfaces; names are contracts to implement, not existing functions:

```python
extract_eligibility(request: ExtractionRequest, *, config: ExtractionConfig,
                    registry: RegistryClient | None,
                    store: SnapshotStore) -> EligibilityDocument
RegistryClient.fetch(nct_id: str, *, refresh: bool) -> RegistrySnapshot
SnapshotStore.read(snapshot_id: str) -> SourceSnapshot
```

`ExtractionRequest` is a discriminated union: `ie_text(text, optional_metadata)`, `protocol(path, optional_metadata)`, or `nct(nct_id, refresh=False)`. Protocol paths are server-issued upload paths in dashboard operation, not user-controlled arbitrary filesystem reads.

ID normalization trims whitespace and uppercases before matching `NCT` plus eight digits. Preserve the supplied ID separately. `refresh=False` reuses a selected cached snapshot; the response exposes its age. `refresh=True` requests current registry content and creates a version if content changed.

Expected source problems return a document with `needs_review` or `failed` plus diagnostics. Request/schema errors raise `InvalidExtractionRequest`; infrastructure failures raise `ExtractionDependencyError` with a retry classification. Dashboard translates these through its job interface; this module owns no HTTP endpoints.

## 7. Data Specifications

Canonical contracts, schema version `1` (draft):

| Record | Required fields |
| --- | --- |
| `SourceSnapshot` | `snapshot_id`, `source_kind`, `sha256`, `retrieved_at`, `raw_artifact_ref`, `text_artifact_ref`, `text_sha256`, `source_metadata` |
| `SourceBlock` | `block_id`, `span`, `text`, `kind` (heading/list/paragraph/table/unknown), `parent_block_id`, `order`, optional `page` and bounding box |
| `SourceSpan` | `snapshot_id`, `start`, `end`, `quote`; optional page/bounding box. Offsets are half-open Unicode code-point offsets into the immutable extracted text snapshot. |
| `EligibilitySection` | `section_id`, `section_kind` (inclusion/exclusion/shared/unknown), `block_ids`, `scope_block_ids`, `selection_method`, `issues` |
| `EligibilityDocument` | `schema_version`, `document_id`, `snapshot_id`, optional `trial_id`, `sections`, `blocks`, `status`, `issues`, `extractor_manifest` |

Validate `snapshot_text[start:end] == quote`; offsets refer to extracted text, while the PDF/page artifact supports visual verification. Text normalization must not overwrite the immutable offset basis. Blank or absent exclusion content has an explicit reason: `declared_none`, `not_found`, or `unknown`. These states remain distinct downstream.

Example: a block headed “Step 2 crossover” retains that heading as a scope reference when its I/E statements are extracted. Extraction does not combine Step 1 and Step 2 into one profile.

Proposed storage: `data/sources/{snapshot_id}/` contains raw bytes/response, extracted text and a manifest; derived extraction versions reference this snapshot. The snapshot store resolves IDs internally and never treats an input ID as an unrestricted filesystem path.

Lifecycle: source snapshot → text/block snapshot → section version → preparation. Reprocessing creates a new derived version. Derived review never edits the source. Retention/deletion propagates through dependent artifacts and invalidates their availability; retention duration remains a local policy choice.

## 8. Dependencies and Integration

Internal dependency direction: extraction → shared storage/standard library; preparation → extraction contracts. No dependency on encoder, dashboard or Modern AutoCrit.

Proposed external dependencies: one PDF parser selected after fixtures; one HTTP client for the registry. Candidate libraries and versions must be recorded in the eventual lockfile. OCR is an optional separate capability with explicit availability.

Use the official [ClinicalTrials.gov API v2 documentation](https://clinicaltrials.gov/data-api/api) and [NLM API access guidance](https://www.nlm.nih.gov/pubs/techbull/ja25/ja25_clinical_trials_screen-scraping.html). The proposed adapter targets `GET https://clinicaltrials.gov/api/v2/studies/{nctId}` and verifies the response schema at integration time. Map registry eligibility and source-update fields explicitly; do not infer protocol equivalence.

Proposed configuration: cache directory, input limits, timeout and retry count. No provider key is needed for local text parsing. API behavior and availability must be checked against the official service when implemented.

## 9. Behavioral Specification

1. Validate request and limits; check cancellation.
2. Load or fetch source; persist immutable bytes before transformation.
3. Extract text and structural blocks. An unreadable/scanned PDF returns `needs_review` with an OCR/manual route.
4. Detect candidates, preserve scope, select unambiguous sections or request review.
5. Validate spans and coverage; persist a complete output manifest.

Job states: `queued → running → ready | needs_review | failed | cancelled`. `ready` means extraction checks passed, not clinical validation. For multiple eligibility sections, return all candidates and the ambiguity; a reviewer selection creates a derived version. Simultaneous identical requests share immutable cache artifacts without sharing mutable review state. Cancellation stops new work and retains only explicitly partial artifacts.

## 10. Error Handling and Observability

Failure codes: `INVALID_NCT_ID`, `SOURCE_NOT_FOUND`, `ELIGIBILITY_MISSING`, `UNSUPPORTED_FORMAT`, `OCR_REQUIRED`, `AMBIGUOUS_SECTIONS`, `BROKEN_REFERENCE`, `INVALID_SOURCE_SPAN`, `INPUT_LIMIT`, `REGISTRY_UNAVAILABLE`, `CANCELLED`.

Log request/job ID, source hash, adapter version, status, bytes/pages, elapsed stage time, retries, cache use and issue codes. Protocol text and keys are excluded from routine logs. User diagnostics identify the affected page or heading and a recovery action. Never substitute another NCT ID, silently truncate a file, or return an empty successful extraction.

## 11. Testing and Validation

| Requirement | Required validation |
| --- | --- |
| EXT-FR-001 | Text/protocol/NCT union tests; empty, multiple-route and unsupported-input fixtures. |
| EXT-FR-002 | Mocked success/404/429/timeout/schema-change responses; assert exact requested study and immutable raw snapshot. |
| EXT-FR-003 | Protocol fixtures with contents-page headings, repeated sections, scanned pages and appendices. |
| EXT-FR-004 | Inclusion-only, exclusion-only, shared headings and nested lists; assert no eligibility block disappears. |
| EXT-FR-005 | Round-trip span resolution, Unicode, line breaks, page anchors and normalization mapping. |
| EXT-FR-006 | Missing appendix, truncated PDF and absent eligibility fixtures must surface diagnostics. |
| EXT-FR-007 | Replay/hash and concurrent-write tests; changed source/config produces a new version. |
| EXT-FR-008 | External mapping fixture and standalone environment test. |

A reviewed source-section fixture set supplies precision/recall and missing-qualifier counts under [evaluation.md](evaluation.md). Benchmark maximum supported input and repeated retrieval; report time/memory with hardware. Live registry smoke tests are optional network tests and cannot replace deterministic fixtures.

## 12. Implementation Plan

Implementation starts only after research review.

| Task | Objective / affected components | Prerequisite | Deliverable / completion criterion |
| --- | --- | --- | --- |
| EXT-1 | Freeze source contracts and test fixtures in proposed `extraction/schemas.py`. | Input formats and source precedence agreed. | All schema/offset examples validate; fixture reviewers approve expected sections. |
| EXT-2 | Implement text/PDF readers and immutable storage. | EXT-1; PDF parser selection. | EXT-FR-001/003/005/007 fixture tests pass. |
| EXT-3 | Implement registry adapter and cache. | EXT-1; official response mapping checked. | EXT-FR-002 retry/schema tests pass. |
| EXT-4 | Implement section boundaries and diagnostics. | EXT-2/3. | EXT-FR-004/006 pass; reviewed extraction report produced. |
| EXT-5 | Integrate preparation and dashboard jobs. | Contracts in all dependent specs approved. | All three input routes work without Modern AutoCrit. |
| EXT-6 / optional | External adapters and OCR. | Format demand and fixtures established. | Advertised formats meet the same provenance/coverage checks. |

## 13. Definition of Done

- [ ] Input scope, limits and cache-refresh policy approved.
- [ ] Every Must Have requirement has passing contract and failure-path tests.
- [ ] Every extracted span resolves to immutable source evidence.
- [ ] Reviewed quality report includes missed/ambiguous content and extraction failures.
- [ ] Registry tests use pinned fixtures; live behavior has an integration check.
- [ ] Standalone operation and privacy/logging checks pass.
- [ ] Output schema and issue states are accepted by preparation and dashboard.

## 14. Risks, Assumptions, and Open Questions

- Text-bearing English protocols are the proposed first release scope. Confirm PDF, DOCX and scanned-document needs.
- Registry eligibility may differ from a protocol or amendment. Proposed policy: compare explicit snapshots, expose conflicts, require user source choice; never merge them automatically.
- PDF reading order can corrupt tables and nested lists. Review must include the original page.
- Section headings can occur outside eligibility. Candidate selection needs document context and measurable fixtures.
- Decide whether referenced appendices are fetched manually or included in the upload; arbitrary remote-link retrieval is excluded initially.
- Quality release thresholds and document retention policy remain open. Neither can be inferred from the previous project’s extraction counts.
