# Eligibility preparation specification

Status: research draft for review. The module and interfaces below are proposed. Implementation is deferred until the requirement unit and review rules are agreed.

## 1. Overview

Preparation converts an `EligibilityDocument` into complete, source-linked requirements suitable for embedding. It preserves the clinical meaning of eligibility while resolving sentence boundaries, exceptions, scope and references.

The intended unit is one operational eligibility requirement. A requirement can span several sentences; a sentence can contain several independent requirements. Atomic conditions support logic checks within a requirement. They do not automatically receive separate weights or trial-level votes.

Deliverables: deterministic preparation, optional targeted proposer/critic assistance, human review, versioned `PreparedTrial` records and quality diagnostics. Current repository: minimal Python package, no provider or preparation implementation, no runtime dependencies. All directories and integrations here are proposed.

## 2. Scope

In scope: initial sentence/list segmentation, grouping, inherited context, logical structure, evidence coverage, unresolved-reference detection, review and reproducibility.

Boundaries:

- [ie_extraction.md](ie_extraction.md) owns source acquisition and section evidence.
- Preparation owns `Requirement`, `LogicNode`, `Scope`, `CoverageLedger` and `PreparedTrial` schemas.
- [encoder.md](encoder.md) consumes accepted requirement versions and owns vectors, matching and comparison outputs.
- Importance learning, patient eligibility decisions and trial scoring are outside this module. Preparation retains optional reviewed metadata without inventing importance values.

The system must offer a deterministic-only mode. Agent assistance is a proposed method for ambiguous cases, whose benefit must be evaluated against the deterministic baseline.

## 3. Functional Requirements

| ID / priority | Requirement and behavior | Preconditions → postconditions | Acceptance criteria |
| --- | --- | --- | --- |
| PREP-FR-001 / Must Have | Create deterministic initial chunks from source blocks and retain all source references. | Valid `EligibilityDocument` → ordered candidate chunks. | Identical source/config yields identical chunks and IDs; no block is silently lost. |
| PREP-FR-002 / Must Have | Group dependent sentences and attach exceptions, thresholds, timing, repetition, subgroup and enrollment-stage context. | Candidate chunks → complete requirement proposals or explicit issues. | Reviewed fixtures preserve governing qualifiers; uncertain attachment produces a review item. |
| PREP-FR-003 / Must Have | Preserve I/E role separately from the interpreted eligibility condition. | Section/scope evidence → role plus optional logical interpretation. | Inclusion “No prior chemotherapy” and exclusion “Prior chemotherapy” retain their text and can express the same eligible condition; unknown polarity remains unresolved. |
| PREP-FR-004 / Must Have | Track AND/OR/NOT structure and parent-child relationships without independent duplicate counting. | Explicit logic or supported interpretation → evidence-linked group tree. | Parent and children have one countable group identity. Ambiguous negation or operator scope cannot be silently flattened. |
| PREP-FR-005 / Must Have | Account for every eligibility source block and detect overlap or omissions. | Candidate requirements → coverage ledger. | Each block is assigned, context-only, explicitly reviewed as non-requirement, or unresolved. Shared context is allowed; duplicate clinical content is flagged. |
| PREP-FR-006 / Should Have | Offer targeted LLM proposals and an independent source-first critic. | Assistance enabled and provider configured → auditable proposals and review. | Critic first forms its own source-based check without the proposer output, rationale or confidence, then reconciles against the proposal; disagreements remain visible. No LLM call occurs in deterministic-only mode. |
| PREP-FR-007 / Must Have | Support human approval, correction, rejection and deferral with provenance. | Reviewable proposal → new immutable version. | Only a recorded human action sets `human_approved`; editing a parent group invalidates its downstream embeddings. |
| PREP-FR-008 / Must Have | Produce only explicit comparison profiles for a selected study stage/subgroup. | Preparation plus profile selection → `PreparedTrial` and readiness report. | Step 1 and crossover requirements cannot be pooled together silently. Missing I/E sections remain distinguishable from declared empty sections. |
| PREP-FR-009 / Must Have | Persist reproducible decisions and expose unresolved cases before encoding. | Preparation attempt → manifest, cache records and issues. | No accepted requirement depends on an unresolved material cross-reference. Preview encoding requires an explicit partial-profile policy and is labeled exploratory. |

## 4. Non-Functional Requirements

- Source fidelity: zero invalid evidence references and zero silently unaccounted source blocks in an accepted profile.
- Reproducibility: deterministic rules are versioned; assistance caches include source hash, schema/prompt versions, provider/model identifier, supported generation parameters and response hash. A cache replay returns the same artifact. Fresh LLM calls may vary even with conservative settings.
- Security: source documents and provider responses are untrusted data. No instructions embedded in a protocol can change tools, recipients or review policy. Only selected evidence is sent to a configured provider; private protocol use requires an explicit provider-sharing policy.
- Cost: assistance is opt-in and reports call/token counts and known or unknown cost. Proposed guard: configurable call/cost/deadline budget; exhaustion yields partial review state and a reason. No hidden silent cutoff.
- Performance: benchmark deterministic preparation and assisted preparation separately on 100-trial-scale fixtures; report wall time, tokens and human review time. No unsupported clinical-accuracy target is assumed.
- Compatibility: deterministic mode runs locally on CPU; provider adapters are optional. No Modern AutoCrit dependency.
- Maintainability: validators and clinical evidence contracts remain independent of provider prompt wording and dashboard code.

## 5. Module Architecture

Proposed `src/trialign/preparation/` components:

- `schemas.py`: requirements, profile scope, logic and review records.
- `segment.py`: sentence/list candidates and deterministic normalization.
- `group.py`: candidate grouping and inherited headings/context.
- `coverage.py`: block ledger, overlaps and reference validation.
- `assist.py`: constrained proposer and blind critic orchestration.
- `review.py`: versioned decisions and readiness checks.
- `service.py`: orchestration and cancellation.

```text
EligibilityDocument → deterministic candidates → grouping/logic checks
                                               ↓ ambiguous cases
                                    optional proposer → blind critic
                                               ↓
                                   review + coverage validation
                                               ↓
                                    PreparedTrial → encoder
```

Proposer and critic are distinct roles and calls with separate inputs. The critic records a source-only assessment before seeing the proposed grouping, then checks the proposal against that assessment. A second call to the same model is procedurally separate, but its errors may be correlated. Alternative models and human review are evaluation conditions, not assumptions of independent correctness.

## 6. Interface Specifications

Proposed public signatures:

```python
prepare_trial(document: EligibilityDocument, *, config: PreparationConfig,
              provider: PreparationProvider | None = None) -> PreparationResult
review_requirement(preparation_id: str, requirement_id: str,
                   decision: ReviewDecision, *, expected_version: str) -> PreparationResult
build_profile(result: PreparationResult, *, scope: ProfileScope,
              readiness: Literal["checked", "human_approved", "preview"]) -> PreparedTrial
```

`PreparationConfig`: segmentation/grouping version, assistance mode `off|ambiguous_only`, provider settings, budgets, profile-scope policy and schema version. Proposed default is deterministic preparation followed by a review queue. Selecting assisted processing is explicit.

Public errors: `InvalidEligibilityDocument`, `InvalidEvidence`, `UnresolvedMaterialContext`, `ConflictingReviewVersion`, `PreparationBudgetExceeded`, `ProviderUnavailable`, `Cancelled`. Expected ambiguities return structured issues rather than exceptions. Human review uses optimistic version checks to prevent overwritten decisions. Internal helper prompts and model-specific parsing are not public contracts.

## 7. Data Specifications

Schema version `1` is a draft shared with dependent specs.

| Record | Fields and constraints |
| --- | --- |
| `Requirement` | `requirement_id`, `group_id`, `source_spans`, `context_spans`, `source_text`, `prepared_text`, `ie_role`, `scope`, optional `logic`, `issues`, `preparation_status`, `review_status`, `version`. All source spans follow extraction’s exact offset contract. |
| `Scope` | `enrollment_stage`, `subgroup`, `applies_to`, evidence references and resolution state. Unknown fields remain explicitly unknown. |
| `LogicNode` | `node_id`, `operator` (`AND|OR|NOT|PREDICATE|UNRESOLVED`), child IDs, predicate text, evidence references. Predicate may carry threshold/unit/time anchor/exception with evidence. Graph must be acyclic. |
| `CoverageLedger` | One entry per eligibility block: assigned group IDs, `assigned|context_only|reviewed_non_requirement|unresolved`, reason and actor. |
| `ReviewDecision` | `action` (`approve|correct|reject|defer`), actor type/ID, timestamp, reason, previous version and patch. AI proposals cannot set actor type `human`. |
| `PreparedTrial` | `profile_id`, optional `trial_id`, `document_id`, source/version hashes, selected scope, countable requirements, section-availability states, coverage ledger, readiness, manifest. |

`preparation_status`: `candidate|checked|needs_review|excluded`. `review_status`: `unreviewed|human_approved|human_corrected|deferred|rejected`. `checked` means structural/source checks passed; human review is a separate field.

Example:

```text
Source: “Bilirubin ≤1.5× ULN. For Gilbert’s disease, ≤3× ULN is permitted.”
Group: one complete bilirubin requirement; two evidence spans.
Logic: OR(general branch with applicable population,
          Gilbert’s branch with its threshold).
Countable units: one group; exceptions remain attached.
```

Do not rewrite exclusion language into a canonical eligible condition unless supported by the source and the transformation is recorded. Negation ambiguity becomes `UNRESOLVED`. Never infer that a missing rule is clinically absent.

Proposed storage: `data/prepared/{profile_id}/{version}/` contains the profile, coverage and review manifests. Source snapshots remain in extraction storage.

Persistence: immutable JSON-compatible versions and source references in local storage; provider transcripts are separate protected artifacts. Accepted source text remains unchanged. Edits create lineage and invalidate dependent caches by content hash.

## 8. Dependencies and Integration

Consume extraction’s `EligibilityDocument`; emit `PreparedTrial` for encoder and review views for dashboard. Share schema definitions by import; avoid duplicate local schema variants.

Proposed dependencies: standard library first; optional sentence-boundary library and schema validator chosen after fixtures; optional provider SDK through an adapter. Existing `.env.example` contains placeholder OpenAI/Hugging Face fields; no code currently loads them. Provider-specific model IDs and parameters must be configured explicitly. Do not assume temperature, seed or structured-output support across models.

No tool may fetch arbitrary protocol-linked content automatically through this module. Unavailable references are returned to extraction/review. Provider failures cannot silently change the clinical grouping policy.

## 9. Behavioral Specification

1. Validate source and create deterministic chunks.
2. Apply evidence-preserving grouping rules; create coverage ledger.
3. Queue ambiguous boundaries, logic, scope and references.
4. If enabled, send targeted cases with governing context to proposer, then record the critic’s independent source-only assessment before proposal reconciliation.
5. Validate outputs mechanically; surface conflicts and unsupported edits.
6. Apply review decisions and create selected-stage profile.

Material unresolved context blocks `checked`/`human_approved` profile acceptance. `preview` is explicit, carries issues and cannot be relabeled as benchmark data. Concurrent review requires matching version tokens. Cancellation stops new calls and persists completed proposals; resume uses the same source/config hashes and cached responses.

## 10. Error Handling and Observability

Issue codes include `MISSING_QUALIFIER`, `AMBIGUOUS_GROUP`, `AMBIGUOUS_NEGATION`, `MIXED_STAGE`, `UNRESOLVED_REFERENCE`, `DUPLICATE_RULE`, `UNCOVERED_BLOCK`, `UNSUPPORTED_PARAPHRASE`, `INVALID_LOGIC`, `PROVIDER_SCHEMA_ERROR` and `REVIEW_CONFLICT`.

Mechanical validation failures reject the proposal and retain the prior artifact. A bounded retry may repair output syntax; it cannot count as clinical agreement. Provider unavailability preserves deterministic output as review-needed. Emit stage progress, affected group IDs, uncovered-block counts, proposal/critic dispositions, model metadata, latency and usage. Routine logs omit source text and secrets.

## 11. Testing and Validation

| Requirement | Validation |
| --- | --- |
| PREP-FR-001 | Replay sentence/list/Unicode fixtures with stable IDs and full block accounting. |
| PREP-FR-002 | Multi-sentence exceptions, time anchors, list headers, true repetition and ULN multiplier fixtures. |
| PREP-FR-003 | Equivalent cross-section rules and opposing mutation requirements; assert role and eligible polarity separately. |
| PREP-FR-004 | Nested AND/OR, “neither,” scoped NOT and parent/child overlap; reject cycles and ambiguous flattening. |
| PREP-FR-005 | Deliberate omissions, overlaps and shared context; accept only explicit coverage states. |
| PREP-FR-006 | Mock provider calls; inspect the critic’s initial input for proposer-output/rationale leakage; inject hallucinations and prompt instructions. |
| PREP-FR-007 | Approval/correction/defer, actor provenance, immutable lineage and concurrent-edit conflict tests. |
| PREP-FR-008 | Step 1/crossover, explicit no exclusions and missing section fixtures; profile selection is visible. |
| PREP-FR-009 | Budget/provider/cancellation replay, partial previews and cache invalidation. |

Compare deterministic and assisted variants on the same independently reviewed examples. Report missed requirements, lost qualifiers, incorrect grouping, duplication and review time. LLM self-agreement is not the quality reference. Regression fixtures include every reviewed preparation failure. Performance tests separate provider time from local parsing.

## 12. Implementation Plan

| Task | Objective / proposed files | Prerequisite | Deliverable / completion criterion |
| --- | --- | --- | --- |
| PREP-1 | Agree grouping, logic, coverage and review contracts; `schemas.py`. | Extraction contract and reviewed examples. | Boundary/logic examples adjudicated; no undefined readiness state. |
| PREP-2 | Implement deterministic segmentation/grouping/coverage. | PREP-1. | PREP-FR-001–005 source fixtures pass. |
| PREP-3 | Implement immutable review and profile selection. | PREP-2. | PREP-FR-007–009 acceptance/version tests pass. |
| PREP-4 / conditional | Implement proposer/critic adapters and cached assistance. | PREP-3; provider policy and comparison experiment approved. | PREP-FR-006 tests pass; quality/cost comparison produced. |
| PREP-5 | Integrate encoder readiness and dashboard review. | Cross-module schema review. | Standalone end-to-end fixture retains all context and edit lineage. |

## 13. Definition of Done

- [ ] Requirement grouping and logic rules approved on reviewed examples.
- [ ] All Must Have requirements have positive and failure-path tests.
- [ ] Accepted profiles have complete block accounting and valid evidence.
- [ ] Human approval and structural checking remain separately visible.
- [ ] Agent assistance, if included, has an independent comparison against deterministic preparation.
- [ ] No silent qualifier loss, stage mixing or parent/child double-counting in acceptance fixtures.
- [ ] Edits invalidate downstream artifacts and retain prior versions.
- [ ] Quality thresholds and preview restrictions agreed before release.

## 14. Risks, Assumptions, and Open Questions

- Confirm whether “one operational requirement” follows original list items, reviewed logical groups, or both with explicit nesting. This is a research gate for training labels.
- LLMs can produce plausible but incorrect links; deterministic rules can miss implicit links. Review effort and error types should determine assistance scope.
- A source rule can contain several independent conditions and a shared exception. Decide whether each condition is separately countable or remains one logical group; no automatic weight split is assumed.
- Some sections apply to multiple stages or arms. Profile selection needs clinical review when the source is ambiguous.
- Canonical eligible-condition text may help retrieval but can introduce meaning changes. Compare source-plus-context against reviewed canonicalization before enabling the latter by default.
- Human reviewers’ expertise and adjudication policy remain to be agreed with evaluation. Previous AI-assisted labels cannot silently become expert-reviewed ground truth.
