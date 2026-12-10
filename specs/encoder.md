# Encoder, retrieval and comparison specification

Status: research draft for review. The repository contains a package skeleton only. This document specifies proposed contracts and experiments, not an existing model or validated scoring method.

## 1. Overview

The research goal is a clinical embedding system that retrieves comparable trials from complete eligibility requirements and supports explained trial comparisons. It must support one-versus-one and one-versus-many use.

The unit encoded is a complete requirement with its source context and inclusion/exclusion role. Requirement vectors support counterpart retrieval; pooled vectors support trial retrieval. A separate ordered comparison component uses aligned requirements to assess relative restrictiveness.

Deliverables: encoder adapters, versioned serialization and embeddings, trial pooling/indexing, candidate alignments, comparison contracts, training artifacts and reproducible diagnostics. Importance prediction is an optional supporting experiment. The previous importance-fine-tuned MPNet is a legacy artifact outside the reset project; importing or reusing it requires an explicit experiment and provenance.

## 2. Scope

Owns representation, similarity search, alignment proposals and the interface for requirement/trial comparison. Preparation owns meaning-preserving requirement construction. Evaluation owns labels, partitions and metrics. Dashboard owns presentation and user interaction.

In scope: frozen baselines, task-specific fine-tuning, pooling experiments, candidate retrieval, evidence-linked comparison and unmatched states. Out of scope: extraction, automatic clinical recommendations, patient eligibility probabilities, and an assumed numerical severity/restrictiveness scale.

A comparison record can be implemented before a learned head exists. It must identify its method (`exact|agent_proposal|human|learned`) and availability; it cannot silently present cosine as clinical agreement.

## 3. Functional Requirements

| ID / priority | Requirement and behavior | Preconditions → postconditions | Acceptance criteria |
| --- | --- | --- | --- |
| ENC-FR-001 / Must Have | Encode countable complete requirements through a shared encoder with versioned context serialization. | Checked/approved profile, or explicit preview → one requirement vector per group. | Output IDs/order match inputs; I/E role, stage and evidence identity survive serialization; parent and children do not receive duplicate pool entries. |
| ENC-FR-002 / Must Have | Cover all encoder-input tokens under a declared length strategy. | Tokenized requirement → vector plus token/window diagnostics. | No silent truncation. Unsupported lengths fail explicitly or use the configured window strategy. All source-bearing input tokens are covered. |
| ENC-FR-003 / Must Have | Produce trial representations with recorded pooling, missing-section handling and source/model identity. | Nonempty eligible profile → valid trial vector and representation metadata. | Empty/zero-norm inputs return typed failures; separate-section pooling distinguishes missing from declared-empty sections. |
| ENC-FR-004 / Must Have | Retrieve trial candidates under explicit clinical filters, exclusions and index versions. | Compatible query/index and positive K → ranked distinct trial/profile IDs. | No self-version match or duplicate profile candidate; exact score ties use stable IDs. Return fewer than K with a reason if needed. |
| ENC-FR-005 / Must Have | Retrieve counterpart requirements across both I/E sections and expose proposed assignment groups and unmatched states. | Two compatible selected profiles → candidate graph and alignments. | Opposing eligibility conditions can be counterparts. Every countable requirement is assigned, unassigned or unresolved; no silent discard. |
| ENC-FR-006 / Must Have | Separate retrieval relevance, requirement agreement and directional restrictiveness in the result contract. | Evidence available → typed outputs or explicit unavailable states. | Each output identifies task, method, evidence, review state and scale version. Mixed/incomparable/source-limited cases remain expressible. |
| ENC-FR-007 / Must Have | Preserve each requirement's contribution budget once within any enabled aggregate score. | Approved score contract and assignment groups → auditable score breakdown. | Many-to-many groups cannot duplicate a requirement’s budget; a missing counterpart retains an explicit state. Without an approved score contract, aggregate clinical scores remain unavailable. |
| ENC-FR-008 / Must Have | Version, cache and invalidate all derived artifacts. | Source/profile/model/config changes → new compatible artifact identity. | An edit cannot retrieve stale embeddings or pair judgments; incompatible indexes are rejected. |
| ENC-FR-009 / Must Have | Train only under an explicit experiment manifest with suitable labels and resume state. | Approved train/validation manifest → checkpoints and diagnostics. | Test data cannot select checkpoints; pause/resume records optimizer/scheduler/RNG state and step; prior model remains available after failure. |
| ENC-FR-010 / Should Have | Measure importance weighting and separate I/E pooling against equal whole-profile pooling. | Same split and candidate pool → ablation results. | Changes in labels, scope, budget or input fields are disclosed; no unsupported improvement claim. |

## 4. Non-Functional Requirements

- Numerical checks: vectors finite; dense output norm approximately one within `atol=1e-5` after normalization; zero norms fail. Similarity lies in [-1, 1] up to floating-point tolerance. Score tie handling is deterministic.
- Reproducibility: pin model/tokenizer revisions, serializer, pooling, window policy, package versions, seed, dtype, device, corpus/profile hashes and checkpoint identity. Repeat same-artifact CPU inference should agree within a declared tolerance; cross-device reproducibility is measured, not assumed bitwise.
- Scale: initial retrieval supports hundreds of trials. Exact vector search is the proposed default; approximate indexing requires a measured need and recall comparison. Record cold/warm encode latency, query latency, peak memory, corpus size and hardware before fixing a latency target.
- Cost: broad retrieval is local; expensive reasoning applies to an explicit shortlist. Never launch detailed all-pairs provider comparisons implicitly.
- Reliability: atomic model/index export; compatible prior artifact remains loadable after cancellation or failed training. Errors must not emit a partial vector bundle as complete.
- Platform: CPU required; MPS/CUDA optional with capability checks. Device fallback must be visible and preserve experimental metadata.
- Privacy: provider-assisted comparison is optional and disabled unless configured. Model/input text is never included in routine telemetry or uploaded automatically.

## 5. Module Architecture

Proposed structure:

```text
src/trialign/encoding/
  schemas.py       # embeddings, rankings, alignments, comparison outputs
  serialize.py     # exact requirement/context → encoder input
  adapters.py      # lexical and dense interfaces
  windows.py       # token-limit enforcement and coverage
  pooling.py       # requirement → trial representation
  index.py         # exact candidate search and compatibility
  alignment.py     # candidate graph and assignment groups
  comparison.py    # task-specific assessment adapters and score-contract dispatch
src/trialign/training/
  experiments.py   # manifests, losses, partitions and checkpoint selection
  control.py       # progress, cancellation, pause/resume
```

Dependencies flow from preparation contracts into encoding. Encoding never reparses protocols or mutates source meaning. Lexical methods implement a retrieval adapter; they need not pretend to return dense requirement vectors. Training and inference use the same serializer/window/pooling versions.

Proposed experiment sequence:

1. Lexical trial/requirement retrieval baseline and frozen shared encoder.
2. Equal mean pooling over normalized requirement vectors; compare separate I/E pooling.
3. Fine-tune representations using reviewed counterpart and trial-neighbor targets.
4. Add ordered restrictiveness training when its labels and scale are agreed.
5. Test importance weighting or learned attention as ablations.

A shared encoder with multiple objectives is a candidate design. Selecting the base model, loss weights and shared-versus-separate heads remains a research decision.

## 6. Interface Specifications

Proposed public interfaces:

```python
encode_requirements(profile: PreparedTrial, *, config: EncoderConfig) -> EmbeddingBundle
pool_trial(bundle: EmbeddingBundle, *, config: PoolingConfig) -> TrialEmbedding
build_index(trials: Sequence[TrialEmbedding], *, manifest: IndexManifest) -> TrialIndex
retrieve_trials(query: TrialEmbedding, index: TrialIndex, *, k: int,
                scope: ComparisonScope, exclude_profile_ids: set[str]) -> RetrievalResult
align_requirements(a: PreparedTrial, b: PreparedTrial, *,
                   config: AlignmentConfig) -> AlignmentResult
compare_trials(a: PreparedTrial, b: PreparedTrial, alignment: AlignmentResult, *,
               config: ComparisonConfig) -> ComparisonResult
train_encoder(experiment: TrainingManifest, *, resume_from: str | None) -> TrainingReport
```

`EncoderConfig` declares adapter/model revision, serializer, dtype/device, batching, maximum tokens and window policy. `PoolingConfig.mode` is `equal_all|separate_ie|reviewed_importance|learned` with a version and section policy. Only implemented/certified configurations may be selected by the UI.

`ComparisonScope` records disease, treatment line, enrollment stage and subgroup criteria; values can be unknown, but unknowns cannot silently satisfy a strict filter. Error types include `ProfileNotReady`, `InputTooLong`, `EmptyProfile`, `ZeroNormEmbedding`, `IncompatibleArtifact`, `InvalidK`, `ComparisonNotSupported` and `CheckpointMismatch`.

## 7. Data Specifications

Schema version `1` is proposed:

| Record | Essential fields |
| --- | --- |
| `EmbeddingBundle` | Profile/version ID, requirement IDs, dense matrix or lexical artifact, serializer/config hash, model/tokenizer revision, dimension, token/window coverage, device/dtype, preview flag. |
| `TrialEmbedding` | Profile/version ID, vector, representation signature, section masks/counts, pooling weights/provenance, manifest. |
| `IndexManifest` | Index ID, corpus version, profile list/hash, representation signature, search method and build time. |
| `AlignmentGroup` | Group ID, A requirement IDs, B requirement IDs, candidate scores, assignment method, group evidence and unresolved issues. Each requirement belongs to at most one accepted assignment group per pair. |
| `ComparisonResult` | A/B profile versions, retrieval score, alignment groups, unassigned IDs, per-group assessments, optional aggregate scores, method/scale versions, evidence, review state, limitations and usage. |
| `TrainingManifest` | Data/partition/label hashes, objective definitions and weights, model/config revisions, seeds, hyperparameters, checkpoint policy, hardware and provenance. |

Retrieval relevance: cosine on matching dense representations. It ranks candidates. It has no calibrated clinical cutoff unless separately evaluated.

Proposed requirement assessment categories: `equivalent|A_narrower|B_narrower|mixed|related_unresolved|unrelated`. Evidence/context insufficiency is a separate issue/status and cannot be coerced into a negative class. Exact category definitions require reviewed examples before label freeze. Trial-level labels must be obtained for whole profiles; voting over requirement labels is not an agreed aggregation rule.

Proposed trial restrictiveness convention: positive direction means A is narrower than B within a declared comparison population. Ordered categories may be preferable initially. A continuous magnitude is unavailable until anchors and an evaluation target are defined. `aggregate_agreement` and `restrictiveness_value` remain null with a reason while those contracts are open. No old arithmetic score is a default research target.

For optional importance pooling: finite nonnegative weights are normalized within each profile, sum to one, and carry provenance. All-zero weights fail. Equal weights are `1/n`. In separate I/E pooling, section-presence masks distinguish unknown and declared-empty sections; define branch weights and similarity behavior in the experiment manifest before use. Missing evidence must never be represented as ordinary zero-valued clinical evidence.

Overlapping token windows retain position maps; pooling must account for overlap or explicitly evaluate its bias. No configuration can raise sequence length beyond a model’s supported positions and call that full-context support.

Proposed storage roots: `artifacts/models/{artifact_id}/` for model/checkpoint exports, `artifacts/embeddings/{representation_signature}/` for versioned bundles/indexes, and `runs/` for comparison manifests. Paths are resolved through manifests; preparation never depends on embedding files.

Persistence uses immutable artifact directories and JSON manifests, with vectors/checkpoints in a suitable binary format. Model loading must not execute untrusted downloaded code by default. Model-license and artifact-source checks precede redistribution.

## 8. Dependencies and Integration

The repo currently installs no ML dependencies. Proposed local stack: NumPy, PyTorch and Sentence Transformers; scikit-learn for TF-IDF if selected. Add one BM25 implementation only if included in the experiment plan. Baseline choice is pending, not a requirement to implement every historic model.

Candidates and primary sources:

- [MPNet sentence encoder model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2): general sentence/short-paragraph baseline; its documented default truncation makes explicit length handling necessary.
- [BioLORD model card](https://huggingface.co/FremyCompany/BioLORD-2023): clinical representation candidate; review its license and task fit.
- [Trial2Vec paper](https://aclanthology.org/2022.findings-emnlp.476/): whole-trial retrieval comparator whose inputs and evaluation pool must be adapted or kept native.
- [Sentence Transformers input-length documentation](https://www.sbert.net/examples/sentence_transformer/applications/computing-embeddings/README.html): model-specific sequence limits.

Configuration owns model IDs/revisions, offline cache, device, batch size, maximum tokens, window overlap, pooling mode, shortlist K, alignment thresholds and optional provider settings. Values must be recorded per run. No hardcoded legacy MPNet artifact path or Modern AutoCrit dependency.

## 9. Behavioral Specification

1. Require compatible profile readiness and selected stage.
2. Serialize source-backed requirements, enforce length policy, encode and validate vectors.
3. Pool using the selected manifest, rejecting incompatible or empty input.
4. Query the matching index, apply explicit scope/exclusion rules and return a stable shortlist.
5. For each selected comparison, propose counterpart groups; expose unassigned requirements.
6. Assess supported groups and emit typed comparison outputs. Detailed review is asynchronous through dashboard jobs.

Candidate alignment can use a deterministic assignment baseline with explicit unmatched options. One-to-one atom matching is insufficient for grouped requirements; many-to-many cases require an assignment-group representation and review. Each group’s members are reserved once in any aggregate calculation.

Training states: `queued → running → pause_requested → paused → running → completed`, plus `failed|cancelled`. Pause is cooperative at a safe optimizer-step boundary; resume verifies all manifest identities. Progress covers preprocessing, training, validation and export, including step counts and stage timing. Completing the last epoch does not mark the job complete until selected-model export and report writing succeed.

## 10. Error Handling and Observability

Reject stale/incompatible model/index/profile combinations with diagnostic identities. On OOM, fail or retry at a visibly reduced batch size under the same input policy; never shorten the source silently. Offline model-unavailable errors identify the missing artifact and offer explicit download/setup, not a different model.

Record per-stage duration, cache use, device, peak memory if available, token lengths, window counts, missing sections, candidate counts, unmatched coverage, provider usage and known/unknown cost. Log model/config hashes and seeds, not source text or secrets. Comparison failure for one candidate preserves other completed candidate results with separate statuses.

## 11. Testing and Validation

| Requirement | Required validation |
| --- | --- |
| ENC-FR-001 | ID/order/role/scope serialization fixtures; grouped conditions produce one countable vector. |
| ENC-FR-002 | Boundary token lengths, long exceptions at the tail, repeated overlap and all-token coverage checks. |
| ENC-FR-003 | Equal-pool formula, section masks, declared-empty versus unknown, empty and zero-norm fixtures. |
| ENC-FR-004 | Exact search against manual dot products; self/duplicate exclusion; filters; ties; K larger than pool. |
| ENC-FR-005 | Inclusion/exclusion equivalents, opposing mutation rules, one-to-many groups, missed counterpart and no-reuse tests. |
| ENC-FR-006 | Similarity/assessment/direction separation, reversed inputs, identical profiles and unsupported/mixed cases. |
| ENC-FR-007 | Unique-budget invariants; approved score-version required; no score from unavailable or stale contract. |
| ENC-FR-008 | Edit/revision/config/index invalidation and immutable prior artifacts. |
| ENC-FR-009 | Checkpoint selection isolated from test data; pause/resume equivalence on a small deterministic training fixture; interrupted export recovery. |
| ENC-FR-010 | Identical candidate pools and splits across pooling/weighting ablations. |

Clinical quality is assessed under [evaluation.md](evaluation.md), independently of numerical integration tests. Record ranking changes under paraphrases, negation, thresholds, exceptions and stage changes. Benchmark hundreds of cached trials with exact search before proposing ANN or cloud services.

## 12. Implementation Plan

| Task | Objective / affected components | Prerequisite | Deliverable / completion criterion |
| --- | --- | --- | --- |
| ENC-1 | Freeze serialization, readiness, label and comparison contracts; `schemas.py`. | Preparation/evaluation review. | All example outputs validate; open score fields stay explicitly unavailable. |
| ENC-2 | Implement frozen lexical/dense adapters and length checks. | Base-model/license selection; ENC-1. | ENC-FR-001/002 numerical and coverage tests pass. |
| ENC-3 | Implement equal and separate-section trial pooling/indexing. | ENC-2; missing-section policy. | ENC-FR-003/004/008 pass; frozen retrieval benchmark produced. |
| ENC-4 | Implement requirement candidates, assignment groups and assessment interfaces. | Reviewed counterpart contract; ENC-2. | ENC-FR-005/006/007 invariants pass; unmatched issues remain visible. |
| ENC-5 | Add task-specific training and safe checkpoints. | Frozen training/validation labels and target choice. | ENC-FR-009 pass; held-out evaluation runs under locked settings. |
| ENC-6 / conditional | Train ordered head and test weighting/learned pooling. | Restrictiveness/score targets approved and sufficient labels. | ENC-FR-006/010 reports with uncertainty and comparison to frozen baselines. |

## 13. Definition of Done

- [ ] Encoding unit, serializer, length handling and section policies frozen.
- [ ] All Must Have acceptance tests pass, including stale artifacts and unavailable scores.
- [ ] No silent truncation, duplicate group counting or unsupported clinical interpretation.
- [ ] Baseline and learned artifacts have full source/config/model provenance.
- [ ] Reviewed requirement and trial-level evaluation completed on held-out families.
- [ ] Claims match demonstrated targets; limitations and abstentions are reported.
- [ ] Training progress, pause/resume and atomic export validated if training is included.
- [ ] Dashboard exposes only available configurations and preserves method identity.

## 14. Risks, Assumptions, and Open Questions

- Primary research target needs confirmation: trial relevance, relative restrictiveness, or both with separately evaluated outputs.
- Define “comparable” before choosing positives/negatives. Shared disease alone may be insufficient; overly strict filters can hide useful comparators.
- Similarity training should bring counterpart requirements together even if restrictions conflict. Ordered assessment therefore needs its own objective.
- Select one general sentence baseline, one clinical baseline and a lexical baseline within compute budget; Trial2Vec is conditional on reproducible artifacts and fair inputs. No novelty claim is established by this specification.
- Shared encoder plus pooling/head is a candidate architecture. Learned attention, long-context encoding and section-specific branches need ablations, not assumptions of benefit.
- Restrictiveness can cross across requirements. An overall ordering needs an agreed clinical target; patient exclusion percentages need patient data.
- How many reviewed trial pairs can support training? Existing 100-trial extractions are potential source material, currently archived, with prior exposure and grouping issues to audit.
- Importance labels and the old MPNet task may transfer poorly. Reuse requires an explicit legacy baseline and cannot substitute for requirement/trial relevance supervision.
