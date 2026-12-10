# Evaluation specification

Status: research draft for review. No evaluation code or new benchmark exists in the reset branch. Proposed sample sizes and statistical rules must be agreed before labels or held-out outcomes are inspected.

## 1. Overview

Evaluate whether eligibility preparation and learned representations support useful, explainable comparisons between trials. Measure preparation, requirement matching, trial retrieval and relative restrictiveness separately, then examine end-to-end effects.

Deliverables: annotation contracts, source/profile manifests, family-aware partitions and exposure records, evaluation runners, comparison reports, uncertainty estimates and failure analyses. Prior implementation checks or importance-regression results supply historical context only; they do not evaluate these new targets.

Current environment: Python 3.11–3.13, no runtime dependencies or benchmark data on `elig-embed`. All files, interfaces and sample plans here are proposed.

## 2. Scope

Owns target definitions, label collection, partition integrity, metrics, statistical comparisons and claims checks. Other specs own source extraction, preparation, encoding and user interaction.

In scope: deterministic-versus-assisted preparation; lexical/frozen/learned retrieval; I/E pooling and importance ablations; ordered comparison and explanation checks when labels exist; performance and reviewer-effort measurements.

Out of scope initially: patient-level eligibility accuracy, population overlap or exclusion percentages, clinical deployment outcomes and clinical recommendation safety certification. These need suitable patient data and a separate study.

## 3. Functional Requirements

| ID / priority | Requirement and behavior | Preconditions → postconditions | Acceptance criteria |
| --- | --- | --- | --- |
| EVAL-FR-001 / Must Have | Freeze each task’s inputs, labels, unit, scope and primary endpoint before evaluation. | Reviewed protocol → immutable evaluation contract. | Runner rejects missing contract or incompatible label/score versions. Research changes create a new exploratory contract. |
| EVAL-FR-002 / Must Have | Track source, family, version, prior exposure and partition provenance. | Trial inventory → family-aware train/validation/test assignments. | No linked trial versions, amendments or family members cross partitions; exposed cases cannot silently become untouched test cases. |
| EVAL-FR-003 / Must Have | Distinguish human decisions, AI proposals and unresolved labels. | Annotation records → eligible task-specific reference sets. | Training/test eligibility follows a declared review policy; AI-generated fields cannot impersonate independent human adjudication. |
| EVAL-FR-004 / Must Have | Evaluate source preparation against reviewed sections and requirements. | Source-level reference and output → coverage/grouping/qualifier metrics. | Missing requirements and failures remain in denominators; no quality report based only on successfully prepared cases. |
| EVAL-FR-005 / Must Have | Evaluate requirement and trial retrieval using explicit candidate universes and judgments. | Ranked outputs and judged pool → ranking metrics plus judgment coverage. | Pooled evaluation is labeled; unknown relevance never silently becomes a reviewed negative; corpus recall is unavailable without exhaustive judgments. |
| EVAL-FR-006 / Must Have | Evaluate relative restrictiveness and agreement only against matching reviewed targets. | Compatible outputs/reference → metrics and abstention coverage. | Mixed/context-limited cases retained; candidate identification and relationship accuracy are reported separately. |
| EVAL-FR-007 / Must Have | Compare methods on paired, identical evaluation cases with clustered uncertainty. | Locked model outputs and partition → paired estimates/CIs and sample counts. | Sampling unit, seed, repetitions, missing cases and direction of improvement are explicit. No certainty claim from a CI crossing zero. |
| EVAL-FR-008 / Must Have | Evaluate explanation fidelity and robustness separately from readable wording. | Comparison outputs and controlled perturbations → evidence/fidelity report. | Tests inspect changed requirements, negation, timing, exceptions and stage; exact mechanical invariants and clinical judgment tests are separated. |
| EVAL-FR-009 / Must Have | Produce reproducible reports including failures, resource use and provenance. | Run manifest → machine-readable results and readable tables. | Same saved outputs/contracts reproduce metrics; hardware, runtime, provider calls and unknown costs are disclosed. |
| EVAL-FR-010 / Should Have | Run staged sampling and annotation-effort pilots before corpus-scale labeling. | Proposed sample plan → reviewed pilot and revised effort estimate. | Pilot exposes ambiguous task definitions before training; any reused pilot cases are marked development/exposed. |

## 4. Non-Functional Requirements

- Integrity: zero family/version leakage in a valid manifest; zero untraceable labels; no test-based checkpoint, threshold or pooling selection.
- Reproducibility: immutable input/output hashes, metric implementation version, random seeds, bootstrap indices or recreatable sampling settings, and actual sample counts.
- Transparency: reports state units—requirements, ordered trial pairs, query trials and families—and never treat repeated rows as independent subjects.
- Efficiency: evaluate saved outputs without provider calls; inference generation is a separate, budgeted stage. Avoid all-pairs clinical annotation by default.
- Privacy: reviewers see the necessary protocol evidence; exported analytics omit credentials and identifiable reviewer details where unnecessary. Patient data is outside the initial scope.
- Compatibility: local CPU metric computation; optional plotting dependencies. Human expertise and time limits are documented study constraints.
- Numerical validity: undefined statistics are null with a reason; zero-variance correlations, empty pools and missing class denominators cannot become fabricated zeros.

## 5. Module Architecture

Proposed `src/trialign/evaluation/`:

- `contracts.py`: target/label/metric contract validators.
- `inventory.py`: source families, duplicate checks, exposure and partitions.
- `sampling.py`: reviewed pools and sampling-probability manifests.
- `annotations.py`: annotation/review validation and task reference views.
- `preparation.py`, `retrieval.py`, `comparison.py`: separate task metrics.
- `statistics.py`: paired cluster resampling and diagnostic checks.
- `report.py`: reproducible artifacts and readable summaries.

Evaluation consumes immutable snapshots and model outputs. It must not import training loops to calculate metrics or mutate model state. Training consumes only explicitly allowed train/validation views; held-out test access is a separate final evaluation operation.

## 6. Interface Specifications

Proposed public interfaces:

```python
validate_study(contract: EvaluationContract, data: DatasetManifest) -> IntegrityReport
sample_review_pool(plan: SamplingPlan, outputs: Sequence[RetrievalResult]) -> ReviewPool
validate_annotations(records: Sequence[Annotation], *, contract: LabelContract) -> LabelAudit
evaluate_preparation(predictions, references, *, contract) -> TaskReport
evaluate_retrieval(rankings, judgments, *, contract) -> TaskReport
evaluate_comparisons(predictions, references, *, contract) -> TaskReport
compare_methods(reports: Sequence[TaskReport], *, plan: StatisticalPlan) -> ComparisonReport
write_report(report: EvaluationReport, *, output_directory: Path) -> ReportArtifacts
```

Required contract fields: task/version, source/profile versions, candidate universe, partition hash, permitted review states, metrics, primary endpoint, aggregation units, excluded-case rules and statistical plan. `StatisticalPlan` specifies method pairs, resampling cluster, repetitions, seed, interval method and exploratory/confirmatory status.

Public failures: `LeakageDetected`, `UnfrozenContract`, `MissingProvenance`, `IncompatibleTaskLabels`, `InvalidRanking`, `UnsupportedRecallClaim`, `InsufficientEvaluationData`. Small samples can yield a diagnostic report instead of a significance test.

## 7. Data Specifications

### Reference labels

Proposed initial labels for review:

| Task | Annotation unit / required judgment |
| --- | --- |
| Section extraction | Source document and exact I/E/shared/context spans, with unresolved source issues. |
| Preparation | Complete requirement groups, qualifier/logic attachment, stage/scope and covered source spans. |
| Requirement retrieval | Cross-trial candidate pair: `counterpart|related_not_comparable|unrelated|insufficient_context`. Counterparts may express opposing conditions. |
| Trial retrieval | Query/candidate profile pair within a declared clinical scope: proposed grades 0 (unsuitable), 1 (useful partial comparator), 2 (strong comparator), or unresolved. Review the grade rubric before use. |
| Relative restrictiveness | Ordered trial pair under a declared reference population: `A_narrower|B_narrower|equivalent|mixed|insufficient_context`. Definitions and source evidence required. |
| Continuous agreement/importance | Optional separate contract with explicit anchors and reviewer protocol; unavailable as a benchmark until defined. |

Each `Annotation` stores IDs/versions, task/rubric version, label, evidence, reviewer role/expertise, actor type, timestamp, uncertainty, provenance of any AI proposal and adjudication lineage. Proposed reference policy: two independent reviewers on the pilot and all test cases, followed by documented resolution or retained unresolved status. If staffing prevents this, revise and disclose the study before calling labels validated. A reviewer exposed to AI suggestions is recorded as AI-assisted; a blinded audit subset assesses suggestion effects.

Proposed storage: versioned annotation manifests under `data/reviews/`, family/exposure/partition manifests under `data/partitions/`, and generated reports/per-case outputs under `runs/evaluation/{evaluation_id}/`. Importing source data or freezing a release is an explicit action; this specification creates no dataset.

### Partitions and data reuse

Old source material can be reconsidered, but the reset branch currently contains no corpus. Before importing the archived 100-trial corpus, audit access rights, linked studies, versions, earlier manual review, demo use and model development exposure. Reconstruct complete requirements in a new version. Old atomic or importance labels cannot automatically label the new groups.

Partition trial families before forming training pairs; both members of a supervised within-split pair must belong to that split. Reversed pairs stay in the same split. Proposed initial evaluation uses held-out families for both queries and candidate profiles. A production-like search over a mixed known corpus is a separate analysis with candidate exposure declared. Existing partition counts are historical and need a fresh audit for this task.

### Sampling proposal

- Begin with 12–20 development trial profiles across several families and 20–30 deliberately varied trial comparisons. These are planning estimates, not a power calculation or an already selected cohort.
- Review complete I/E sections and grouping on these profiles first. Include negation, exceptions, timing, mixed stages and missing counterparts.
- For retrieval, pool the union of top candidates from lexical, frozen general, frozen clinical and learned variants, plus randomly sampled and clinically difficult candidates. Retain method origin, selection probability where known and sampling seed; blind method/score from reviewers.
- Deduplicate judgments by profile versions. Review counterparts and nonmatches; do not force random samples to be negatives.
- For a manageable subset of query pools, review every candidate to permit genuine recall measurements and inspect pooling bias. Expand only after annotation time and disagreement are measured.
- Keep held-out families unexposed to model or rubric tuning; determine final sample size from available families, primary effect and pilot variance. No promise of statistical power from trial count alone.

## 8. Dependencies and Integration

Internal inputs: extraction snapshots, preparation references, encoder rankings/comparisons and training manifests. Evaluation owns reference eligibility and freezes. Dashboard may display report artifacts but cannot recompute authoritative metrics with separate formulas.

Proposed libraries: NumPy, pandas or equivalent tabular tooling, SciPy/scikit-learn for reviewed metrics and optional plotting. Pin exact versions during implementation; no new dependency is currently installed by this spec.

Candidate external comparator: [Trial2Vec](https://aclanthology.org/2022.findings-emnlp.476/) studies trial-document retrieval. Its native task, corpus and inputs differ from eligibility-only comparison, so any adapter needs a separate input/split contract. Published scores cannot be treated as directly comparable to a new local benchmark. Model cards in [encoder.md](encoder.md) provide candidates, not evidence of superiority on our task.

## 9. Behavioral Specification

### Preparation

Report source-section recall/precision, requirement detection/grouping precision/recall, qualifier preservation, duplicate rate and unresolved/failure rate. Matching predicted groups to reviewed groups must use a frozen span-overlap/assignment rule and report partial matches; the exact overlap threshold is a rubric decision before evaluation. Count critical lost negation/exception/time qualifiers separately.

### Retrieval

Proposed primary trial retrieval metric: query-macro nDCG@5 within the declared judged universe. For relevance grade `r`, use gain `2^r - 1`, discounted by `log2(rank+1)`. nDCG divides this discounted gain by the ideal ordering of the same judged universe. If ideal gain is zero, report undefined and count those queries separately.

Report Precision@5 using relevance grades at least 1, plus judged coverage and useful-candidate yield. Use a fixed denominator of 5 for full eligible pools; if fewer than five eligible candidates exist, report a separately labeled small-pool metric with denominator `min(5, pool_size)`. Unjudged top-ranked candidates make a final judged metric incomplete; obtain judgments or label bounds/coverage, not automatic negatives. Label pooled nDCG as relative to the pool. New methods require pool expansion/rejudgment before fair comparison.

Requirement retrieval uses Precision@5 and, on exhaustively judged pools, Recall@K and MRR. Corpus-wide recall is available only with a complete relevant-set reference. Report candidate retrieval and assignment quality separately so missed matches are attributable.

### Comparison and explanation

Report macro-F1, per-class precision/recall, confusion matrices, direction errors, and prediction coverage for ordered labels. Unknown evidence is retained as an abstention, with coverage/accuracy together. Continuous targets, if approved, use trial/family-balanced MAE and rank correlation with explicit units; prediction-versus-constant checks are diagnostic. Neither a tolerance such as “within 10” nor a probability interpretation is assumed.

Explanation assessment checks source support, qualifier retention, consistency with the predicted direction and response to controlled changes. Reversing trials must reverse directional outputs; symmetric similarity remains invariant within tolerance. Paraphrases, duplicate source presentation and sentence-boundary changes test robustness; clinical effect sizes for added requirements require reviewed expectations.

### Statistics and resources

Compute query metrics first, then aggregate with equal query weight and report family-macro sensitivity. For comparisons, aggregate within the independent family unit before uncertainty calculations. A pair sharing either family creates dependence: resample disjoint family blocks, use a justified multiway-cluster method, or report descriptive results if an adequate independent design is unavailable. Do not bootstrap rows as independent.

Proposed interval procedure: paired cluster bootstrap, 2,000 repetitions, 95% percentile interval and recorded seed for a predeclared primary method difference. Both methods use identical resampled units. Report absolute effect and CI; multiplicity correction or explicitly exploratory labeling is required for many contrasts. Do not select the best test result and report it as prespecified. Few independent families yield unstable intervals and must be disclosed.

Measure cold/warm preprocessing, encoding, local retrieval, detailed comparison, provider time/calls/cost and review time separately on declared hardware. Averages exclude no failed jobs silently.

## 10. Error Handling and Observability

Invalid partitions stop evaluation. Missing/unsupported labels produce a label audit and explicit excluded/unresolved counts, with sensitivity analysis where practical. Undefined metrics are null with a reason and eligible denominator. Failed inference remains a coverage failure.

Every report records contract/hash, data versions, model versions, sample/cluster counts, judgments and coverage, bootstrap settings, failures and elapsed time. Persist per-case outputs so aggregate numbers can be reproduced. Test-set changes require a new benchmark version and a logged rationale.

## 11. Testing and Validation

| Requirement | Validation |
| --- | --- |
| EVAL-FR-001 | Contract/version mismatch rejection and freeze/revision history fixtures. |
| EVAL-FR-002 | Linked NCTs, amendments, reversed pairs and previously exposed trials injected across splits must fail audits. |
| EVAL-FR-003 | AI-only, AI-assisted human, independent human, corrected and unresolved annotation fixtures. |
| EVAL-FR-004 | Known omissions, duplicate groups and lost negation in a hand-scored source fixture. |
| EVAL-FR-005 | Hand-calculated rankings including zero ideal gain, unjudged candidates, short pools and exhaustive versus pooled recall. |
| EVAL-FR-006 | Ordered labels, swapped pairs, abstentions, mixed cases and absent class denominators. |
| EVAL-FR-007 | Paired bootstrap fixture; connected-family dependency check; exact seed replay; no paired-row independence assumption. |
| EVAL-FR-008 | Controlled qualifier, negation, duplicate and stage changes with source-linked expected outcomes. |
| EVAL-FR-009 | Recompute report from saved outputs without API calls; compare hashes/tables; failures remain visible. |
| EVAL-FR-010 | Sampling replay, method-blind presentation, deduplication and recorded selection origins. |

Integration tests run extraction → preparation → retrieval → comparison on a small reviewed fixture. Semantic quality tests use reviewed labels rather than expectations generated by the system being tested. Numerical test tolerances and reference calculations are pinned. Performance tests disclose data and hardware limits.

## 12. Implementation Plan

| Task | Objective / components | Prerequisite | Deliverable / completion criterion |
| --- | --- | --- | --- |
| EVAL-1 | Agree targets, rubric, source/profile units and study scope; contracts/annotations. | Research review across all specs. | Reviewed examples resolve target ambiguity; primary endpoint chosen. |
| EVAL-2 | Audit candidate corpus, families and exposure; inventory/partitions. | Source access and EVAL-1. | Leakage audit and versioned partitions accepted. |
| EVAL-3 | Run development annotation pilot and time study; sampling/review artifacts. | EVAL-1/2. | Disagreement and effort report; final sampling and reviewer plan chosen. |
| EVAL-4 | Implement metrics and uncertainty with hand-scored fixtures. | Frozen contracts/statistical plan. | EVAL-FR-004–009 numerical tests pass. |
| EVAL-5 | Lock methods and evaluate held-out families. | Frozen models, test references, no tuning access. | Reports reproduce and claims match effect/uncertainty/coverage. |
| EVAL-6 / optional | External/native comparator and patient-level extension. | Appropriate artifacts, data rights and separate protocol. | Task-aligned comparison or separately labeled native result. |

## 13. Definition of Done

- [ ] Source/profile/label contracts, primary endpoint and sampling plan approved.
- [ ] Family, version and exposure audits pass; test set remains protected from tuning.
- [ ] Independent reference review policy implemented and reviewer expertise disclosed.
- [ ] All Must Have requirements have passing validation cases.
- [ ] Undefined, unresolved, failed and unjudged cases have explicit denominators.
- [ ] Paired effects/CIs use a justified independent unit and disclose small-sample limitations.
- [ ] Baselines share task inputs and candidate universes, or differences are clearly reported.
- [ ] End-to-end and per-stage results, failure cases, resource use and claim limits are documented.

## 14. Risks, Assumptions, and Open Questions

- The main clinical construct remains open: a useful comparator versus a more restrictive profile may require different labels and reviewer expertise.
- Without independent clinical reviewers, the output is an exploratory evaluation against non-expert references. Decide the feasible reviewer panel before benchmark claims.
- Trial-family links and old development exposure can reduce usable held-out data. More source trials may be needed; do not force an old 68/15/15 split.
- Pooled judgments favor participating retrievers. An exhaustive small-pool analysis and expansion for new methods are needed to estimate that bias.
- Sparse graded labels and few families limit model selection and confidence intervals. Pilot counts are effort estimates, not sample-size justification.
- Continuous restrictiveness magnitude, importance rubric, clinical release thresholds and aggregation all need review. No numerical scoring contract is frozen here.
- Statistical improvement, reviewer usefulness and clinical validity are distinct outcomes; claims must identify which one was measured.
