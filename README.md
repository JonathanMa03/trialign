# TriAlign: Eligibility Embeddings

TriAlign aims to compare clinical trials through their complete eligibility requirements. A clinician or researcher can supply an inclusion/exclusion (I/E) section, upload a protocol or provide an NCT ID. TriAlign will retrieve trials with similar eligibility profiles and explain which requirements make the trials more or less restrictive. Comparisons can be one versus one or one versus many.

This branch is a fresh project scaffold. Eligibility preparation, embedding, retrieval, comparison and the dashboard will be rebuilt for this workflow. Training and evaluation results from the previous implementation do not describe this version.

## Intended workflow

1. **Obtain inclusion/exclusion text.** Accept a supplied I/E section directly, locate and extract the inclusion and exclusion criteria from an uploaded protocol, or retrieve the registered eligibility text using an NCT ID. Preserve the source and available version/date, then separate inclusion and exclusion while retaining shared context. Modern AutoCrit can optionally supply extracted requirements; TriAlign will support these input paths independently.
2. **Prepare complete requirements.** Retain inclusion/exclusion status, parent context, enrollment stage, timing, thresholds, exceptions and AND/OR structure. Sentence and list splitting provide initial chunks; dependent statements stay together. Preserve source locations and review ambiguous boundaries.
3. **Encode requirements.** Produce one vector per complete requirement with a shared encoder. Inclusion/exclusion status and the actual eligibility condition accompany each requirement. Related requirements can be counterparts even when their conditions conflict.
4. **Represent and retrieve trials.** Pool requirement vectors into trial representations. Compare pooling all requirements with separate inclusion/exclusion pooling. Cache corpus embeddings to retrieve a shortlist for one-versus-many comparisons.
5. **Compare and explain.** Align requirements across selected trials and assess agreement and relative restrictiveness using their source context. Show matched and unmatched requirements, exceptions and unresolved cases. Allow mixed results when restrictions cross.

Embeddings locate relevant counterparts and trials. Relative restrictiveness requires its own comparison target and evaluation. Any numerical scale, importance weighting or aggregation rule will need a defined contract and reviewed examples before implementation.

## Preparation and review

Use deterministic parsing for headings, lists, sentence boundaries and source tracking where possible. Targeted agents can help resolve dependent sentences, cross-references and ambiguous logical scope, with an independent check against the source and human review where needed. Cache and version accepted requirements so repeated comparisons use consistent inputs.

TriAlign must run without a Modern AutoCrit installation or configuration.

## Evaluation plan

- Preparation: missing requirements, lost qualifiers, incorrect grouping and duplicated rules.
- Requirement matching: clinically meaningful counterparts, including opposing conditions and unmatched requirements.
- Trial retrieval: relevant comparators under a defined disease, treatment-line and enrollment-stage scope.
- Trial comparison: reviewed agreement and directional restrictiveness, with held-out trial families and mixed cases.
- Explanation: whether changing a requirement changes the result as claimed.

Importance prediction may be evaluated as a supporting task. The model and training objectives will be chosen for requirement matching and trial-level comparison. Patient-population overlap would require representative patient data.

## Repository setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The scaffold has no runtime dependencies. Model and provider dependencies will be added with their implementations.

For optional provider credentials:

```bash
cp -n .env.example .env
```

Edit `.env` locally. Keys are excluded from Git. The scaffold does not yet load provider settings or make API requests.

## Repository layout

- `src/trialign/`: minimal Python package for the new implementation.
- `data/`: empty starting point for new, versioned data.
- `docs/notes/trialign_technical.tex`: research overview, module descriptions and related literature; detailed module contracts are in `specs/`.

There are no training or dashboard commands in this reset scaffold. The previous application and data were removed from this branch; the earlier implementation remains in Git history.
