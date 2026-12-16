# TriAlign — final submission

Jonathan Ma and Jiatong Gao

TriAlign compares two trials' extracted eligibility criteria, assesses matched requirements, predicts criterion importance, and explains an overall similarity score that retains unmatched criteria.

## Install

Model dependencies require Python **3.11–3.13** (3.12 recommended). If your default `python3` is 3.14 or 3.10, setup automatically looks for an installed compatible interpreter, preferring 3.12. You do not need to change your system default. You need internet for Python package installation and approximately 4 GB of disk space plus dependencies. Data and model weights are included; no existing environment, model cache or Modern AutoCrit installation is required.

## Quick start for the TA

After unzipping, open a terminal inside `trialign_submission`. Run these four commands in order, waiting for each to finish successfully before the next:

```bash
python3 submission.py setup
python3 submission.py verify
python3 submission.py test
python3 submission.py serve
```

Expected sequence: setup prints **Setup complete**; verify reports **checksum failures: 0** and verifies both approved workbook hashes; test prints **PASS** and reproduces the metrics below; serve prints the dashboard URL and stays running. Open **http://127.0.0.1:8766**. No environment activation, separate data download or API key is needed for these four commands. If a command fails, resolve its error before continuing. Stop serve with **Ctrl+C**.

The separate full-inference command under **Test and reproduce evaluation** regenerates every prediction from the supplied model weights; `test` checks the saved-prediction results.

Setup creates `.venv` and installs `requirements.txt`. `requirements-lock.txt` records the exact versions used in the clean macOS ARM64 test; other platforms have not been tested. To install those pins, use `python3 submission.py setup --requirements requirements-lock.txt`. If no compatible interpreter is found, install Python 3.12 and use `python3.12 submission.py setup`, or specify `python3 submission.py setup --python /path/to/python3.12`. On Windows, use `py -3.12` in place of `python3`. Run setup successfully before verify/test; those commands use the newly created environment regardless of your system default.

## Run the dashboard

```bash
python3 submission.py serve
```

Open **http://127.0.0.1:8766**. Use `--port 8767` if that port is occupied. Stop the server with **Ctrl+C** in its terminal.

On first startup, the launcher creates `runs/` and adds the recorded comparison, **Submission example — normalized comparison**. Open it under saved comparisons to inspect matching, importance, criterion paths, score contributions, source evidence and workbook export without an API key.

To run a new comparison:

1. Choose the saved corpus or upload `examples/demo_criteria.jsonl`.
2. Select **NCT00326599** and **NCT04310007**, checking the displayed titles and IDs.
3. Select **TF–IDF** retrieval and the **local trained importance model (MPNet)**.
4. Disable contextual LLM reasoning for an offline run, or configure API access below and enable it for a fresh agent run. Check the displayed call/time budgets, then start the comparison.
5. Inspect results and evidence, review individual criteria, and export a readable workbook.

Offline runs leave contextual agreement unresolved when exact tools lack sufficient evidence. The saved contextual comparison's score is **11.20/100**; a new tools-only run is a different assessment. Source and unmatched uncertainty remain substantial.

### API access

Copy `.env.example` to `.env` and enter your own `OPENAI_API_KEY`. Choose judge/critic models available to your account in provider settings. The example defaults to `gpt-4o-mini`; availability depends on the provider/account. Restart the server after editing `.env`.

Fresh contextual judgments send selected criterion text/context to the provider and incur API charges. Saved comparisons, local importance prediction and evaluation require no API key. Credentials are not included.

TF–IDF and pinned MPNet weights work offline. Saved BioLORD/BioBERT outputs are included; rerunning those optional retrieval models requires acquiring their artifacts under the upstream terms. Their weights are not bundled.

## Test and reproduce evaluation

```bash
# Check every reported held-out metric, bootstrap interval and saved score.
python3 submission.py test

# Independently regenerate predictions on all 405 held-out test criteria.
python3 submission.py evaluate --mode inference

# Regenerate predictions on the 347 development/validation criteria.
python3 submission.py evaluate --mode inference --split validation
```

`test` recomputes results from individual saved predictions; it does not run a software unit-test suite. `evaluate --mode inference` reloads the supplied weights and predicts again, without training or API calls. Results are written to `outputs/`; discrepancies cause a nonzero exit. `python3 submission.py evaluate` is an alias for the saved-prediction evaluation. A partial model check is available with `--mode inference --limit 3`.

Evaluation averages absolute importance errors within each trial and then averages the 15 test trials equally. Errors below use a 0–100 importance scale. Within-10 is the pooled fraction of criteria predicted within ten points of their reference.

| Method | Trial-average absolute error | Within 10 points |
| --- | ---: | ---: |
| Training-mean constant | 11.09 | 51.6% |
| TF–IDF + ridge | 10.23 | 57.3% |
| Frozen MPNet + ridge | 10.78 | 56.0% |
| Fine-tuned MPNet | 9.57 | 62.2% |

The 10,000-draw paired trial-bootstrap interval for fine-tuned MPNet minus TF–IDF is **[−1.71, +0.54]** error points. It includes zero; superiority is not established. CPU inference takes several minutes. The launcher defaults to four CPU threads, configurable through `OMP_NUM_THREADS` and `MKL_NUM_THREADS`.

**Human review:** the project owner confirmed human approval of both the pair workbook and importance fitting snapshot on December 16, 2026. `configs/annotation_approval.json` records that confirmation and the exact workbook hashes; `verify` checks them. AI proposal provenance and historical row fields are retained unchanged. Approval was confirmed after the reported evaluation. These are human-approved, non-expert references; independent expert clinical validation, blinded external review and inter-rater reliability are not established. The 46 test records lacking numerical targets remain deferred.

## Submission contents

- **Final report:** `docs/report/final_report.pdf` — eight pages, including methods, results, failure cases, limitations and individual contributions.
- **Complete results:** `docs/report/case_results.html` — readable case-level results; `docs/report/results/` contains summary metrics, all test/validation outcomes, deferred targets, demo outcomes, baseline neighbor files and retrieval checks.
- **Source data:** `data/current/corpus/` — 3,537 criteria across 100 trials, source workbook, frozen Parquet and manifest. Registry URLs and source/context evidence are retained in `data/current/support/family_audit_v1/trial_inventory.json`.
- **Labeled cases:** `evaluation/importance_test.jsonl` — 405 test inputs/references/evidence; `importance_validation.jsonl` — 347 development cases; `pair_development.jsonl` — 375 historical pair proposals with human-approval status and preserved original review fields. The approved pair workbook is in `data/current/reviews/`. The 46 test cases lacking numerical targets are in `docs/report/results/test_deferred_cases.json`.
- **Data manifest and partitions:** `data_manifest.json` identifies sources, split roles and reference limitations; `data/current/support/partitions_v1/` contains frozen family-aware assignments and duplication checks.
- **Working system:** `src/trialign/` includes agent prompts, roles, schemas, tools, validation rules, orchestration, importance/scoring logic and the interactive web interface. `configs/` supplies the runtime and evaluation contracts.
- **Examples:** `examples/demo_criteria.jsonl` is a combined two-trial input; `examples/saved_comparison.json` preserves representative output, evidence and agent traces.
- **Models and fitting inputs:** `docs/logging/importance_mpnet_finetuned_2026-12-02/model/` holds the fine-tuned model. The adjacent `importance_ai_pilot_2026-12-02/` contains frozen baseline heads, fit metadata and the exact fitting workbook. `artifacts/model_cache/` contains the pinned MPNet weights required for offline baseline inference and retrieval.

Two historical pair manifests and the exact frozen relevance-contract excerpt are retained because partition verification hashes them. Other development archives, software tests, packaging validation logs and duplicate examples are omitted. `submission_manifest.json` lists file checksums; `verify` checks integrity and source/model provenance.

For an optional fresh training run using the preserved experimental cohort:

```bash
.venv/bin/python scripts/fine_tune_importance_pilot.py \
  outputs/retrained/model --training-config configs/importance_mpnet_finetune.yaml
```

Stop safely with Ctrl+C once and wait for the checkpoint message; resume with the same command plus `--resume`. Windows uses `.venv\Scripts\python.exe`. Reproduction needs no retraining. Preserve the supplied artifact and avoid tuning on the inspected test set.

Project code uses the included MIT license. Bundled MPNet snapshots retain their model cards and Apache-2.0 notice; see `THIRD_PARTY_NOTICES.txt` and `licenses/Apache-2.0.txt`.
