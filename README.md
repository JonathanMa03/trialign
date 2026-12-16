# TriAlign: Beyond Textual Similarity in Clinical Trial Eligibility Matching

**Jonathan Ma and Jiatong Gao**

## Abstract and preliminary results

TriAlign compares two clinical trials' extracted eligibility criteria and explains how individual requirements affect an overall similarity score. It identifies candidate counterparts, assesses agreement using exact tools and an AI agreement assessment with a separate evidence check, and combines matched and unmatched criteria using importance weights. Unmatched criteria retain their own weights rather than disappearing from the comparison. Raw importance is normalized separately within each trial so its criterion weights sum to 1; Trial A and Trial B each contribute 50% to the comparison. The local dashboard provides a grouped criterion-match graph, contribution bars, criterion paths, evidence inspection and run-local human review. TriAlign accepts extracted criteria independently; [Modern AutoCrit](https://github.com/JonathanMa03/modern-autocrit) is one upstream source.

The frozen corpus contains **3,537 reviewed criteria across 100 trials**. A fine-tuned MPNet importance predictor was evaluated against **human-approved, non-expert importance labels** on 405 scored criteria from 15 held-out trials. Its average trial-level absolute importance error was **9.57 points out of 100**, compared with **10.23 for TF–IDF + ridge**: a **6.4% observed relative reduction**. Within-trial rank correlation was 0.532 versus 0.467, and 62.2% versus 57.3% of predictions were within 10 importance points of their labels. The paired 95% interval for MPNet minus TF–IDF error was **[−1.71, +0.54] points**; a statistical advantage remains unestablished. Forty-six test criteria lacked resolved numerical labels and were excluded. These results evaluate importance prediction against the annotation rubric; clinical importance, pair agreement and whole-trial similarity still need independent clinical validation.

For architecture, scoring equations, annotation provenance, evaluation methods and implementation details, see the **[technical document](docs/notes/trialign_technical.pdf)** ([LaTeX source](docs/notes/trialign_technical.tex)).

Human approval of the pair workbook and importance snapshot was confirmed on December 16, 2026; see [the checksummed approval record](configs/annotation_approval.json).

## Datasets

| Dataset | Files | Status |
| --- | --- | --- |
| 100-trial eligibility corpus | [Reviewed Excel](data/current/corpus/trial100_v1.xlsx), [frozen Parquet](data/current/corpus/trial100_v1.parquet), [manifest](data/current/corpus/trial100_v1.parquet.manifest.json) | Frozen extraction corpus; 3,537 criteria, 100 trials. |
| Criterion pairs | [Pair relationship review workbook](data/current/reviews/pair_relationship_review.xlsx) | Human-approved pair-labeling dataset; confirmation and exact file hash are recorded in `configs/annotation_approval.json`. It is separate from criterion-importance labels and is not a clinically validated held-out benchmark. |

Use `data/current/` for current inputs. `data/working/` contains local proposals/checkpoints; `data/archive/` retains historical material. The criterion-importance review workbook is local at `data/current/reviews/criterion_importance_review.xlsx`. Training artifacts, logs and saved comparisons are local and untracked; they are not supplied by a fresh clone.

## 1. Initial setup and keys

Use **Python 3.11–3.13**; the current development environment uses Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[models,app,plots,dev]'
cp -n .env.example .env
```

Edit `.env` without committing it:

```dotenv
OPENAI_API_KEY=your-own-key
OPENAI_MODEL=gpt-4o-mini
# Optional separate judge/critic model overrides:
# TRIALIGN_JUDGE_MODEL=gpt-4o-mini
# TRIALIGN_CRITIC_MODEL=gpt-4o-mini

# Set only when this local artifact exists:
TRIALIGN_IMPORTANCE_MODEL_PATH=docs/logging/importance_mpnet_finetuned_2026-12-02/model
```

The model path enables the completed **fine-tuned MPNet importance predictor**; its final project name is still undecided. Obtain the complete exported artifact from the local experiment or train one below. A new clone does not contain the ignored `docs/logging/` artifacts. Paths in `.env` are relative to the repository. `--importance-pilot PATH` can override this setting for one dashboard process. This importance artifact is separate from the legacy encoder/relationship artifact configured by `TRIALIGN_MODEL_PATH`.

Local importance prediction and training require no paid API calls. Contextual judge/critic comparisons send criterion text to the configured provider and incur API charges. Without a key, tools-only comparisons remain available, with contextual agreement unresolved. Modern AutoCrit does not need to be installed.

For first-time training, cache the pinned public base model while connected to the internet:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-mpnet-base-v2', revision='e8c3b32edf5434bc2275fc9bab85f82640a19130')"
```

The experimental training config uses the local cache afterward. The exported importance model includes its own encoder for local inference.

## 2. Train, pause and resume the fine-tuned importance predictor

### Reproduce the current experimental training workflow

This workflow requires the preserved local experiment at `docs/logging/importance_ai_pilot_2026-12-02/`, including its original workbook snapshot, fit metadata and validation identities. It uses non-expertly reviewed importance labels: 2,451 training criteria and 347 validation criteria. It does not use test or quarantine targets. The checksummed original proposal provenance remains in the artifacts.

Use a **new output directory**; preserve the completed presentation model:

```bash
source .venv/bin/activate

# Validate configuration, source hashes and cohort identities without fitting.
python scripts/fine_tune_importance_pilot.py \
  docs/logging/importance_experiment_v2/model \
  --training-config configs/importance_mpnet_finetune.yaml \
  --check-only

# Start training.
python scripts/fine_tune_importance_pilot.py \
  docs/logging/importance_experiment_v2/model \
  --training-config configs/importance_mpnet_finetune.yaml
```

The encoder and continuous importance head are fine-tuned together. All serialized input tokens pass through overlapping windows. Configuration is in [importance_mpnet_finetune.yaml](configs/importance_mpnet_finetune.yaml); implementation and tunable parameters are explained in the technical document. The completed three-epoch CPU run took about 3 hours 10 minutes; duration depends on hardware.

Progress prints in the training terminal. In a second terminal, inspect it or request a pause:

```bash
source .venv/bin/activate
python scripts/trialign.py train-watch docs/logging/importance_experiment_v2/model
python scripts/trialign.py train-pause docs/logging/importance_experiment_v2/model
```

`train-watch` follows progress until completion or pause; run the pause command from another terminal or exit the watcher first. Alternatively, press **Control+C once in the training terminal**. Wait for **paused / checkpoint saved** before closing it. This stops the worker while preserving a resumable checkpoint.

Resume the same run with the same config and sources:

```bash
python scripts/fine_tune_importance_pilot.py \
  docs/logging/importance_experiment_v2/model \
  --training-config configs/importance_mpnet_finetune.yaml \
  --resume
```

Outputs are in `docs/logging/importance_experiment_v2/`: exported `model/`, checkpoints/progress in `model.training/`, and `fit.json`. A completed run needs no resume. New labels or configuration require a new experiment directory. Retraining does not change the dashboard model automatically: update `TRIALIGN_IMPORTANCE_MODEL_PATH` and restart the server. Do not tune against the already inspected test set; a new confirmatory comparison needs a fresh locked evaluation cohort.

### Train after completing human approval

The normal reviewed-label path enforces the review fields in `criterion_importance_review.xlsx`:

```bash
python scripts/trialign.py importance-train --check-only
python scripts/trialign.py importance-train
# Pause with Control+C once; then:
python scripts/trialign.py importance-train --resume
```

This path uses [importance_training.yaml](configs/importance_training.yaml) and writes `docs/logging/importance_v1/`. It refuses incomplete approvals; prefilled scores do not count as human approval. The current presentation flag accepts the experimental exported artifact described above; registering other reviewed artifacts follows the technical document's deployment workflow.

## 3. Start the dashboard and run a comparison

With `TRIALIGN_IMPORTANCE_MODEL_PATH` configured in `.env`:

```bash
source .venv/bin/activate
python scripts/trialign.py serve --port 8766
```

Open **http://127.0.0.1:8766**. The dashboard uses clinical-facing labels; **Details & review → How to read the scores and comparison terms** explains agreement, importance, within-trial ranks, score contributions and sensitivity ranges. To select the model explicitly instead:

```bash
python scripts/trialign.py serve --port 8766 \
  --importance-pilot docs/logging/importance_mpnet_finetuned_2026-12-02/model
```

1. Under **Choose input criteria → Source**, select **Saved 100-trial corpus**, then choose two different trials. For the presentation example, use `NCT00326599` and `NCT04310007`. Alternatively, set **Choose input criteria → Source** to **Upload extracted criteria**, then prepare a combined workbook or separate files for the two trials.
2. On **Set up comparison**, confirm **Local trained importance model (MPNet)** under **Criterion importance**. A configured fine-tuned artifact selects this by default. The same page contains matching, AI assessment and input selection. Agreement-assessor and second-check dropdowns load the configured API’s model list; if discovery fails, configured names remain available with an explicit status.
3. Choose **candidate retrieval** separately: **TF–IDF** is the lexical default and **BioLORD** is the clinical embedding option. Other baselines remain available through the CLI, not this simplified selector. The fine-tuned importance predictor weights criteria; it does not replace candidate retrieval or the contextual agreement agents.
4. Check the agreement-assessor and second-check model names. Open **Details & review** on the left for advanced provider settings, total time/call budgets and upload column mapping. Enable contextual LLM reasoning for agreement proposals; tools-only mode leaves unsupported contextual cases unresolved. Settings apply to new comparisons in this session.
5. Start the comparison and watch the loading bar on Setup. **Stop comparison** preserves completed work. Once the run finishes, the left navigation unlocks **Criteria & differences** (two trial groups linked by assigned counterparts, plus paths) and **Score contributions** (weighting, contribution bars and unmatched table). Limited/cancelled runs with scored data can also be inspected, with their status retained. Scroll/pinch to zoom either plot and drag to pan. The graph groups nodes by trial; spacing has no clinical-distance interpretation. Filled path dots have resolved run inputs; hollow dots retain provisional agreement, absence or importance. Select a criterion to open evidence and review in **Details & review**, which also holds logs and saved run settings.
6. On **Score contributions**, weighting feedback shows increased/equal/decreased score points relative to equal weights. Bars default to the full 0–100 score span (−50 to +50 contribution points around the 50-point reference). Adjust the view or fit contributions without changing the score. The unmatched section shows formulas and a 100-point accounting breakdown; its table omits the duplicate loss column. Filter by trial/text and order importance or weight share using Default / Min first / Max first. The table, plot previews and review window expose both continuous importance and current within-trial rank (1 = highest; ties share rank). Ranks update after review; Excel preserves both current and original proposed ranks. **What still needs review?** opens the explicit unresolved-input sensitivity bounds in Details & review; these are not statistical confidence intervals. Export the readable results workbook. Saved comparisons read from untracked `runs/`; deleting a saved run removes it from history. Review edits in a saved comparison do not approve training-workbook rows. Refresh clears the comparison form and restores provider defaults.

For a saved presentation comparison without new API calls, select the note **“Fine-tuned MPNet importance; prior agreement evidence reused”** when the local saved run is available. It uses new importance predictions with the original matching and agreement evidence; it is not a fresh judge/critic run.

Stop the server with **Control+C in its terminal**. Closing a browser tab does not stop it. If the port is already in use, reopen the existing server or launch with `--port 8767`. Restart after changing `.env`, model registration or Python code.
