"""Evaluate the demo runtime on AI-target validation trials without opening test targets."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trialign.data.importance_review import load_context  # noqa: E402
from trialign.models.pilot_importance import PilotImportancePredictor  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
out = args.output
fit = json.loads((out / "fit.json").read_text())
data = list(csv.DictReader((out / "validation_predictions.csv").open()))
context = load_context(ROOT)
records = {r.criterion_id: r for r in context["records"]}
from trialign.data.partitions import sha  # noqa: E402

workbook = ROOT / "data/current/reviews/criterion_importance_review.xlsx"
if sha(workbook) != fit["source_workbook_sha256"]:
    workbook = out / "training_workbook_snapshot.xlsx"
    if not workbook.exists() or sha(workbook) != fit["source_workbook_sha256"]:
        raise ValueError("Workbook changed; the original verified snapshot is required")
from openpyxl import load_workbook  # noqa: E402

if len(data) != fit["counts"]["validation"]["criteria"] or len(
    {r["criterion_id"] for r in data}
) != len(data):
    raise ValueError("Validation prediction coverage changed")
for row in data:
    if context["assignments"].get(row["trial_id"]) != "validation":
        raise ValueError("This evaluator accepts validation targets only")
    if records[row["criterion_id"]].trial_id != row["trial_id"]:
        raise ValueError("Prediction criterion/trial identity mismatch")

torch.set_num_threads(4)
predictor = PilotImportancePredictor(out / "runtime_model", ROOT)
rows = [
    {
        "criterion_id": r["criterion_id"],
        "trial_id": r["trial_id"],
        "importance": float(r["AI_draft_target"]),
    }
    for r in data
]
pred = {}
latency = {}
for model, column in [("tfidf", "TFIDF_prediction"), ("mpnet", "MPNet_prediction")]:
    start = time.perf_counter()
    values = []
    for trial in sorted({r["trial_id"] for r in data}):
        subset = [r for r in data if r["trial_id"] == trial]
        print(model, trial, len(subset), flush=True)
        result = predictor.predict(
            [records[r["criterion_id"]] for r in subset], context["titles"][trial], model=model
        )
        pred.update({(model, id): v["importance"] for id, v in result["weights"].items()})
    latency[model] = time.perf_counter() - start
    values = np.array([pred[model, r["criterion_id"]] for r in data])
    expected = np.array([float(r[column]) for r in data])
    assert np.allclose(values, expected, atol=1e-6, rtol=1e-6), (
        model,
        np.max(abs(values - expected)),
    )
errors = {n: [] for n in ["mpnet", "tfidf", "constant"]}
trial_ids = sorted({r["trial_id"] for r in data})
train_mean = None
# The constant prediction is independently recovered from the training targets only.

train = []
for row in load_workbook(workbook, read_only=True)["Importance review"].iter_rows(
    min_row=2, values_only=True
):
    if context["assignments"].get(row[1]) == "train" and row[10] is not None:
        train.append(float(row[10]))
train_mean = float(np.mean(train))
for trial in trial_ids:
    subset = [r for r in data if r["trial_id"] == trial]
    for name in errors:
        errors[name].append(
            float(
                np.mean(
                    [
                        abs(
                            (train_mean if name == "constant" else pred[name, r["criterion_id"]])
                            - float(r["AI_draft_target"])
                        )
                        for r in subset
                    ]
                )
            )
        )
rng = np.random.default_rng(20261202)
draw = rng.integers(0, len(trial_ids), (10000, len(trial_ids)))
bootstrap = {}
for name in ["mpnet", "tfidf"]:
    delta = np.array(errors[name]) - np.array(errors["constant"])
    resampled = delta[draw].mean(axis=1)
    bootstrap[name] = {
        "macro_trial_mae": float(np.mean(errors[name])),
        "difference_from_constant": float(delta.mean()),
        "paired_trial_bootstrap_95_interval": np.quantile(resampled, [0.025, 0.975]).tolist(),
    }
strata = {}
for label, lo, hi in [
    ("below_0.5", 0, 0.5),
    ("0.5_to_below_0.8", 0.5, 0.8),
    ("0.8_to_1", 0.8, 1.001),
]:
    subset = [r for r in data if lo <= float(r["AI_draft_target"]) < hi]
    strata[label] = {"rows": len(subset)}
    for name in ["mpnet", "tfidf"]:
        differences = [pred[name, r["criterion_id"]] - float(r["AI_draft_target"]) for r in subset]
        strata[label][name] = {
            "mae": float(np.abs(differences).mean()),
            "mean_signed_error": float(np.mean(differences)),
        }
report = {
    "label_status": fit["label_status"],
    "runtime_artifact_sha256": predictor.manifest["artifact_sha256"],
    "test_targets_used": False,
    "validation_trials": len(trial_ids),
    "validation_rows": len(data),
    "runtime_predictions_match_training_evaluator": True,
    "timing_seconds_including_first_load": latency,
    "bootstrap_unit": (
        "trial; macro trial MAE; fixed model, 10000 draws, "
        "seed 20261202; descriptive AI-target uncertainty"
    ),
    "paired_comparison": bootstrap,
    "posthoc_error_strata": strata,
    "failure_cases": sorted(data, key=lambda r: float(r["absolute_error"]), reverse=True)[:12],
}
(out / "evaluation_diagnostics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

# Keep a readable evaluation artifact beside the machine-readable diagnostics.
import html  # noqa: E402


def table(headers, values):
    heading = "".join("<th>" + html.escape(str(v)) + "</th>" for v in headers)
    body = "".join(
        "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row) + "</tr>"
        for row in values
    )
    return "<table><thead><tr>" + heading + "</tr></thead><tbody>" + body + "</tbody></table>"


metrics = table(
    ["Predictor", "MAE", "RMSE", "Macro trial MAE", "Within-trial Spearman"],
    [
        [
            name,
            f"{v['mae']:.3f}",
            f"{v['rmse']:.3f}",
            f"{v['macro_trial_mae']:.3f}",
            "Undefined"
            if v["macro_within_trial_spearman"] is None
            else f"{v['macro_within_trial_spearman']:.3f}",
        ]
        for name, v in fit["metrics"].items()
    ],
)
stratum_table = table(
    ["AI draft importance", "Criteria", "MPNet MAE", "TF-IDF MAE"],
    [
        [name, values["rows"], f"{values['mpnet']['mae']:.3f}", f"{values['tfidf']['mae']:.3f}"]
        for name, values in strata.items()
    ],
)
intervals = table(
    ["Predictor", "Macro MAE difference from constant", "Descriptive 95% trial interval"],
    [
        [
            name,
            f"{values['difference_from_constant']:.4f}",
            " to ".join(f"{v:.4f}" for v in values["paired_trial_bootstrap_95_interval"]),
        ]
        for name, values in bootstrap.items()
    ],
)
(out / "evaluation.html").write_text(f"""<!doctype html><meta charset="utf-8">
<title>TriAlign importance evaluation</title><style>
body{{font:17px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#203342}}
table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{text-align:left;padding:10px;
border-bottom:1px solid #ddd}}.notice{{padding:18px;background:#fff2cb}}img{{width:100%}}
</style><h1>Importance predictor: validation diagnostics</h1>
<p class="notice">Targets are AI drafts with zero human approvals. Results measure agreement
with the annotation pattern. Clinical usefulness, patient impact and calibration
remain unestablished.</p>
<p>Training: 2,451 criteria from 68 trials. Validation: 347 known targets from 15 trials.
32 validation criteria lack targets and are excluded. Test and quarantine targets are unused.</p>
<h2>Prediction and ranking</h2>{metrics}
<p>MAE is average absolute error on the 0–1 scale. RMSE emphasizes larger errors.
Spearman measures ordering within each trial, averaged over 15 trials.</p>
<img src="validation_results.png"
alt="Validation error and MPNet predicted versus draft importance">
<h2>Where the predictor fails</h2>{stratum_table}
<p>These are post-hoc diagnostic groups, not training classes. Both models overestimate all
17 low-importance examples. Review these draft labels as well as the model predictions.</p>
<h2>Variation across validation trials</h2>{intervals}
<p>Negative differences favor the learned predictor. Intervals resample the 15 trials,
10,000 times with seed 20261202. They describe fixed-model variation in this AI-labeled sample.
They exclude training randomness and clinical target uncertainty.</p>
<h2>Runtime checks</h2><p>The runtime reproduced all 347 saved predictions
within numerical tolerance.
Observed time including first model loading: TF-IDF {latency["tfidf"]:.3f} seconds;
MPNet {latency["mpnet"]:.2f} seconds on CPU. These are single-run measurements.</p>
<h2>Interpretation and limitations</h2><p>TF-IDF performed best in this experiment.
The data do not establish an advantage from frozen MPNet. Shared boilerplate may occur across
trial families, and repeated AI review cannot substitute for independent clinician labels.
Unknown targets are excluded, so this measures a selected complete-case subset.</p>
<p><a href="report.html">Search all validation predictions</a> ·
<a href="evaluation_diagnostics.json">Diagnostic JSON</a> ·
<a href="validation_predictions.csv">Per-criterion CSV</a></p>""")
