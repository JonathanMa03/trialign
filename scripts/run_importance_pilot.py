"""Isolated AI-target experiment. Never approves labels or enables a production model."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def enhance_report(output):
    """Make saved validation predictions explorable without a server or provider."""
    output = Path(output)
    with (output / "validation_predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    payload = json.dumps(rows).replace("<", "\\u003c")
    explorer = """<h2>Explore validation predictions</h2>
<p>Search a trial or criterion. The table starts with the largest disagreements
against AI drafts. These are review priorities, not confirmed model failures.</p>
<label>Search <input id="search" placeholder="Trial ID or criterion text"></label>
<label>Prediction model <select id="model"><option value="MPNet_prediction">MPNet + ridge</option>
<option value="TFIDF_prediction">TF–IDF + ridge</option></select></label>
<p id="count"></p><table><thead><tr><th>Trial</th><th>Criterion</th>
<th>AI draft</th><th>Prediction</th><th>Absolute error</th></tr></thead>
<tbody id="predictions"></tbody></table><script>
const rows=PAYLOAD;
function update(){
 const query=document.getElementById('search').value.toLowerCase();
 const model=document.getElementById('model').value;
 const selected=rows.filter(r=>
  (r.trial_id+' '+r.title+' '+r.criterion).toLowerCase().includes(query));
 selected.sort((a,b)=>Math.abs(+b[model]-+b.AI_draft_target)-Math.abs(+a[model]-+a.AI_draft_target));
 const body=document.getElementById('predictions');body.replaceChildren();
 for(const row of selected){const tr=document.createElement('tr');
  const values=[row.trial_id,row.criterion,(+row.AI_draft_target).toFixed(2),
   (+row[model]).toFixed(2),Math.abs(+row[model]-+row.AI_draft_target).toFixed(2)];
  for(const value of values){const td=document.createElement('td');
   td.textContent=value;tr.append(td);}
  tr.title=row.title;body.append(tr);
 }
 document.getElementById('count').textContent=selected.length+' of '+rows.length+' criteria shown';
}
document.getElementById('search').addEventListener('input',update);
document.getElementById('model').addEventListener('change',update);update();
</script>""".replace("PAYLOAD", payload)
    path = output / "report.html"
    content = path.read_text()
    start = content.index("<h2>Largest disagreements for review</h2>")
    end = content.index("<h2>What this establishes</h2>", start)
    path.write_text(content[:start] + explorer + content[end:])


def render_saved(output):
    """Regenerate plots and explorer from saved predictions without training again."""
    import numpy as np

    args = argparse.Namespace(output=Path(output))
    report = json.loads((args.output / "fit.json").read_text())
    args.alpha = report["alpha_fixed_before_run"]
    reports = report["metrics"]
    groups = {s: [None] * c["criteria"] for s, c in report["counts"].items()}
    with (args.output / "validation_predictions.csv").open(newline="") as f:
        detailed = list(csv.DictReader(f))
    for row in detailed:
        for key in ("AI_draft_target", "MPNet_prediction", "TFIDF_prediction", "absolute_error"):
            row[key] = float(row[key])
    groups["validation"] = [{"importance": r["AI_draft_target"]} for r in detailed]
    predictions = {"MPNet + ridge": np.array([r["MPNet_prediction"] for r in detailed])}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax[0].bar(
        list(reports), [r["mae"] for r in reports.values()], color=["#89949f", "#d48a3a", "#287dad"]
    )
    ax[0].set(
        ylabel="Mean absolute error against AI draft",
        title="Validation agreement (lower is better)",
    )
    truth = [r["importance"] for r in groups["validation"]]
    ax[1].scatter(truth, predictions["MPNet + ridge"], alpha=0.45, s=18)
    ax[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax[1].set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="AI draft importance",
        ylabel="Predicted importance",
        title="Frozen MPNet + learned regression head",
    )
    fig.suptitle("Exploratory AI-target pilot — clinical validation pending")
    fig.savefig(args.output / "validation_results.png", dpi=180)
    plt.close(fig)
    metric_rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{r['mae']:.3f}</td><td>{r['rmse']:.3f}</td><td>{r['macro_within_trial_spearman'] if r['macro_within_trial_spearman'] is not None else 'undefined'}</td></tr>"  # noqa: E501
        for n, r in reports.items()
    )
    examples = "".join(
        f"<tr><td>{html.escape(r['trial_id'])}</td><td>{html.escape(r['criterion'])}</td><td>{r['AI_draft_target']:.2f}</td><td>{r['MPNet_prediction']:.2f}</td><td>{r['absolute_error']:.2f}</td></tr>"  # noqa: E501
        for r in sorted(detailed, key=lambda r: r["absolute_error"], reverse=True)[:20]
    )
    (args.output / "report.html").write_text(
        f"""<!doctype html><meta charset="utf-8"><title>TriAlign importance pilot</title><style>body{{font:17px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#203342}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}img{{width:100%}}.notice{{background:#fff2cb;padding:18px}}</style><h1>TriAlign: learning criterion importance</h1><p class="notice">Exploratory pilot using AI draft targets. No human approvals. These scores measure agreement with AI annotations, not clinical accuracy. Test and quarantine targets were excluded.</p><p>Frozen MPNet encoder with a learned ridge regression head. Training: {len(groups["train"])} criteria; validation: {len(groups["validation"])}. Separate trials follow the existing family partitions. Alpha={args.alpha:g} fixed before evaluation. No label/rationale fields enter model text.</p><img src="validation_results.png"><h2>Validation results</h2><p>MAE: average absolute error on the 0–1 importance scale. RMSE penalizes large errors. Spearman measures agreement in criterion ordering within each trial, averaged over trials with defined rankings.</p><table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>Within-trial Spearman</th></tr>{metric_rows}</table><h2>Largest disagreements for review</h2><p>Errors below compare predictions to AI drafts, which may themselves be wrong.</p><table><tr><th>Trial</th><th>Criterion</th><th>Draft</th><th>Prediction</th><th>Error</th></tr>{examples}</table><h2>What this establishes</h2><p>A reproducible working importance-learning and diagnostic pipeline. Next: human-reviewed validation targets, comparison of model choices, and clinical assessment of score contributions. This pilot artifact is isolated from the production trainer and UI.</p>"""  # noqa: E501
    )
    enhance_report(args.output)
    path = args.output / "report.html"
    warning = (
        "<h2>Current limitations</h2><p>The 384-token input limit truncated "
        f"{report['truncated_inputs']['train']} training inputs and "
        f"{report['truncated_inputs']['validation']} validation inputs. "
        "Criteria are serialized first, but later context may be missing. "
        "Predictions cluster near the training average and can miss low-importance "
        "criteria. These results do not show a neural advantage or clinical validity.</p>"
    )
    path.write_text(
        path.read_text().replace(
            "<h2>What this establishes</h2>", warning + "<h2>What this establishes</h2>"
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-ai-drafts", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not math.isfinite(args.alpha) or args.alpha <= 0 or args.batch_size < 1:
        parser.error("alpha and batch size must be positive")
    if args.report_only:
        render_saved(args.output)
        return
    if not args.allow_ai_drafts:
        parser.error("Training requires explicit --allow-ai-drafts")
    if args.output.exists():
        parser.error("Use a new output directory; existing experiments are preserved")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import joblib
    import numpy as np
    import torch
    from openpyxl import load_workbook
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    from trialign.data.importance_review import load_context
    from trialign.data.partitions import sha
    from trialign.importance_training import metric_report
    from trialign.models.importance import importance_text
    from trialign.models.runtime import BASELINES

    started = time.perf_counter()
    context = load_context(ROOT)
    records = {r.criterion_id: r for r in context["records"]}
    workbook = ROOT / "data/current/reviews/criterion_importance_review.xlsx"
    workbook_hash = sha(workbook)
    groups = {"train": [], "validation": []}
    seen = set()
    skipped = {s: 0 for s in groups}
    wb = load_workbook(workbook, read_only=True, data_only=True)
    for row in wb["Importance review"].iter_rows(min_row=2, values_only=True):
        trial, split = row[1], context["assignments"].get(row[1])
        # Do not read test/quarantine target columns into this experiment.
        if split not in groups:
            continue
        id = row[0]
        if id in seen or id not in records or records[id].trial_id != trial:
            raise ValueError("Duplicate or inconsistent criterion identity")
        seen.add(id)
        if row[17] != split or row[19] != context["fingerprints"][id]:
            raise ValueError("Source fingerprint or split differs from frozen context")
        score = row[10]
        if score is None:
            skipped[split] += 1
            continue
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Invalid draft importance")
        groups[split].append({"criterion_id": id, "trial_id": trial, "importance": float(score)})
    wb.close()
    if sha(workbook) != workbook_hash:
        raise ValueError("Workbook changed during input loading; rerun from a saved version")
    if not all(groups.values()):
        raise ValueError("Both training and validation need usable draft targets")
    assert not (
        {r["trial_id"] for r in groups["train"]} & {r["trial_id"] for r in groups["validation"]}
    )
    args.output.mkdir(parents=True)

    def log(message):
        line = f"{time.perf_counter() - started:.1f}s | {message}"
        print(line, flush=True)
        with (args.output / "progress.log").open("a") as f:
            f.write(line + "\n")

    log(
        f"AI-target pilot: {len(groups['train'])} train, "
        f"{len(groups['validation'])} validation; no test targets"
    )
    texts = {
        s: [
            importance_text(records[r["criterion_id"]], context["titles"].get(r["trial_id"], ""))
            for r in rows
        ]
        for s, rows in groups.items()
    }
    y = np.array([r["importance"] for r in groups["train"]])
    mean = float(y.mean())
    lexical = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    x = lexical.fit_transform(texts["train"])
    lexical_head = Ridge(alpha=args.alpha, solver="lsqr").fit(x, y)
    predictions = {
        "Training mean": np.full(len(groups["validation"]), mean),
        "TF-IDF + ridge": np.clip(
            lexical_head.predict(lexical.transform(texts["validation"])), 0, 1
        ),
    }
    log("Lexical predictor fitted; loading pinned MPNet from local cache")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    name, revision = BASELINES["mpnet"]
    encoder = SentenceTransformer(
        name,
        revision=revision,
        device="cpu",
        local_files_only=True,
        cache_folder=str(ROOT / "artifacts/model_cache/huggingface/hub"),
    )
    encoder.max_seq_length = 384
    vectors = {}
    truncation = {}
    for split, strings in texts.items():
        truncation[split] = sum(
            len(encoder.tokenizer(t, truncation=False, verbose=False)["input_ids"]) > 384
            for t in strings
        )
        batches = []
        for start in range(0, len(strings), args.batch_size):
            batches.append(
                encoder.encode(
                    strings[start : start + args.batch_size],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )
            log(
                f"MPNet {split}: "
                f"{min(start + args.batch_size, len(strings))}/{len(strings)} encoded"
            )
        vectors[split] = np.concatenate(batches)
    head = Ridge(alpha=args.alpha).fit(vectors["train"], y)
    predictions["MPNet + ridge"] = np.clip(head.predict(vectors["validation"]), 0, 1)
    reports = {
        name: metric_report(groups["validation"], pred, mean) for name, pred in predictions.items()
    }
    report = {
        "schema": "importance-ai-target-pilot-1",
        "label_status": "AI drafts, zero human approvals; not clinical ground truth",
        "claim": (
            "Generalization of AI annotation patterns to family-separated validation trials; "
            "encoder frozen, only regression heads trained"
        ),
        "test_targets_used": False,
        "quarantine_targets_used": False,
        "production_model_enabled": False,
        "source_workbook_sha256": workbook_hash,
        "provenance": context["provenance"],
        "base_model": name,
        "revision": revision,
        "alpha_fixed_before_run": args.alpha,
        "clip_predictions": [0, 1],
        "token_limit": 384,
        "truncated_inputs": truncation,
        "skipped_unknown": skipped,
        "counts": {
            s: {"criteria": len(rows), "trials": len({r["trial_id"] for r in rows})}
            for s, rows in groups.items()
        },
        "metrics": reports,
        "runtime_seconds": time.perf_counter() - started,
    }
    joblib.dump(
        {
            "pilot_only": True,
            "head": head,
            "lexical_vectorizer": lexical,
            "lexical_head": lexical_head,
            "base_model": name,
            "revision": revision,
            "serializer": "importance-context-1",
        },
        args.output / "pilot_heads.joblib",
    )
    (args.output / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    detailed = []
    with (args.output / "validation_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "criterion_id",
                "trial_id",
                "title",
                "criterion",
                "AI_draft_target",
                "MPNet_prediction",
                "TFIDF_prediction",
                "absolute_error",
            ],
        )
        writer.writeheader()
        for i, row in enumerate(groups["validation"]):
            item = {
                "criterion_id": row["criterion_id"],
                "trial_id": row["trial_id"],
                "title": context["titles"].get(row["trial_id"], ""),
                "criterion": records[row["criterion_id"]].source,
                "AI_draft_target": row["importance"],
                "MPNet_prediction": float(predictions["MPNet + ridge"][i]),
                "TFIDF_prediction": float(predictions["TF-IDF + ridge"][i]),
                "absolute_error": abs(row["importance"] - float(predictions["MPNet + ridge"][i])),
            }
            detailed.append(item)
            writer.writerow(item)
    from trialign.models.pilot_importance import export_runtime_pilot

    export_runtime_pilot(args.output)
    render_saved(args.output)
    log(
        "COMPLETED: fit.json, report.html, validation_results.png, "
        "validation_predictions.csv and pilot_heads.joblib saved"
    )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
