"""Explicit AI-draft experiment on the preserved pilot cohort, never a human release."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

from trialign.data.importance_review import atomic_json, load_context  # noqa: E402
from trialign.data.partitions import sha  # noqa: E402
from trialign.importance_training import _fit, fit_report_path  # noqa: E402
from trialign.models.importance import ImportanceTrainingConfig  # noqa: E402
from trialign.training_control import TrainingRun  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source-pilot",
        type=Path,
        default=ROOT / "docs/logging/importance_ai_pilot_2026-12-02",
    )
    parser.add_argument(
        "--training-config", type=Path, default=ROOT / "configs/importance_mpnet_finetune.yaml"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = ImportanceTrainingConfig.model_validate(
        yaml.safe_load(args.training_config.read_text())
    )
    if config.base_model != "mpnet" or config.freeze_encoder or config.truncation_policy != "chunk":
        raise ValueError("This experiment requires unfrozen MPNet with all-token chunking.")
    previous = json.loads((args.source_pilot / "fit.json").read_text())
    workbook = args.source_pilot / "training_workbook_snapshot.xlsx"
    if sha(workbook) != previous["source_workbook_sha256"]:
        raise ValueError("The original pilot workbook checksum does not match.")
    context = load_context(ROOT)
    if context["provenance"] != previous["provenance"]:
        raise ValueError("Pilot source corpus/context/partitions changed.")
    groups = {"train": [], "validation": []}
    sheet = load_workbook(workbook, read_only=True)["Importance review"]
    for row in sheet.iter_rows(min_row=2, values_only=True):
        identifier, trial = row[:2]
        split = context["assignments"].get(trial)
        if split not in groups:
            continue
        value = row[10]
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError("Invalid draft target in the preserved cohort.")
        groups[split].append({"criterion_id": identifier, "trial_id": trial, "importance": value})
    counts = {s: len(rows) for s, rows in groups.items()}
    if counts != {s: previous["counts"][s]["criteria"] for s in groups}:
        raise ValueError("Experimental cohort differs from the original pilot.")
    expected_validation = {r["criterion_id"] for r in groups["validation"]}
    import csv

    original_validation = {
        r["criterion_id"]
        for r in csv.DictReader((args.source_pilot / "validation_predictions.csv").open())
    }
    if expected_validation != original_validation:
        raise ValueError("Validation identities differ from the original pilot.")
    print(
        json.dumps(
            {
                "label_status": previous["label_status"],
                "counts": counts,
                "encoder_fine_tuning": True,
                "test_targets_used": False,
                "config": config.model_dump(),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.check_only:
        return
    if args.output.exists() or fit_report_path(args.output).exists():
        raise ValueError("Output already exists; choose a new experiment directory.")
    release = args.output.parent / "draft_labels"
    manifest = {
        "schema_version": "importance-draft-experiment-1",
        "label_provenance": "ai_draft_experiment",
        "label_status": previous["label_status"],
        "inputs": context["provenance"],
        "source_workbook_sha256": previous["source_workbook_sha256"],
        "counts": counts,
        "test_targets_used": False,
    }
    if not args.resume:
        release.mkdir(parents=True, exist_ok=False)
        for split, rows in groups.items():
            (release / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["files"] = {f"{s}.jsonl": sha(release / f"{s}.jsonl") for s in groups}
        atomic_json(release / "manifest.json", manifest)
    else:
        manifest = json.loads((release / "manifest.json").read_text())
        if manifest["source_workbook_sha256"] != previous["source_workbook_sha256"]:
            raise ValueError("Resume source workbook changed.")
        for name, expected in manifest["files"].items():
            if sha(release / name) != expected:
                raise ValueError("Draft label snapshot changed.")
    torch.set_num_threads(4)
    with TrainingRun(args.output, resume=args.resume, checkpoint_every_updates=10) as run:
        result = _fit(
            ROOT,
            release,
            args.output,
            config,
            context,
            groups["train"],
            groups["validation"],
            manifest,
            run,
            False,
        )
        run.progress(
            status=result["status"],
            phase="checkpoint saved"
            if result["status"] == "paused"
            else "experimental model and fit report saved",
            output=str(args.output),
        )


if __name__ == "__main__":
    main()
