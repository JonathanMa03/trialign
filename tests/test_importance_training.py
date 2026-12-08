"""Importance targets, split isolation and resumable continuous-regression execution."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from trialign.data import importance_labels as labels
from trialign.data.importance_review import SCHEMA, atomic_json, digest
from trialign.data.partitions import sha
from trialign.evaluation.harness import fixture


@pytest.fixture
def importance_release(tmp_path, monkeypatch):
    records, rows, assignments = [], {s: [] for s in ("train", "validation", "test")}, {}
    for split, count in (("train", 7), ("validation", 3), ("test", 2), ("quarantine", 1)):
        trial = "constructed-" + split
        assignments[trial] = split
        for i in range(count):
            r = fixture("importance", f"{split}-{i}", {"source": f"Age at least {18 + i} years"})
            r = r.model_copy(update={"trial_id": trial, "criterion_id": f"{split}-{i}"})
            records.append(r)
            if split != "quarantine":
                rows[split].append(
                    {
                        "criterion_id": r.criterion_id,
                        "trial_id": trial,
                        "importance": 0.2 + 0.1 * i,
                        "reviewer": "Fixture reviewer",
                        "decision": "Correct",
                        "source_fingerprint": digest(r.model_dump(mode="json")),
                        "rubric_version": "criterion-importance-1",
                        "split": split,
                    }
                )
    context = {
        "records": records,
        "assignments": assignments,
        "titles": {t: "Constructed trial" for t in assignments},
        "fingerprints": {r.criterion_id: digest(r.model_dump(mode="json")) for r in records},
        "provenance": {
            "corpus_sha256": "fixture-corpus",
            "partitions_sha256": "fixture-partitions",
        },
    }
    monkeypatch.setattr(labels, "load_context", lambda root: deepcopy(context))
    release = tmp_path / "labels"
    release.mkdir()
    for split, data in rows.items():
        (release / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    manifest = {
        "schema_version": SCHEMA,
        "status": "human_reviewed_research_release",
        "target": "criterion_importance_continuous",
        "inputs": context["provenance"],
        "counts": {s: len(v) for s, v in rows.items()},
        "files": {f"{s}.jsonl": sha(release / f"{s}.jsonl") for s in rows},
    }
    atomic_json(release / "manifest.json", manifest)
    return release, context, manifest


@pytest.mark.parametrize(
    "mutation", ["wrong_task", "checksum", "source", "split", "nan", "unreviewed"]
)
def test_importance_loader_rejects_unsafe_targets(importance_release, tmp_path, mutation):
    release, context, manifest = importance_release
    path = release / "train.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "wrong_task":
        manifest["target"] = "relationship"
    if mutation == "source":
        rows[0]["source_fingerprint"] = "changed"
    if mutation == "split":
        rows[0]["trial_id"] = "constructed-quarantine"
    if mutation == "nan":
        rows[0]["importance"] = float("nan")
    if mutation == "unreviewed":
        rows[0]["decision"] = None
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if mutation != "checksum":
        manifest["files"]["train.jsonl"] = sha(path)
    else:
        path.write_text(path.read_text() + "\n")
    atomic_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError):
        labels.load_importance_split(tmp_path, release, "train")


def test_regression_metrics_do_not_invent_rank_agreement_for_constant_targets():
    pytest.importorskip("torch")
    from trialign.importance_training import metric_report

    rows = [{"trial_id": "A", "importance": 0.5}, {"trial_id": "A", "importance": 0.5}]
    report = metric_report(rows, [0.5, 0.5], 0.5)
    assert report["mae"] == report["rmse"] == 0
    assert report["macro_within_trial_spearman"] is None
    assert report["baselines"]["training_mean"]["mae"] == 0


def test_importance_input_uses_context_without_annotation_leakage(importance_release):
    pytest.importorskip("torch")
    from trialign.models.importance import importance_text

    _, context, _ = importance_release
    record = context["records"][0].model_copy(
        update={
            "reviewer_id": "SECRET_REVIEWER",
            "label": "SECRET_LABEL",
            "governing_context": "At screening",
            "retrieved_context": "Selected protocol context",
        }
    )
    text = importance_text(record, "Constructed trial")
    assert "At screening" in text and "Selected protocol context" in text
    assert "SECRET" not in text and record.criterion_id not in text and record.trial_id not in text


def test_importance_training_seals_test_and_exports_prediction_artifact(
    importance_release, tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    import trialign.importance_training as training
    from trialign.models.importance import ImportanceTrainingConfig, TrainedImportanceModel

    release, context, _ = importance_release
    monkeypatch.setattr(training, "load_context", lambda root: deepcopy(context))
    original_text, original_bytes = Path.read_text, Path.read_bytes

    def sealed_text(path, *args, **kwargs):
        if path == release / "test.jsonl":
            raise AssertionError("Training opened test labels")
        return original_text(path, *args, **kwargs)

    def sealed_bytes(path, *args, **kwargs):
        if path == release / "test.jsonl":
            raise AssertionError("Training hashed test labels")
        return original_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", sealed_text)
    monkeypatch.setattr(Path, "read_bytes", sealed_bytes)
    config = ImportanceTrainingConfig(epochs=2, batch_size=3, max_seq_length=64, hidden_size=8)
    output = tmp_path / "run/model"
    report = training.train_importance(tmp_path, release, output, config, synthetic=True)
    assert report["test_labels_opened"] is False and not report["clinical_validation_claimed"]
    fit = json.loads((output.parent / "fit.json").read_text())
    assert fit["train"]["rows"] == 7 and fit["validation"]["rows"] == 3
    assert "test" not in fit
    with pytest.raises(ValueError, match="Synthetic"):
        TrainedImportanceModel(output)
    predictor = TrainedImportanceModel(output, allow_synthetic=True)
    values = predictor.predict_texts(["Age at least 18 years", "A different criterion"])
    assert len(values) == 2 and all(0 <= v <= 1 for v in values)
    progress = json.loads((tmp_path / "run/model.training/progress.json").read_text())
    assert progress["status"] == "completed" and progress["phase"] == "model and fit report saved"
    assert torch.isfinite(next(predictor.model.parameters())).all()
    # Restore test access only after fitting, then exercise the explicit lock boundary.
    monkeypatch.setattr(Path, "read_text", original_text)
    monkeypatch.setattr(Path, "read_bytes", original_bytes)
    lock = tmp_path / "test-lock.json"
    training.lock_importance_evaluation(output, release, lock)
    evaluated = training.evaluate_importance(
        tmp_path, output, release, split="test", test_lock=lock, allow_synthetic=True
    )
    assert evaluated["rows"] == 2 and evaluated["split"] == "test"
    broken = json.loads(lock.read_text())
    broken["release_sha256"] = "changed"
    atomic_json(lock, broken)
    with pytest.raises(ValueError, match="does not match"):
        training.evaluate_importance(
            tmp_path, output, release, split="test", test_lock=lock, allow_synthetic=True
        )


def test_importance_pause_resume_preserves_optimizer_and_rng(
    importance_release, tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    import trialign.importance_training as training
    from trialign.models.importance import ImportanceTrainingConfig
    from trialign.training_control import TrainingRun, request_pause, training_directory

    release, context, _ = importance_release
    monkeypatch.setattr(training, "load_context", lambda root: deepcopy(context))
    config = ImportanceTrainingConfig(
        epochs=3,
        batch_size=2,
        gradient_accumulation=2,
        max_seq_length=64,
        hidden_size=8,
        dropout=0.25,
    )
    full, paused = tmp_path / "full/model", tmp_path / "paused/model"
    expected = training.train_importance(tmp_path, release, full, config, synthetic=True)
    original = TrainingRun.progress
    requested = []

    def pause(run, **fields):
        original(run, **fields)
        if fields.get("phase") == "training" and fields.get("batch") == 1 and not requested:
            requested.append(True)
            request_pause(paused)

    with monkeypatch.context() as patch:
        patch.setattr(TrainingRun, "progress", pause)
        result = training.train_importance(tmp_path, release, paused, config, synthetic=True)
    assert result["status"] == "paused" and not paused.exists()
    state = torch.load(training_directory(paused) / "checkpoint.pt", weights_only=True)
    assert state["next_batch"] == 2 and state["completed_updates"] == 1
    with pytest.raises(ValueError, match="identical"):
        training.train_importance(
            tmp_path,
            release,
            paused,
            config.model_copy(update={"dropout": 0.2}),
            synthetic=True,
            resume=True,
        )
    actual = training.train_importance(
        tmp_path, release, paused, config, synthetic=True, resume=True
    )
    assert expected["history"] == actual["history"]
    a, b = (load_file(str(p / "model.safetensors")) for p in (full, paused))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_importance_requires_validation_and_test_lock(importance_release, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import trialign.importance_training as training
    from trialign.models.importance import ImportanceTrainingConfig

    release, context, manifest = importance_release
    monkeypatch.setattr(training, "load_context", lambda root: deepcopy(context))
    (release / "validation.jsonl").write_text("")
    manifest["files"]["validation.jsonl"] = sha(release / "validation.jsonl")
    manifest["counts"]["validation"] = 0
    atomic_json(release / "manifest.json", manifest)
    with pytest.raises(ValueError, match="AND validation"):
        training.train_importance(
            tmp_path, release, tmp_path / "model", ImportanceTrainingConfig(), synthetic=True
        )
    with pytest.raises(ValueError, match="test-lock"):
        training.evaluate_importance(tmp_path, tmp_path / "missing", release, split="test")


def test_importance_cli_dry_run_does_not_create_release(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from trialign.cli import app

    ready = {"training_ready": False, "pending": 3537, "blockers": ["No reviewed training targets"]}
    monkeypatch.setattr(labels, "training_readiness", lambda *a, **k: ready)
    output = tmp_path / "run/model"
    result = CliRunner().invoke(app, ["importance-train", str(output), "--check-only"])
    assert result.exit_code == 1 and "No reviewed training targets" in result.output
    assert not output.parent.exists()
