"""Human-approved continuous importance training, with sealed test labels."""

from __future__ import annotations

import importlib.metadata
import json
import math
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from trialign.data.importance_labels import load_importance_split
from trialign.data.importance_review import atomic_json, load_context
from trialign.data.partitions import sha
from trialign.data.paths import data_path
from trialign.models.importance import (
    SCHEMA,
    SERIALIZER,
    ImportanceModel,
    TrainedImportanceModel,
    importance_text,
    read_importance_manifest,
)
from trialign.models.joint import device_name
from trialign.models.runtime import BASELINES
from trialign.training_control import TrainingRun, training_directory


def fit_report_path(output):
    output = Path(output)
    return output.parent / ("fit.json" if output.name == "model" else output.name + ".fit.json")


def metric_report(rows, predicted, training_mean):
    """Error and within-trial rank agreement; equal weights and train mean are controls."""
    from scipy.stats import spearmanr

    truth = np.asarray([r["importance"] for r in rows], dtype=float)
    values = np.asarray(predicted, dtype=float)
    if values.shape != truth.shape or not len(truth) or not np.isfinite(values).all():
        raise ValueError("Importance metrics need nonempty, finite, aligned predictions.")

    def errors(estimate):
        residual = truth - estimate
        return {"mae": float(np.abs(residual).mean()), "rmse": float(np.sqrt((residual**2).mean()))}

    by_trial = defaultdict(list)
    for i, row in enumerate(rows):
        by_trial[row["trial_id"]].append(i)
    ranks = []
    for ids in by_trial.values():
        a, b = truth[ids], values[ids]
        if len(ids) >= 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
            ranks.append(float(spearmanr(a, b).statistic))
    return {
        "rows": len(rows),
        "trials": len(by_trial),
        **errors(values),
        "macro_trial_mae": float(
            np.mean([np.abs(truth[ids] - values[ids]).mean() for ids in by_trial.values()])
        ),
        "macro_within_trial_spearman": float(np.mean(ranks)) if ranks else None,
        "trials_with_defined_spearman": len(ranks),
        "baselines": {"equal_importance_1": errors(1.0), "training_mean": errors(training_mean)},
    }


def _texts(rows, context):
    records = {r.criterion_id: r for r in context["records"]}
    return [
        importance_text(records[r["criterion_id"]], context["titles"].get(r["trial_id"], ""))
        for r in rows
    ]


def _predict(model, texts, size, progress, phase):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(texts), size):
            values.extend(model(texts[start : start + size]).cpu().tolist())
            progress(phase=phase, batch=start // size + 1, batches=math.ceil(len(texts) / size))
    return values


def train_importance(
    root, release, output, config, *, resume=False, checkpoint_every_updates=10, synthetic=False
):
    """No draft opt-in: only reviewed train/validation targets can enter this trainer."""
    output = Path(output)
    release = data_path(root, release)
    if output.exists() or fit_report_path(output).exists():
        raise ValueError("Importance output exists; use a new experiment version.")
    if not resume and training_directory(output).exists():
        raise ValueError("Training workspace exists; use --resume or a new output directory.")
    with TrainingRun(
        output, resume=resume, checkpoint_every_updates=checkpoint_every_updates
    ) as run:
        run.progress(phase="validating reviewed importance labels")
        context = load_context(root)
        train, manifest = load_importance_split(root, release, "train", context=context)
        validation, _ = load_importance_split(root, release, "validation", context=context)
        if not train or not validation:
            raise ValueError(
                "Human-reviewed training AND validation importance labels are required. "
                "Review validation trials too; test and quarantine are never fallback data."
            )
        if {r["trial_id"] for r in train} & {r["trial_id"] for r in validation}:
            raise ValueError("Importance training and validation trials overlap.")
        result = _fit(
            root, release, output, config, context, train, validation, manifest, run, synthetic
        )
        run.progress(
            status=result.get("status", "completed"),
            phase="checkpoint saved"
            if result.get("status") == "paused"
            else "model and fit report saved",
            output=str(output),
        )
        return result


def _fit(root, release, output, config, context, train, validation, manifest, run, synthetic):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(config.deterministic)
    device = device_name(config.device)
    run.progress(phase="loading encoder and continuous importance head")
    model = ImportanceModel(
        config,
        synthetic=synthetic,
        cache_folder=Path(root) / "artifacts/model_cache/huggingface/hub",
    ).to(device)
    texts = {"train": _texts(train, context), "validation": _texts(validation, context)}
    truncation = {"train": 0, "validation": 0}
    input_handling = {}
    if not synthetic:
        run.progress(phase="auditing criterion and local-context token lengths")
        for split, strings in texts.items():
            if config.truncation_policy == "chunk":
                from trialign.models.long_text import window_audit

                input_handling[split] = window_audit(
                    model.encoder.tokenizer,
                    strings,
                    config.max_seq_length,
                    config.chunk_overlap_tokens,
                )
            else:
                truncation[split] = sum(
                    len(model.encoder.tokenizer(t, truncation=False, verbose=False)["input_ids"])
                    > config.max_seq_length
                    for t in strings
                )
        if any(truncation.values()) and config.truncation_policy == "error":
            raise ValueError(f"Importance inputs exceed token limit: {truncation}.")
        run.progress(
            phase="source token audit completed",
            truncated_inputs=truncation,
            input_handling=input_handling,
        )
    groups = [{"params": model.head.parameters(), "lr": config.head_learning_rate}]
    if not config.freeze_encoder:
        groups.append({"params": model.encoder.parameters(), "lr": config.encoder_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    batches_per_epoch = math.ceil(len(train) / config.batch_size)
    updates = math.ceil(batches_per_epoch / config.gradient_accumulation) * config.epochs
    warmup = int(updates * config.warmup_fraction)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(
            (step + 1) / max(1, warmup), max(0, (updates - step) / max(1, updates - warmup))
        ),
    )
    packages = {
        p: importlib.metadata.version(p)
        for p in ("torch", "numpy", "sentence-transformers", "transformers", "safetensors")
    }
    source_hashes = {
        name: sha(Path(__file__).parent / name)
        for name in (
            "importance_training.py",
            "models/importance.py",
            "models/long_text.py",
            "models/joint.py",
            "models/runtime.py",
            "data/importance_labels.py",
            "data/importance_review.py",
            "training_control.py",
        )
    }
    fingerprint = {
        "schema": "importance-checkpoint-1",
        "config": config.model_dump(),
        "release_sha256": sha(release / "manifest.json"),
        "train_sha256": sha(release / "train.jsonl"),
        "validation_sha256": sha(release / "validation.jsonl"),
        "synthetic": synthetic,
        "device": device,
        "packages": packages,
        "code": source_hashes,
    }
    rng = random.Random(config.seed)
    best, stale, best_state, history = float("inf"), 0, None, []
    start_epoch, next_batch, order, completed_updates = 0, 0, None, 0
    loss_sum, loss_count = 0.0, 0

    def checkpoint(epoch, batch, ordering):
        n = np.random.get_state()
        run.save(
            {
                "fingerprint": fingerprint,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "best": best,
                "stale": stale,
                "best_state": best_state,
                "history": history,
                "epoch": epoch,
                "next_batch": batch,
                "order": ordering,
                "completed_updates": completed_updates,
                "loss_sum": loss_sum,
                "loss_count": loss_count,
                "shuffle_rng": rng.getstate(),
                "python_rng": random.getstate(),
                "numpy_rng": [n[0], n[1].tolist(), n[2], n[3], n[4]],
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                "mps_rng": torch.mps.get_rng_state() if device == "mps" else None,
            }
        )

    if run.resume:
        run.progress(phase="restoring importance checkpoint")
        state = run.load()
        if state["fingerprint"] != fingerprint:
            raise ValueError(
                "Resume requires identical labels, configuration, code, device and libraries."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        best, stale, best_state, history = (
            state[k] for k in ("best", "stale", "best_state", "history")
        )
        start_epoch, next_batch, order = (state[k] for k in ("epoch", "next_batch", "order"))
        completed_updates, loss_sum, loss_count = (
            state[k] for k in ("completed_updates", "loss_sum", "loss_count")
        )
        rng.setstate(state["shuffle_rng"])
        random.setstate(state["python_rng"])
        n = state["numpy_rng"]
        np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if device == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
        del state
    else:
        checkpoint(0, 0, None)

    def paused():
        return {"status": "paused", "history": history, "training_directory": str(run.directory)}

    if run.should_pause:
        checkpoint(start_epoch, next_batch, order)
        return paused()
    resumed_updates, started = completed_updates, time.perf_counter()
    for epoch in range(start_epoch, start_epoch if stale >= config.patience else config.epochs):
        if order is None:
            order = list(range(len(train)))
            rng.shuffle(order)
            next_batch, loss_sum, loss_count = 0, 0.0, 0
        batches = [
            order[i : i + config.batch_size] for i in range(0, len(order), config.batch_size)
        ]
        model.train()
        optimizer.zero_grad()
        for i in range(next_batch, len(batches)):
            ids = batches[i]
            targets = torch.tensor([train[j]["importance"] for j in ids], device=device)
            prediction = model([texts["train"][j] for j in ids])
            loss = F.mse_loss(prediction, targets)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite importance loss.")
            group_start = (i // config.gradient_accumulation) * config.gradient_accumulation
            group_rows = sum(
                len(b) for b in batches[group_start : group_start + config.gradient_accumulation]
            )
            (loss * len(ids) / group_rows).backward()
            loss_sum += float(loss.detach()) * len(ids)
            loss_count += len(ids)
            boundary = (i + 1) % config.gradient_accumulation == 0 or i + 1 == len(batches)
            if boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                completed_updates += 1
            measured = completed_updates - resumed_updates
            run.progress(
                phase="training",
                epoch=epoch + 1,
                epochs=config.epochs,
                batch=i + 1,
                batches=len(batches),
                loss=float(loss.detach()),
                optimizer_updates=completed_updates,
                total_optimizer_updates=updates,
                eta_seconds=(time.perf_counter() - started)
                / measured
                * (updates - completed_updates)
                if measured
                else None,
            )
            if boundary and (run.should_pause or completed_updates % run.interval == 0):
                checkpoint(epoch, i + 1, order)
                if run.should_pause:
                    return paused()
        predicted = _predict(
            model, texts["validation"], config.batch_size, run.progress, "validation"
        )
        mse = float(np.mean((np.asarray(predicted) - [r["importance"] for r in validation]) ** 2))
        if not math.isfinite(mse):
            raise ValueError("Non-finite validation importance loss.")
        history.append(
            {"epoch": epoch + 1, "train_mse": loss_sum / loss_count, "validation_mse": mse}
        )
        significant_improvement = mse < best - config.min_delta
        if mse < best:
            best = mse
            best_state = {
                k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()
            }
        stale = 0 if significant_improvement else stale + 1
        run.progress(
            phase="epoch completed",
            epoch=epoch + 1,
            epochs=config.epochs,
            loss=loss_sum / loss_count,
            validation_mse=mse,
        )
        order, next_batch, loss_sum, loss_count = None, 0, 0.0, 0
        checkpoint(epoch + 1, 0, None)
        if run.should_pause:
            return paused()
        if stale >= config.patience:
            break

    model.load_state_dict(best_state)
    training_mean = float(np.mean([r["importance"] for r in train]))
    reports = {}
    for split, rows in (("train", train), ("validation", validation)):
        predictions = _predict(
            model, texts[split], config.batch_size, run.progress, f"{split} fit diagnostics"
        )
        reports[split] = {
            **metric_report(rows, predictions, training_mean),
            "predictions": [
                {
                    "criterion_id": r["criterion_id"],
                    "trial_id": r["trial_id"],
                    "reviewed_importance": r["importance"],
                    "predicted_importance": v,
                }
                for r, v in zip(rows, predictions, strict=True)
            ],
        }
    fit = {
        "target": "criterion_importance_continuous",
        "synthetic": synthetic,
        "selection": "minimum_validation_mse",
        "test_labels_opened": False,
        "clinical_validation_claimed": False,
        "label_provenance": manifest.get("label_provenance", "human_reviewed"),
        "input_handling": input_handling,
        "truncated_inputs": truncation,
        "training_mean": training_mean,
        **reports,
    }
    run.progress(phase="exporting selected importance model and fit report")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "model"
        staged.mkdir()
        if synthetic:
            save_file(
                {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
                str(staged / "model.safetensors"),
            )
        else:
            model.encoder.save_pretrained(
                str(staged / "encoder"), safe_serialization=True, create_model_card=False
            )
            save_file(
                {k: v.cpu().contiguous() for k, v in model.head.state_dict().items()},
                str(staged / "head.safetensors"),
            )
        atomic_json(staged / "fit.json", fit)
        metadata = {
            "schema_version": SCHEMA,
            "serializer": SERIALIZER,
            "synthetic": synthetic,
            "target": "criterion_importance_continuous",
            "label_provenance": "constructed_execution_check"
            if synthetic
            else manifest.get("label_provenance", "human_reviewed"),
            "testing_only": manifest.get("label_provenance") == "ai_draft_experiment",
            "training_config": config.model_dump(),
            "base_revision": None if synthetic else BASELINES[config.base_model][1],
            "release_sha256": sha(release / "manifest.json"),
            "inputs": manifest["inputs"],
            "history": history,
            "selection": "minimum_validation_mse",
            "best_validation_mse": best,
            "training_mean": training_mean,
            "truncated_inputs": truncation,
            "input_handling": input_handling,
            "test_labels_opened": False,
            "clinical_validation_claimed": False,
            "calibrated": False,
            "effective_device": device,
            "runtime_seconds": run.elapsed,
            "packages": packages,
            "code": source_hashes,
            "files": {str(p.relative_to(staged)): sha(p) for p in staged.rglob("*") if p.is_file()},
        }
        atomic_json(staged / "manifest.json", metadata)
        staged.rename(output)
    atomic_json(fit_report_path(output), fit)
    return {"status": "completed", **metadata}


def lock_importance_evaluation(artifact, release, output):
    read_importance_manifest(artifact)
    output = Path(output)
    if output.exists():
        raise ValueError("Importance evaluation lock exists; do not overwrite it.")
    lock = {
        "schema": "importance-evaluation-lock-1",
        "artifact_sha256": sha(Path(artifact) / "manifest.json"),
        "release_sha256": sha(Path(release) / "manifest.json"),
        "evaluator_sha256": sha(Path(__file__)),
    }
    atomic_json(output, lock)
    return lock


def evaluate_importance(
    root,
    artifact,
    release,
    *,
    split="validation",
    test_lock=None,
    progress=None,
    allow_synthetic=False,
):
    release = data_path(root, release)
    if split == "test":
        if not test_lock:
            raise ValueError("Test importance evaluation requires a frozen --test-lock.")
        expected = {
            "schema": "importance-evaluation-lock-1",
            "artifact_sha256": sha(Path(artifact) / "manifest.json"),
            "release_sha256": sha(release / "manifest.json"),
            "evaluator_sha256": sha(Path(__file__)),
        }
        if json.loads(Path(test_lock).read_text()) != expected:
            raise ValueError("Importance test lock does not match the model/release/evaluator.")
    context = load_context(root)
    rows, manifest = load_importance_split(root, release, split, context=context)
    predictor = TrainedImportanceModel(artifact, allow_synthetic=allow_synthetic)
    if predictor.manifest["inputs"] != manifest["inputs"] or predictor.manifest[
        "release_sha256"
    ] != sha(release / "manifest.json"):
        raise ValueError("Importance model and evaluation source context/label release differ.")
    if not rows:
        raise ValueError("No reviewed importance labels in the requested partition.")
    predicted = predictor.predict_texts(_texts(rows, context), progress=progress)
    return {
        "split": split,
        "synthetic": predictor.manifest["synthetic"],
        "clinical_validation_claimed": False,
        "calibrated": False,
        **metric_report(rows, predicted, predictor.manifest["training_mean"]),
        "predictions": [
            {
                "criterion_id": r["criterion_id"],
                "trial_id": r["trial_id"],
                "reviewed_importance": r["importance"],
                "predicted_importance": v,
            }
            for r, v in zip(rows, predicted, strict=True)
        ],
    }
