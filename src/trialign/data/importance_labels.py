"""Read only a requested human-importance split against the frozen source context."""

from __future__ import annotations

import json
import math
from pathlib import Path

from trialign.agents.importance import RUBRIC_VERSION
from trialign.data.importance_review import SCHEMA, inspect_review, load_context, release_review
from trialign.data.partitions import sha
from trialign.data.paths import data_path


def training_readiness(root, directory, workbook, *, allow_partial=False):
    report = inspect_review(root, directory, workbook)
    blockers = list(report["errors"])
    if report["pending"] and not allow_partial:
        blockers.append(
            f"{len(report['pending'])} rows still need a human decision or source context."
        )
    for split in ("train", "validation"):
        if not report["approved_by_split"].get(split):
            blockers.append(f"No human-reviewed {split} importance targets.")
    return {
        "training_ready": not blockers,
        "rows": report["rows"],
        "approved_by_split": report["approved_by_split"],
        "pending": len(report["pending"]),
        "excluded": len(report["excluded"]),
        "blockers": blockers,
    }


def prepare_importance_training(root, directory, workbook, release, *, allow_partial=False):
    """Explicit training intent freezes a new release, never approves workbook drafts."""
    workbook, release = data_path(root, workbook), data_path(root, release)
    ready = training_readiness(root, directory, workbook, allow_partial=allow_partial)
    if not ready["training_ready"]:
        raise ValueError("Importance training blocked: " + " ".join(ready["blockers"]))
    if release.exists():
        manifest = json.loads((release / "manifest.json").read_text())
        if manifest.get("workbook_sha256") != sha(workbook):
            raise ValueError(
                "Reviewed workbook changed since this snapshot. Use a new run directory."
            )
        for split in ("train", "validation"):
            load_importance_split(root, release, split)
        return release
    release_review(
        root,
        directory,
        workbook,
        release,
        approve_research_use=True,
        allow_partial=allow_partial,
    )
    return release


def load_importance_split(root, release, split, *, context=None):
    if split not in {"train", "validation", "test"}:
        raise ValueError("Importance labels must use train, validation or test; never quarantine.")
    release = data_path(root, release)
    manifest = json.loads((release / "manifest.json").read_text())
    if (
        manifest.get("schema_version") != SCHEMA
        or manifest.get("status") != "human_reviewed_research_release"
        or manifest.get("target") != "criterion_importance_continuous"
    ):
        raise ValueError(
            "Expected a human-reviewed importance-release, not pair labels or AI drafts."
        )
    context = context or load_context(Path(root))
    if manifest.get("inputs") != context["provenance"]:
        raise ValueError(
            "Importance release has stale corpus, context, rubric or partition hashes."
        )
    # Do not even hash other split files: training must never open test labels.
    name = f"{split}.jsonl"
    path = release / name
    if not manifest.get("files", {}).get(name) or sha(path) != manifest["files"][name]:
        raise ValueError(f"Importance {split} label checksum mismatch.")
    records = {r.criterion_id: r for r in context["records"]}
    labels, seen = [], set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        id = row.get("criterion_id")
        record = records.get(id)
        value = row.get("importance")
        if (
            record is None
            or id in seen
            or row.get("trial_id") != record.trial_id
            or row.get("split") != split
            or context["assignments"].get(record.trial_id) != split
            or row.get("source_fingerprint") != context["fingerprints"][id]
            or row.get("rubric_version") != RUBRIC_VERSION
        ):
            raise ValueError(
                "Importance labels violate frozen identity, source or family assignment."
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            or row.get("decision") not in {"Approve", "Correct", "Reviewed independently"}
            or not str(row.get("reviewer") or "").strip()
            or str(row.get("reviewer")).strip().casefold()
            in {"ai", "assistant", "openai", "gpt", "chatgpt", "model", "codex"}
        ):
            raise ValueError("Importance targets require finite human-approved values from 0 to 1.")
        labels.append(row)
        seen.add(id)
    if len(labels) != manifest.get("counts", {}).get(split, 0):
        raise ValueError(f"Importance {split} label count disagrees with the release manifest.")
    return labels, manifest
