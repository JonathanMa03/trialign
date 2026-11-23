"""Read only a requested human-importance split against the frozen source context."""

from __future__ import annotations

import json
import math
from pathlib import Path

from trialign.agents.importance import RUBRIC_VERSION
from trialign.data.importance_review import SCHEMA, load_context
from trialign.data.partitions import sha
from trialign.data.paths import data_path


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
        raise ValueError("Expected a human-reviewed importance-release, not pair labels or AI drafts.")
    context = context or load_context(Path(root))
    if manifest.get("inputs") != context["provenance"]:
        raise ValueError("Importance release has stale corpus, context, rubric or partition hashes.")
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
            raise ValueError("Importance labels violate frozen identity, source or family assignment.")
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
