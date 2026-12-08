"""Trial alignment jobs, bounded execution, replay, cancellation and human review."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from trialign.agents.hooks import BudgetExceeded, RuntimeBudget
from trialign.agents.orchestrator import VERSION, AgentOrchestrator
from trialign.agents.provider import OpenAIProvider, local_configuration
from trialign.models import TfidfEncoder
from trialign.models.runtime import (
    BASELINE_TOKEN_LIMITS,
    BASELINES,
    EncoderOptions,
    EncoderPool,
    configured_artifact,
    encoder_capabilities,
    runtime_artifact_permitted,
)
from trialign.runtime.catalog import Catalog
from trialign.runtime.metrics import estimate_api_cost, pricing_settings
from trialign.runtime.scoring import scoring_settings, trial_score, weighting_comparison
from trialign.runtime.storage import (
    atomic_write,
    migrate_legacy_runs,
    read_run,
    run_path,
    saved_run_files,
    trial_label,
    write_run,
)
from trialign.schemas import HumanDecision, RelationshipLabel
from trialign.tools.correspondence import VERSION as MATCHING_VERSION
from trialign.tools.correspondence import correspondence


def now():
    return datetime.now(UTC).isoformat()


def alignment_candidates(a, b, *, encoder=None, min_score=0, projection_out=None):
    """Maximum-weight one-to-one assignment with explicit unmatched options.

    Shared parent prose never supplies a retrieval feature or a concept mapping.
    Scores rank eligible counterparts; they never supply a relationship label.
    """
    from scipy.optimize import linear_sum_assignment

    if not a or not b:
        return []
    from trialign.runtime.criterion_units import canonical_records
    from trialign.schemas import CriterionRecord

    a = [
        CriterionRecord.model_validate(r)
        for r in canonical_records([r.model_dump(mode="json") for r in a])[0]
    ]
    b = [
        CriterionRecord.model_validate(r)
        for r in canonical_records([r.model_dump(mode="json") for r in b])[0]
    ]
    a = sorted(a, key=lambda row: row.criterion_id)
    b = sorted(b, key=lambda row: row.criterion_id)
    if len({r.criterion_id for r in a + b}) != len(a) + len(b):
        raise ValueError("Comparison inputs must have unique criterion IDs.")
    encoder = encoder or TfidfEncoder()
    texts = [
        encoder.text(r) if hasattr(encoder, "text") else f"{r.entity} {r.source}" for r in [*a, *b]
    ]
    if hasattr(encoder, "fit"):
        encoder.fit(texts)
    vectors = encoder.encode(texts)
    if projection_out is not None:
        from trialign.runtime.projection import project_criteria

        projection_out.update(project_criteria(vectors, a, b))
    similarities = (
        encoder.pair_scores(texts, len(a))
        if getattr(encoder, "name", None) == "bm25"
        else vectors[: len(a)] @ vectors[len(a) :].T
    )
    similarities = (
        similarities.toarray() if hasattr(similarities, "toarray") else np.asarray(similarities)
    )
    # Dummy columns permit every A to remain unmatched, at zero weight.
    weights = np.zeros((len(a), len(b) + len(a)))
    weights[:, : len(b)] = -1
    reasons = {}
    for i, left in enumerate(a):
        for j, right in enumerate(b):
            allowed, reason = correspondence(left, right)
            if allowed and np.isfinite(similarities[i, j]) and similarities[i, j] >= min_score:
                score = float(similarities[i, j])
                weights[i, j] = 1 + (
                    score / (1 + score)
                    if getattr(encoder, "name", None) == "bm25"
                    else max(0, min(1, score))
                )
                reasons[i, j] = reason
    rows, columns = linear_sum_assignment(weights, maximize=True)
    candidates = []
    for i, j in zip(rows, columns, strict=True):
        if j >= len(b) or (i, j) not in reasons:
            continue
        candidates.append(
            {
                "a": a[i].criterion_id,
                "b": b[j].criterion_id,
                "retrieval_score": float(similarities[i, j]),
                "entity_match": True,
                "matching_reason": reasons[i, j],
            }
        )
    return sorted(candidates, key=lambda x: (-x["retrieval_score"], x["a"], x["b"]))


class ComparisonService:
    def __init__(
        self,
        root: Path,
        *,
        directory: Path | None = None,
        encoder_factory=None,
        importance_pilot=None,
    ):
        self.root = root
        if importance_pilot is None:
            configured = local_configuration(root).get("importance_model_path")
            if configured:
                importance_pilot = Path(configured).expanduser()
                if not importance_pilot.is_absolute():
                    importance_pilot = root / importance_pilot
        self.importance_pilot = importance_pilot
        self._importance_predictor = None
        self._provider_model_catalog = None
        self.encoder_factory = encoder_factory or TfidfEncoder
        self._injected_encoder = encoder_factory is not None
        self.encoder_pool = EncoderPool(root)
        self.directory = directory or root / "runs"
        self.import_directory = self.directory / "imports"
        self.upload_directory = self.directory / "uploads"
        self.directory.mkdir(parents=True, exist_ok=True)
        if directory is None:
            migrate_legacy_runs(root, self.directory)
        self.catalog = Catalog(root)
        digest = hashlib.sha256()
        for directory in ["agents", "tools", "models", "runtime", "web"]:
            for path in sorted((root / "src/trialign" / directory).rglob("*")):
                if path.is_file() and path.suffix in {".py", ".yaml", ".html", ".css", ".js"}:
                    digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                    digest.update(path.read_bytes())
        self.source_fingerprint = digest.hexdigest()
        self.lock = threading.RLock()
        self.cancel_events = {}
        for path in sorted(self.import_directory.glob("import-*.json")):
            payload = json.loads(path.read_text())
            from trialign.schemas import CriterionRecord

            self.catalog.add(
                [CriterionRecord.model_validate(r) for r in payload["records"]],
                origin=payload["origin"],
            )
        # A process restart never silently resumes a model call or loses saved work.
        for _path, job in saved_run_files(self.directory):
            job.setdefault("note", "")
            job.setdefault("display_status", "")
            owner_alive = False
            if job.get("owner_pid"):
                try:
                    os.kill(job["owner_pid"], 0)
                    owner_alive = True
                except (ProcessLookupError, PermissionError):
                    pass
            if job["status"] in {"queued", "running", "cancelling"} and not owner_alive:
                job["status"] = "interrupted"
                job["message"] = "Server restarted; completed pair results were preserved."
            if job["status"] not in {"queued", "running", "cancelling"} or not owner_alive:
                write_run(self.directory, job)

    def capabilities(self):
        config = local_configuration(self.root)
        planner = AgentOrchestrator().planner
        importance = self.importance_capabilities()
        defaults = scoring_settings()
        if importance.get("available") and importance.get("frozen_encoder") is False:
            defaults["importance"] = "trained_mpnet"
        return {
            "version": VERSION,
            "llm_configured": bool(config["api_key"]),
            "model": config["model"],
            "critic_model": config["critic_model"],
            "configuration_origin": config["origin"],
            "encoder": "TF-IDF default; pinned dense and trained encoders are selectable",
            "retrieval_models": encoder_capabilities(self.root),
            "encoder_defaults": EncoderOptions().model_dump(),
            "skills": [{"id": key, **value} for key, value in planner.skills.skills.items()],
            "skill_version": planner.skills.version,
            "tools": list(AgentOrchestrator().tools.names),
            "matching_policy": MATCHING_VERSION,
            "scoring_defaults": defaults,
            "default_comparison_mode": "continuous_similarity",
            "importance_layers": ["rank", "assign_continuous_values"],
            "importance_predictor": importance,
            "hooks": [
                "clinical counterpart gate",
                "input_validation",
                "source_scope",
                "before_tool",
                "after_tool",
                "evidence_validation",
                "budget_stop",
                "before_finalize",
            ],
            "labels": [label.value for label in RelationshipLabel],
        }

    def importance_capabilities(self):
        if self.importance_pilot is None:
            return {"available": False, "reason": "Start serve with --importance-pilot PATH"}
        from trialign.models.pilot_importance import importance_runtime_manifest

        try:
            return {"available": True, **importance_runtime_manifest(self.importance_pilot)}
        except (OSError, ValueError, KeyError) as exc:
            return {"available": False, "reason": str(exc)}

    def provider_models(self):
        from trialign.agents.provider import available_provider_models

        config = local_configuration(self.root)
        key = tuple(config.get(k) for k in ("api_key", "base_url", "model", "critic_model"))
        cached = self._provider_model_catalog
        if cached and cached[0] == key and time.monotonic() < cached[1]:
            return cached[2]
        result = available_provider_models(config)
        self._provider_model_catalog = (key, time.monotonic() + 60, result)
        return result

    def import_file(self, filename: str, content: bytes):
        with self.lock:
            before = set(self.catalog.records)
            result = self.catalog.import_file(filename, content)
            added = [
                r.model_dump(mode="json")
                for key, r in self.catalog.records.items()
                if key not in before
            ]
            if added:
                atomic_write(
                    self.import_directory / ("import-" + result["sha256"] + ".json"),
                    {"origin": "import:" + result["sha256"][:12], "records": added},
                )
            return {**result, "new_records": len(added), "trials_available": self.catalog.trials()}

    def import_files(self, files, **options):
        from trialign.runtime.uploads import parse_upload

        if sum(len(f["content"]) for f in files) > 15_000_000:
            raise ValueError("Upload limit is 15 MB total per batch.")
        payload = parse_upload(files, **options)
        with self.lock:
            atomic_write(self.upload_directory / (payload["dataset_id"] + ".json"), payload)
        return self.upload(payload["dataset_id"])

    def upload(self, dataset_id):
        if not re.fullmatch(r"upload-[a-f0-9]{32}", dataset_id):
            raise ValueError("Invalid uploaded dataset identifier.")
        path = self.upload_directory / (dataset_id + ".json")
        if not path.is_file():
            raise ValueError("Uploaded dataset was not found; upload the files again.")
        return json.loads(path.read_text())

    def create(self, request: dict, *, synchronous=False, provider_override=None):
        trial_a, trial_b = str(request.get("trial_a", "")), str(request.get("trial_b", ""))
        if not trial_a or trial_a == trial_b:
            raise ValueError("Select two different trials.")
        dataset_id = str(request.get("dataset_id") or "")
        dataset = self.upload(dataset_id) if dataset_id else None
        if dataset:
            from trialign.schemas import CriterionRecord

            a = [
                CriterionRecord.model_validate(r)
                for r in dataset["records"]
                if r["trial_id"] == trial_a
            ]
            b = [
                CriterionRecord.model_validate(r)
                for r in dataset["records"]
                if r["trial_id"] == trial_b
            ]
            if not a or not b:
                raise ValueError("Both selected trials must belong to the uploaded dataset.")
            titles = {t["trial_id"]: t["title"] for t in dataset["trials"]}
        else:
            a, b = self.catalog.for_trial(trial_a), self.catalog.for_trial(trial_b)
            titles = self.catalog.titles
        configuration = local_configuration(self.root)
        judge_model = request.get("judge_model", configuration["model"])
        critic_model = request.get("critic_model", configuration["critic_model"])
        for model in [judge_model, critic_model]:
            if not isinstance(model, str) or not model.strip() or len(model) > 200 or "\n" in model:
                raise ValueError("Provide a valid judge and critic model name.")
        retrieval_model = request.get("retrieval_model", "tfidf")
        raw_options = dict(request.get("encoder_options") or {})
        if retrieval_model in BASELINE_TOKEN_LIMITS:
            raw_options.setdefault("max_seq_length", BASELINE_TOKEN_LIMITS[retrieval_model])
        options = EncoderOptions.model_validate(raw_options)
        if retrieval_model not in {"tfidf", "bm25", "mpnet", "biolord", "biobert", "trained"}:
            raise ValueError("Choose a registered retrieval model.")
        if retrieval_model != "bm25" and options.min_score > 1:
            raise ValueError("Cosine candidate thresholds must not exceed 1.")
        if retrieval_model == "bm25" and options.min_score < 0:
            raise ValueError("BM25 candidate thresholds must be nonnegative.")
        if (
            retrieval_model in BASELINE_TOKEN_LIMITS
            and options.max_seq_length > BASELINE_TOKEN_LIMITS[retrieval_model]
        ):
            raise ValueError(
                f"{retrieval_model} token limit is {BASELINE_TOKEN_LIMITS[retrieval_model]}; "
                "choose a smaller value."
            )
        use_relationship_model = bool(request.get("use_relationship_model", False))
        comparison_mode = request.get(
            "comparison_mode",
            "legacy_relationship" if use_relationship_model else "continuous_similarity",
        )
        if comparison_mode not in {"continuous_similarity", "legacy_relationship"}:
            raise ValueError("Unknown comparison mode.")
        if comparison_mode == "continuous_similarity" and use_relationship_model:
            raise ValueError("The old relationship classifier is not a continuous scorer.")
        artifact_metadata = None
        if use_relationship_model or retrieval_model == "trained":
            manifest_path = configured_artifact(self.root) / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError(
                    "No trained artifact registered. Set TRIALIGN_MODEL_PATH after training."
                )
            manifest = json.loads(manifest_path.read_text())
            if not runtime_artifact_permitted(manifest):
                raise ValueError(
                    "A registered trained artifact is required; draft pilots need "
                    "the backend serve --pilot-model test command. Synthetic fixtures are disabled."
                )
            artifact_metadata = {
                "artifact_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "draft_labels": bool(manifest.get("draft_labels")),
                "testing_only": bool(manifest.get("draft_labels")),
            }
        pricing = pricing_settings(request.get("pricing"))
        score_config = scoring_settings(request.get("scoring_settings"))
        importance_artifact = None
        if score_config["importance"].startswith("trained_"):
            importance_artifact = self.importance_capabilities()
            if not importance_artifact["available"]:
                raise ValueError(importance_artifact["reason"])
            model_name = score_config["importance"].removeprefix("trained_")
            if model_name not in importance_artifact.get("models", ["mpnet", "tfidf"]):
                raise ValueError(
                    "The registered importance artifact does not support " + model_name
                )
        requested_pairs = int(request.get("max_pairs", 0))
        max_pairs = requested_pairs
        raw_calls = request.get("max_model_calls", 200)
        calls = None if raw_calls is None else int(raw_calls)
        seconds = int(request.get("max_seconds", 900))
        if not 0 <= max_pairs <= 5000:
            raise ValueError("Candidate-pair limit must be between 0 (all retrieved) and 5,000.")
        if calls is not None and calls < 0:
            raise ValueError("Call budget must be nonnegative or Unlimited in Provider settings.")
        if not 10 <= seconds <= 3600:
            raise ValueError("Time limit must be between 10 and 3600 seconds.")
        with self.lock:
            if any(r["status"] in {"queued", "running", "cancelling"} for r in self.list_runs()):
                raise ValueError("A comparison is already running. Finish or cancel it first.")
            retrieval_started = time.perf_counter()
            retrieval_cpu_started = time.thread_time()
            deferred = not synchronous
            criterion_map = {}
            if deferred:
                candidates = []
                encoder_metadata = {
                    "id": retrieval_model,
                    "options": options.model_dump(),
                    "revision": BASELINES[retrieval_model][1]
                    if retrieval_model in BASELINES
                    else None,
                    "artifact_sha256": artifact_metadata["artifact_sha256"]
                    if retrieval_model == "trained"
                    else None,
                    "draft_labels": bool(artifact_metadata and artifact_metadata["draft_labels"])
                    if retrieval_model == "trained"
                    else False,
                    "testing_only": bool(artifact_metadata and artifact_metadata["testing_only"])
                    if retrieval_model == "trained"
                    else False,
                }
            else:
                encoder = (
                    self.encoder_factory()
                    if self._injected_encoder and retrieval_model == "tfidf"
                    else self.encoder_pool.get(retrieval_model, options)
                )
                candidates = alignment_candidates(
                    a, b, encoder=encoder, min_score=options.min_score, projection_out=criterion_map
                )
                encoder_metadata = (
                    encoder.metadata()
                    if hasattr(encoder, "metadata")
                    else {"id": retrieval_model, "options": options.model_dump()}
                )
                criterion_map["representation_metadata"] = encoder_metadata
            retrieval_seconds = time.perf_counter() - retrieval_started
            retrieval_cpu_seconds = time.thread_time() - retrieval_cpu_started
            max_pairs = (
                (5000 if deferred else min(5000, len(candidates)))
                if requested_pairs == 0
                else requested_pairs
            )
            max_pairs = max(1, max_pairs)
            run_id = "run-" + uuid4().hex
            inputs = [r.model_dump(mode="json") for r in [*a, *b]]
            job = {
                "schema_version": "comparison-run-2",
                "comparison_mode": comparison_mode,
                "criterion_importance": {},
                "importance_reviews": {},
                "importance_assessments": {},
                "note": str(request.get("note") or "").strip(),
                "display_status": "",
                "run_id": run_id,
                "created_at": now(),
                "updated_at": now(),
                "status": "queued",
                "retrieval_pending": deferred,
                "owner_pid": os.getpid(),
                "trial_a": trial_a,
                "trial_b": trial_b,
                "title_a": titles.get(trial_a, trial_a),
                "title_b": titles.get(trial_b, trial_b),
                "dataset_id": dataset_id or None,
                "input_origin": "Uploaded files: " + ", ".join(dataset["files"])
                if dataset
                else "Saved criterion catalog",
                "requested_pair_limit": requested_pairs,
                "criteria_a": [r.model_dump(mode="json") for r in a],
                "criteria_b": [r.model_dump(mode="json") for r in b],
                "input_sha256": hashlib.sha256(
                    json.dumps(inputs, sort_keys=True).encode()
                ).hexdigest(),
                "provider_settings": {
                    "provider": "openai",
                    "judge_model": judge_model.strip(),
                    "critic_model": critic_model.strip(),
                    "retrieval_model": retrieval_model,
                    "encoder_options": options.model_dump(),
                    "encoder_metadata": encoder_metadata,
                    "use_relationship_model": use_relationship_model,
                    "relationship_artifact": artifact_metadata if use_relationship_model else None,
                    "use_llm": bool(request.get("use_llm", True)),
                    "max_model_calls": calls,
                    "max_seconds": seconds,
                    "requested_pair_limit": requested_pairs,
                    "pricing": pricing,
                    "scoring_settings": score_config,
                    "comparison_mode": comparison_mode,
                    "importance_artifact": importance_artifact,
                    "importance_max_output_tokens": 8000,
                    "request_timeout_seconds": 35,
                    "max_output_tokens": 1800,
                },
                "metrics": {
                    "retrieval_seconds": round(retrieval_seconds, 6),
                    "retrieval_cpu_seconds": round(retrieval_cpu_seconds, 6),
                    "python_version": platform.python_version(),
                    "platform": platform.system(),
                    "machine": platform.machine(),
                    "local_device": "CPU; contextual model inference is remote",
                },
                "runtime_version": VERSION,
                "runtime_source_sha256": self.source_fingerprint,
                "encoder": retrieval_model,
                "encoder_metadata": encoder_metadata,
                "max_pairs": max_pairs,
                "max_model_calls": calls,
                "max_seconds": seconds,
                "use_llm": bool(request.get("use_llm", True)),
                "candidates": candidates,
                "criterion_map": criterion_map,
                "matching_policy": MATCHING_VERSION,
                "results": [],
                "reviews": {},
                "scoring_settings": score_config,
                "score_reviews": {},
                "events": [],
                "revision": 0,
                "message": "Comparison queued",
                "model_calls": 0,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
            write_run(self.directory, job)
            self.cancel_events[run_id] = threading.Event()
        if synchronous:
            self._execute(run_id, provider_override=provider_override)
        else:
            threading.Thread(target=self._execute, args=(run_id,), daemon=True).start()
        return self.get(run_id)

    def _execute(self, run_id, *, provider_override=None):
        with self.lock:
            job = read_run(self.directory, run_id)
            job["status"] = "running"
            self._save(job)
        execution_started = time.perf_counter()
        execution_cpu_started = time.thread_time()
        job["started_at"] = now()
        budget = RuntimeBudget(
            max_model_calls=job["max_model_calls"],
            max_seconds=job["max_seconds"],
            max_tool_calls=job["max_pairs"]
            * (4 if job["provider_settings"].get("use_relationship_model") else 3),
            cancelled=self.cancel_events[run_id],
            started=time.monotonic() - job["metrics"]["retrieval_seconds"],
        )
        provider = provider_override
        try:
            budget.check()
            if job.get("retrieval_pending"):
                from trialign.schemas import CriterionRecord

                settings = job["provider_settings"]
                options = EncoderOptions.model_validate(settings["encoder_options"])
                job["message"] = (
                    "Preparing candidate pairs; first dense use may load/download the model."
                )
                with self.lock:
                    self._save(job)
                started, cpu = time.perf_counter(), time.thread_time()
                try:
                    encoder = (
                        self.encoder_factory()
                        if self._injected_encoder and settings["retrieval_model"] == "tfidf"
                        else self.encoder_pool.get(settings["retrieval_model"], options)
                    )
                    if (
                        settings["retrieval_model"] == "trained"
                        and encoder.artifact_digest != job["encoder_metadata"]["artifact_sha256"]
                    ):
                        raise ValueError("Registered trained encoder changed after queuing.")
                    job["candidates"] = alignment_candidates(
                        [CriterionRecord.model_validate(r) for r in job["criteria_a"]],
                        [CriterionRecord.model_validate(r) for r in job["criteria_b"]],
                        encoder=encoder,
                        min_score=options.min_score,
                        projection_out=job.setdefault("criterion_map", {}),
                    )
                    job["encoder_metadata"] = (
                        encoder.metadata()
                        if hasattr(encoder, "metadata")
                        else job["encoder_metadata"]
                    )
                    settings["encoder_metadata"] = job["encoder_metadata"]
                    job["criterion_map"]["representation_metadata"] = job["encoder_metadata"]
                    job["retrieval_pending"] = False
                finally:
                    job["metrics"]["retrieval_seconds"] = round(time.perf_counter() - started, 6)
                    job["metrics"]["retrieval_cpu_seconds"] = round(time.thread_time() - cpu, 6)
                    execution_started, execution_cpu_started = (
                        time.perf_counter(),
                        time.thread_time(),
                    )
                with self.lock:
                    self._save(job)
                budget.check()
            configuration = local_configuration(self.root)
            configuration["model"] = job["provider_settings"]["judge_model"]
            configuration["critic_model"] = job["provider_settings"]["critic_model"]
            if provider is None and job["use_llm"] and configuration["api_key"]:
                provider = OpenAIProvider(configuration)
            model = None
            settings = job["provider_settings"]
            if settings.get("use_relationship_model"):
                encoder = self.encoder_pool.get(
                    "trained", EncoderOptions.model_validate(settings.get("encoder_options", {}))
                )
                if encoder.artifact_digest != settings["relationship_artifact"]["artifact_sha256"]:
                    raise ValueError("Registered model changed after this run was queued.")
                model = encoder.backend
            runner = AgentOrchestrator(
                provider if job["use_llm"] else None, relationship_model=model
            )
            job["model"] = getattr(provider, "model", None) if job["use_llm"] else None
            job["critic_model"] = (
                getattr(provider, "critic_model", job["model"]) if job["use_llm"] else None
            )
            job["provider_settings"]["effective_judge_model"] = job["model"]
            job["provider_settings"]["effective_critic_model"] = job["critic_model"]
            job["skill_version"] = runner.planner.skills.version
            job["skill_sha256"] = runner.planner.skills.digest
            records = {r["criterion_id"]: r for r in [*job["criteria_a"], *job["criteria_b"]]}
            from trialign.schemas import CriterionRecord

            def event_hook(event):
                with self.lock:
                    job["events"].append(event)
                    if budget.cancelled.is_set():
                        job["status"] = "cancelling"
                    job["message"] = event["stage"].replace(".", " · ")
                    job["model_calls"] = budget.model_calls
                    self._save(job)

            if job["scoring_settings"]["importance"].startswith("trained_"):
                from trialign.models.pilot_importance import importance_runtime_predictor
                from trialign.runtime.criterion_units import canonical_records

                if self._importance_predictor is None:
                    self._importance_predictor = importance_runtime_predictor(
                        self.importance_pilot, self.root
                    )
                predictor = self._importance_predictor
                queued = settings["importance_artifact"]["artifact_sha256"]
                current = self.importance_capabilities()
                if (
                    not current["available"]
                    or current["artifact_sha256"] != queued
                    or predictor.manifest["artifact_sha256"] != queued
                ):
                    raise ValueError("Importance model changed after queuing; restart the server")
                started_importance = time.perf_counter()
                for side in ("a", "b"):
                    budget.check()
                    canonical, _ = canonical_records(job["criteria_" + side])

                    def importance_progress(done, total, side=side):
                        budget.check()
                        event_hook(
                            {
                                "stage": "importance.local_prediction",
                                "data": {"side": side, "done": done, "total": total},
                                "time": now(),
                                "run_id": run_id,
                            }
                        )

                    assessment = predictor.predict(
                        [CriterionRecord.model_validate(r) for r in canonical],
                        job["title_" + side],
                        model=job["scoring_settings"]["importance"].removeprefix("trained_"),
                        progress=importance_progress,
                    )
                    with self.lock:
                        job["importance_assessments"][side] = assessment
                        job["criterion_importance"].update(assessment["weights"])
                        self._save(job)
                job["metrics"]["importance_seconds"] = time.perf_counter() - started_importance

            if (
                job["scoring_settings"]["importance"] == "llm_two_layer"
                and provider is not None
                and job["use_llm"]
            ):
                from trialign.agents.importance import ImportanceAssessmentError, propose_importance
                from trialign.runtime.criterion_units import canonical_records

                def importance_event(stage, data):
                    event_hook(
                        {
                            "stage": stage,
                            "data": data,
                            "time": now(),
                            "sequence": len(job["events"]) + 1,
                            "run_id": run_id,
                        }
                    )

                for side in ("a", "b"):
                    budget.check()
                    canonical, _ = canonical_records(job["criteria_" + side])
                    try:
                        assessment = propose_importance(
                            [CriterionRecord.model_validate(r) for r in canonical],
                            job["title_" + side],
                            provider,
                            budget,
                            importance_event,
                        )
                    except BudgetExceeded:
                        raise
                    except Exception as exc:
                        assessment = {
                            "weights": {},
                            "error": type(exc).__name__,
                            "message": str(exc)
                            if isinstance(exc, ImportanceAssessmentError)
                            else "Importance assessment failed; numerical values need review.",
                        }
                    with self.lock:
                        job["importance_assessments"][side] = assessment
                        job["criterion_importance"].update(assessment["weights"])
                        self._save(job)

            for candidate in job["candidates"][: job["max_pairs"]]:
                budget.check()
                a = CriterionRecord.model_validate(records[candidate["a"]])
                b = CriterionRecord.model_validate(records[candidate["b"]])
                if job.get("comparison_mode") == "continuous_similarity":
                    from trialign.agents.scoring import compare_requirements

                    result_data = compare_requirements(
                        a,
                        b,
                        provider if job["use_llm"] else None,
                        budget,
                        event_hook,
                        run_id=run_id,
                    )
                    with self.lock:
                        job["results"].append(
                            {**result_data, "retrieval_score": candidate["retrieval_score"]}
                        )
                        self._save(job)
                    if result_data.get("budget_limited"):
                        raise BudgetExceeded(result_data["rationale"])
                else:
                    result = runner.compare(a, b, budget=budget, on_event=event_hook, run_id=run_id)
                    with self.lock:
                        job["results"].append(
                            {
                                **result.model_dump(mode="json"),
                                "retrieval_score": candidate["retrieval_score"],
                            }
                        )
                        self._save(job)
                    # Continuous agreement is a new task; do not map old partial/directional
                    # classes to arbitrary numbers. Preserve the pair even if scoring is limited.
                    if (
                        provider is not None
                        and job["use_llm"]
                        and not result.should_escalate
                        and result.label
                        not in {RelationshipLabel.EQUIVALENT, RelationshipLabel.CONTRADICTORY}
                    ):
                        from trialign.agents.scoring import propose_agreement

                        def score_event(stage, data, pair_result=result):
                            event_hook(
                                {
                                    "stage": stage,
                                    "data": data,
                                    "time": now(),
                                    "sequence": len(job["events"]) + 1,
                                    "pair_id": pair_result.pair_id,
                                    "trace_id": pair_result.trace_id,
                                    "run_id": run_id,
                                }
                            )

                        try:
                            if budget.remaining_model_calls < 3:
                                raise BudgetExceeded(
                                    "Insufficient budget for continuous agreement scoring"
                                )
                            score = propose_agreement(a, b, provider, budget, score_event)
                        except BudgetExceeded:
                            raise
                        except Exception as exc:
                            score = {
                                "accepted": False,
                                "agreement": None,
                                "rationale": (
                                    f"Agreement scoring failed ({type(exc).__name__}); "
                                    "review required."
                                ),
                            }
                        with self.lock:
                            job["results"][-1]["agreement_score"] = score
                            self._save(job)
            budget.check()
            limited = len(job["results"]) < len(job["candidates"])
            job["status"] = "limited" if limited else "completed"
            job["message"] = (
                f"Pair limit reached: examined {len(job['results'])} of "
                f"{len(job['candidates'])} retrieved candidates. "
                "Remaining candidates were not examined."
                if limited
                else "Comparison finished; inspect agreement and importance contributions."
            )
        except BudgetExceeded as exc:
            job["status"] = "cancelled" if budget.cancelled.is_set() else "limited"
            job["message"] = (
                f"{exc}: examined {len(job['results'])} of {len(job['candidates'])} "
                "assigned counterparts. Saved decisions remain available; unexamined "
                "counterparts have no relationship decision."
            )
        except Exception as exc:
            job["status"] = "failed"
            job["message"] = (
                f"Run could not finish ({type(exc).__name__}); saved results remain available."
            )
        finally:
            with self.lock:
                job["model_calls"] = budget.model_calls
                job["tool_calls"] = budget.tool_calls
                job["usage"] = getattr(provider, "usage", job["usage"])
                job["resolved_models"] = getattr(provider, "resolved_models", [])
                job["finished_at"] = now()
                job["usage_ledger"] = getattr(provider, "usage_ledger", [])
                execution_seconds = time.perf_counter() - execution_started
                job["metrics"].update(
                    {
                        "execution_seconds": round(execution_seconds, 6),
                        "elapsed_seconds": round(
                            job["metrics"]["retrieval_seconds"] + execution_seconds, 6
                        ),
                        "worker_thread_cpu_seconds": round(
                            job["metrics"]["retrieval_cpu_seconds"]
                            + time.thread_time()
                            - execution_cpu_started,
                            6,
                        ),
                        "api_request_seconds": round(
                            sum(e["elapsed_seconds"] for e in job["usage_ledger"]), 6
                        ),
                    }
                )
                job["cost_estimate"] = estimate_api_cost(
                    job["usage_ledger"], job["provider_settings"]["pricing"], budget.model_calls
                )

                self._save(job)
            if isinstance(provider, OpenAIProvider):
                provider.client.close()

    def _save(self, job):
        job["updated_at"] = now()
        job["trial_score"] = trial_score(job)
        write_run(self.directory, job)

    def get(self, run_id):
        with self.lock:
            job = read_run(self.directory, run_id)
            job["file_name"] = run_path(self.directory, run_id).name
        results = job["results"]
        candidate_a = {c["a"] for c in job["candidates"]}
        candidate_b = {c["b"] for c in job["candidates"]}
        examined_a = {r["criterion_a_id"] for r in results}
        examined_b = {r["criterion_b_id"] for r in results}
        supported = [
            r
            for r in results
            if not r["should_escalate"]
            and r["label"] not in {"unrelated", "related_not_comparable", "ambiguous"}
        ]
        matched_a = {r["criterion_a_id"] for r in supported}
        matched_b = {r["criterion_b_id"] for r in supported}
        job["summary"] = {
            "candidate_pairs": len(job["candidates"]),
            "compared_pairs": len(results),
            "supported_pairs": len(supported),
            "needs_review": sum(r["should_escalate"] for r in results),
            "reviewed_pairs": len(job["reviews"]),
            "reviewed_items": (
                len(job["reviews"])
                + len(job.get("score_reviews", {}))
                + len(job.get("importance_reviews", {}))
            ),
            "labels": dict(Counter(r["label"] for r in results if r["label"])),
        }
        from trialign.schemas import CriterionRecord

        typed = (
            {
                side: [CriterionRecord.model_validate(row) for row in job["criteria_" + side]]
                for side in ["a", "b"]
            }
            if job.get("matching_policy") == MATCHING_VERSION
            else {}
        )
        for rows, candidates, examined, matched in [
            (job["criteria_a"], candidate_a, examined_a, matched_a),
            (job["criteria_b"], candidate_b, examined_b, matched_b),
        ]:
            for row in rows:
                identifier = row["criterion_id"]
                if job.get("retrieval_pending"):
                    row["alignment_status"] = "not_examined"
                    row["alignment_reason"] = (
                        "Candidate retrieval has not finished; no matching conclusion is available."
                    )
                    continue
                row["alignment_status"] = (
                    "supported_candidate"
                    if identifier in matched
                    else "needs_review"
                    if identifier in examined
                    else "not_examined"
                    if identifier in candidates
                    else "no_candidate_found"
                )
                if job.get("matching_policy") == MATCHING_VERSION:
                    others = typed["b"] if rows is job["criteria_a"] else typed["a"]
                    record = CriterionRecord.model_validate(row)
                    has_counterpart = any(correspondence(record, other)[0] for other in others)
                    row["alignment_reason"] = (
                        "Assigned counterpart has not been examined because the run stopped."
                        if identifier in candidates and identifier not in examined
                        else (
                            "Compatible counterparts were assigned to other criteria "
                            "under the one-to-one policy."
                        )
                        if identifier not in candidates and has_counterpart
                        else "No supported common clinical concept in the other trial."
                        if identifier not in candidates
                        else "One-to-one counterpart examined; see its decision and review status."
                    )
        job["trial_score"] = trial_score(job)
        job["weighting_comparison"] = weighting_comparison(job)
        return job

    def list_runs(self):
        results = []
        with self.lock:
            for path, job in saved_run_files(self.directory):
                results.append(
                    {
                        **{
                            k: job.get(k)
                            for k in [
                                "run_id",
                                "created_at",
                                "status",
                                "trial_a",
                                "trial_b",
                                "title_a",
                                "title_b",
                                "note",
                                "display_status",
                            ]
                        },
                        "trial_label_a": trial_label(job, "a"),
                        "trial_label_b": trial_label(job, "b"),
                        "file_name": path.name,
                    }
                )
        return sorted(results, key=lambda x: x["created_at"], reverse=True)

    def cancel(self, run_id):
        with self.lock:
            job = read_run(self.directory, run_id)
            if run_id in self.cancel_events and job["status"] in {
                "queued",
                "running",
                "cancelling",
            }:
                self.cancel_events[run_id].set()
                job["status"] = "cancelling"
                job["message"] = (
                    "Stop requested; completed results are preserved. "
                    "An in-flight local encoding batch must return before stopping; "
                    "a remote request may take up to 35 seconds."
                )
                self._save(job)
        return self.get(run_id)

    def review(self, run_id, body):
        with self.lock:
            job = read_run(self.directory, run_id)
            if job["status"] in {"queued", "running", "cancelling"}:
                raise ValueError("Wait for the run to finish before saving review decisions.")
            if int(body.get("expected_revision", -1)) != job["revision"]:
                raise ValueError("This review changed in another window; reload before saving.")
            pair_id = str(body.get("pair_id", ""))
            if pair_id not in {r["pair_id"] for r in job["results"]}:
                raise ValueError("Pair is not part of this saved run.")
            reviewer = str(body.get("reviewer_id", "")).strip()
            rationale = str(body.get("rationale", "")).strip()
            if not reviewer or not rationale:
                raise ValueError("Provide reviewer name and rationale.")
            decision = HumanDecision(
                decision_id="review-" + uuid4().hex,
                pair_id=pair_id,
                reviewer_id=reviewer,
                status=str(body.get("status", "accepted")),
                final_label=RelationshipLabel(body["final_label"]),
                rationale=rationale,
            )
            history = job["reviews"].setdefault(pair_id, [])
            history.append(decision.model_dump(mode="json"))
            job["revision"] += 1
            self._save(job)
        return self.get(run_id)

    def review_score(self, run_id, body):
        """Append a separately reviewed continuous score, never overwrite old labels."""
        import math

        with self.lock:
            job = read_run(self.directory, run_id)
            if job["status"] in {"queued", "running", "cancelling"}:
                raise ValueError("Wait for the run to finish before reviewing scores.")
            if int(body.get("expected_revision", -1)) != job["revision"]:
                raise ValueError("This review changed in another window; reload before saving.")
            units = {u["unit_id"]: u for u in trial_score(job)["contributions"]}
            unit_id = str(body.get("unit_id", ""))
            if unit_id not in units:
                raise ValueError("Scoring unit is not part of this comparison.")
            raw = body.get("agreement")
            if isinstance(raw, bool):
                raise ValueError("Agreement must be a number between 0 and 1.")
            agreement = float(raw)
            if not math.isfinite(agreement) or not 0 <= agreement <= 1:
                raise ValueError("Agreement must be between 0 and 1.")
            reviewer = str(body.get("reviewer_id", "")).strip()
            rationale = str(body.get("rationale", "")).strip()
            if not reviewer or not rationale:
                raise ValueError("Provide reviewer name and rationale.")
            job.setdefault("score_reviews", {}).setdefault(unit_id, []).append(
                {
                    "agreement": agreement,
                    "reviewer_id": reviewer,
                    "rationale": rationale,
                    "created_at": now(),
                    "contract": "trial-score-3",
                    "relationship_review_count": units[unit_id].get("relationship_review_count", 0),
                }
            )
            job["revision"] += 1
            self._save(job)
        return self.get(run_id)

    def review_importance(self, run_id, body):
        """Append human importance review, independently of pairing and agreement."""
        import math

        from trialign.runtime.criterion_units import canonical_records

        with self.lock:
            job = read_run(self.directory, run_id)
            if job["status"] in {"queued", "running", "cancelling"}:
                raise ValueError("Wait for the run to finish before reviewing importance.")
            if int(body.get("expected_revision", -1)) != job["revision"]:
                raise ValueError("This review changed in another window; reload before saving.")
            if job.get("scoring_settings", {}).get("importance") == "equal":
                raise ValueError("Equal-baseline weights are fixed. Start a weighted/manual run.")
            rows = canonical_records(job["criteria_a"])[0] + canonical_records(job["criteria_b"])[0]
            id = str(body.get("criterion_id", ""))
            if id not in {r["criterion_id"] for r in rows}:
                raise ValueError("Criterion is not a scored requirement in this run.")
            value = body.get("importance")
            if isinstance(value, bool):
                raise ValueError("Importance must be between 0 and 1.")
            value = float(value)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Importance must be between 0 and 1.")
            reviewer, rationale = (
                str(body.get("reviewer_id", "")).strip(),
                str(body.get("rationale", "")).strip(),
            )
            if not reviewer or not rationale:
                raise ValueError("Provide reviewer name and rationale.")
            job.setdefault("importance_reviews", {}).setdefault(id, []).append(
                {
                    "importance": value,
                    "reviewer_id": reviewer,
                    "rationale": rationale,
                    "created_at": now(),
                    "contract": "trial-score-3",
                }
            )
            if trial_score(job)["estimate"] is None:
                raise ValueError("Each trial must retain at least one positive importance value.")
            job["revision"] += 1
            self._save(job)
        return self.get(run_id)

    def build_criterion_map(self, run_id):
        """Add a missing map to a saved run without rerunning comparisons or LLM calls."""
        with self.lock:
            job = read_run(self.directory, run_id)
            if job["status"] in {"queued", "running", "cancelling"}:
                raise ValueError(
                    "The criterion map is built during candidate retrieval; wait or stop the run."
                )
            if job.get("criterion_map", {}).get("points"):
                return self.get(run_id)
            revision = job["revision"]
        from trialign.schemas import CriterionRecord

        settings = job.get("provider_settings", {})
        model = settings.get("retrieval_model", job.get("encoder", "tfidf"))
        if model not in {"tfidf", "bm25", "mpnet", "biolord", "biobert", "trained"}:
            raise ValueError("Historical representation is not registered; start a new comparison.")
        raw_options = dict(
            settings.get("encoder_options") or job.get("encoder_metadata", {}).get("options") or {}
        )
        raw_options.setdefault("max_seq_length", BASELINE_TOKEN_LIMITS.get(model, 384))
        options = EncoderOptions.model_validate(raw_options)
        encoder = (
            self.encoder_factory()
            if self._injected_encoder and model == "tfidf"
            else self.encoder_pool.get(model, options)
        )
        expected = job.get("encoder_metadata", {}).get("artifact_sha256")
        if model == "trained" and expected != encoder.artifact_digest:
            raise ValueError(
                "Trained representation changed; start a new comparison to build a matching map."
            )
        projection = {}
        started = time.perf_counter()
        alignment_candidates(
            [CriterionRecord.model_validate(r) for r in job["criteria_a"]],
            [CriterionRecord.model_validate(r) for r in job["criteria_b"]],
            encoder=encoder,
            projection_out=projection,
        )
        projection["build_seconds"] = time.perf_counter() - started
        projection["representation_metadata"] = (
            encoder.metadata() if hasattr(encoder, "metadata") else {"id": model}
        )
        with self.lock:
            current = read_run(self.directory, run_id)
            if current["revision"] != revision:
                raise ValueError("The run changed while building its map; reload and try again.")
            current["criterion_map"] = projection
            self._save(current)
        return self.get(run_id)
