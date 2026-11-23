"""Corpus-wide AI proposals and explicitly human-approved importance targets.

This release is separate from the historical eight-class pair annotation pipeline.
No workbook edit changes app weights or trains a model automatically.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

from trialign.agents.hooks import RuntimeBudget, normalized
from trialign.agents.importance import RUBRIC, RUBRIC_VERSION, propose_importance
from trialign.data.partitions import load_partition_release, sha
from trialign.data.paths import PROJECT_ROOT, data_path
from trialign.runtime.catalog import Catalog
from trialign.tools.structured import source_text

SCHEMA = "importance-review-1"
DEFAULT_DIRECTORY = Path("data/working/importance_proposals_v1")
DEFAULT_WORKBOOK = Path("data/current/reviews/criterion_importance_review.xlsx")
HEADERS = [
    "Criterion ID",
    "Trial ID",
    "Clinical concept",
    "Role",
    "Criterion source text",
    "AI importance",
    "AI rank",
    "AI rationale",
    "AI source quote",
    "Proposal status",
    "Final importance",
    "Final rank (optional)",
    "Human decision",
    "Human reviewer",
    "Human rationale",
    "Human source quote",
    "Review date",
    "Frozen split",
    "Review mode",
    "Source fingerprint",
    "Proposal ID",
    "Rubric version",
]
DECISIONS = ["Approve", "Correct", "Reviewed independently", "Needs context", "Exclude"]
HUMAN_FIELDS = HEADERS[10:17]


class RateLimitedImportanceProvider:
    """Retry the same offline request, never restart a whole trial for a temporary 429."""

    def __init__(self, provider, budget, emit):
        self.provider, self.budget, self.emit = provider, budget, emit

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def generate(self, *args, **kwargs):
        for attempt in range(3):
            self.budget.check()
            kwargs["timeout_seconds"] = min(
                kwargs.get("timeout_seconds", 120), self.budget.remaining_seconds
            )
            try:
                return self.provider.generate(*args, **kwargs)
            except Exception as exc:
                kind, code = type(exc).__name__, getattr(exc, "code", None)
                permanent = code in {
                    "insufficient_quota",
                    "billing_hard_limit_reached",
                    "credit_balance_exhausted",
                }
                if permanent or kind in {"AuthenticationError", "PermissionDeniedError"}:
                    self.budget.cancelled.set()
                    raise
                if kind != "RateLimitError":
                    raise
                if attempt == 2:
                    self.budget.cancelled.set()
                    raise
                response = getattr(exc, "response", None)
                raw = getattr(response, "headers", {}).get("retry-after")
                try:
                    delay = max(1, min(60, float(raw))) if raw else 45
                except (TypeError, ValueError):
                    delay = 45
                delay = min(delay, self.budget.remaining_seconds)
                self.emit(
                    "importance.provider.waiting",
                    {
                        "retry": attempt + 1,
                        "seconds": delay,
                        "error_code": code,
                    },
                )
                if self.budget.cancelled.wait(delay):
                    self.budget.check()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def load_context(root):
    root = Path(root)
    catalog = Catalog(root)
    if not catalog.records:
        raise ValueError("The frozen criterion corpus is missing.")
    partitions = load_partition_release(root)
    records = sorted(catalog.records.values(), key=lambda r: (r.trial_id, r.criterion_id))
    if set(partitions["assignments"]) != {r.trial_id for r in records}:
        raise ValueError("Frozen partition IDs do not match the corpus.")
    fingerprints = {r.criterion_id: digest(r.model_dump(mode="json")) for r in records}
    # Whole-trial blind review keeps rank judgments independent of visible AI rankings.
    blind = set()
    for split in sorted(set(partitions["assignments"].values())):
        trials = sorted(
            (t for t, s in partitions["assignments"].items() if s == split),
            key=lambda t: digest([SCHEMA, "blind-trial", t]),
        )
        blind.update(trials[: max(1, math.ceil(len(trials) * 0.1))])
    provenance = {
        "schema_version": SCHEMA,
        "corpus_sha256": sha(root / "data/current/corpus/trial100_v1.parquet"),
        "partitions_sha256": sha(root / "data/current/support/partitions_v1/partitions.json"),
        "source_context_sha256": digest(fingerprints),
        "titles_sha256": digest(catalog.titles),
        "rubric_version": RUBRIC_VERSION,
        "rubric_sha256": digest(RUBRIC),
        "blind_trial_ids": sorted(blind),
        "criteria": len(records),
        "trials": len(partitions["assignments"]),
    }
    return {
        "records": records,
        "titles": catalog.titles,
        "assignments": partitions["assignments"],
        "fingerprints": fingerprints,
        "provenance": provenance,
    }


def prepare(root, directory):
    directory = data_path(root, directory)
    context = load_context(root)
    path = Path(directory) / "manifest.json"
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["inputs"] != context["provenance"]:
            raise ValueError("Proposal inputs/rubric changed. Use a new versioned directory.")
    else:
        atomic_json(path, {"inputs": context["provenance"], "created_at": now()})
    return context


def read_proposals(directory, context):
    directory = data_path(PROJECT_ROOT, directory)
    results = {}
    for trial in context["assignments"]:
        path = Path(directory) / "trials" / f"{trial}.json"
        if path.exists():
            result = json.loads(path.read_text())
            expected = digest([context["provenance"], trial])
            if result.get("input_id") != expected:
                raise ValueError(f"Stale proposal context for {trial}.")
            if result.get("proposal_id") != digest(result.get("assessment", {})):
                raise ValueError(f"Proposal checkpoint was modified for {trial}.")
            results[trial] = result
    return results


def run_proposals(
    root,
    directory,
    provider,
    *,
    trial_ids=None,
    max_trials=None,
    retry_failed=False,
    request_timeout_seconds=120,
    trial_seconds=1800,
    value_batch_size=20,
    emit=None,
    workers=1,
    provider_factory=None,
):
    """Checkpoint each trial; reruns skip successful trials and retain failed evidence."""
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock

    directory = data_path(root, directory)
    if workers < 1 or (workers > 1 and provider_factory is None):
        raise ValueError("Parallel workers require a separate provider factory.")
    emit = emit or (lambda event, data: None)
    context = prepare(root, directory)
    grouped = defaultdict(list)
    for row in context["records"]:
        grouped[row.trial_id].append(row)
    selected = sorted(set(trial_ids or grouped))
    if set(selected) - set(grouped):
        raise ValueError("Requested trial IDs are not in the frozen corpus.")
    attempted = 0
    progress_lock, stop = Lock(), Event()
    with (Path(directory) / ".worker.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another importance worker is using this directory.") from exc
        existing = read_proposals(directory, context)
        selected = [
            t
            for t in selected
            if not existing.get(t) or (retry_failed and existing[t]["status"] != "proposed")
        ]
        if max_trials is not None:
            selected = selected[:max_trials]
        configurations = {
            "requested_model": provider.model,
            "provider_version": provider.version,
            "value_batch_size": value_batch_size,
        }
        config_path = Path(directory) / "configuration.json"
        if config_path.exists() and json.loads(config_path.read_text()) != configurations:
            raise ValueError("Model/batch configuration changed. Use a new proposal directory.")
        atomic_json(config_path, configurations)

        def work(trial):
            nonlocal attempted
            if stop.is_set():
                return
            local_provider = provider_factory() if provider_factory else provider
            prior = existing.get(trial)
            with progress_lock:
                attempted += 1
            rows = grouped[trial]
            before = len(local_provider.usage_ledger)
            budget = RuntimeBudget(max_model_calls=None, max_seconds=trial_seconds, cancelled=stop)
            path = Path(directory) / "trials" / f"{trial}.json"
            result = {
                "trial_id": trial,
                "input_id": digest([context["provenance"], trial]),
                "status": "running",
                "started_at": now(),
                "requested_model": local_provider.model,
                "provider_version": local_provider.version,
                "request_timeout_seconds": request_timeout_seconds,
                "value_batch_size": value_batch_size,
                "attempt": (prior or {}).get("attempt", 0) + 1,
            }
            if prior:
                atomic_json(
                    Path(directory) / "attempts" / f"{trial}_{prior['attempt']}.json", prior
                )
            events = []

            def event(kind, data):
                entry = {"time": now(), "event": kind, "data": data}
                events.append(entry)
                with progress_lock:
                    with (Path(directory) / "progress.jsonl").open("a") as handle:
                        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    emit(kind, data)

            event("importance.trial.started", {"trial": trial, "criteria": len(rows)})
            local_provider = RateLimitedImportanceProvider(local_provider, budget, event)
            assessment = {}
            interrupted = False
            try:
                assessment = propose_importance(
                    rows,
                    context["titles"].get(trial, trial),
                    local_provider,
                    budget,
                    event,
                    request_timeout_seconds=request_timeout_seconds,
                    value_batch_size=value_batch_size,
                )
                result["status"] = "proposed"
            except KeyboardInterrupt:
                result.update(status="interrupted", error_type="KeyboardInterrupt")
                interrupted = True
            except Exception as exc:
                # Provider responses may contain source material or credentials; store type only.
                result.update(
                    status="failed",
                    error_type=type(exc).__name__,
                    error_code=getattr(exc, "code", None),
                )
            result.update(
                assessment=assessment,
                proposal_id=digest(assessment),
                finished_at=now(),
                elapsed_seconds=round(trial_seconds - budget.remaining_seconds, 3),
                usage_ledger=local_provider.usage_ledger[before:],
                events=events,
            )
            atomic_json(path, result)
            event(
                "importance.trial.completed",
                {
                    "trial": trial,
                    "status": result["status"],
                    "attempted": attempted,
                    "elapsed_seconds": result["elapsed_seconds"],
                },
            )
            if interrupted:
                stop.set()

        if workers == 1:
            for trial in selected:
                work(trial)
                if stop.is_set():
                    break
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                list(pool.map(work, selected))
            except KeyboardInterrupt:
                stop.set()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    return {
        "attempted": attempted,
        "statuses": dict(Counter(r["status"] for r in read_proposals(directory, context).values())),
    }


def review_payload(root, directory):
    directory = data_path(root, directory)
    context = prepare(root, directory)
    proposals = read_proposals(directory, context)
    blind = set(context["provenance"]["blind_trial_ids"])
    exposure_file = Path(directory) / "ai_prefill_exposure.json"
    exposed = json.loads(exposure_file.read_text()) if exposure_file.exists() else {}
    if any(context["fingerprints"].get(id) != fingerprint for id, fingerprint in exposed.items()):
        raise ValueError("AI-prefill exposure source fingerprints changed.")
    rows, sources, trials = [], [], []
    grouped = defaultdict(list)
    for r in context["records"]:
        grouped[r.trial_id].append(r)
        result = proposals.get(r.trial_id, {})
        item = result.get("assessment", {}).get("weights", {}).get(r.criterion_id, {})
        hidden = r.trial_id in blind
        independent = hidden and r.criterion_id not in exposed
        status = result.get("status", "Not generated")
        if status == "failed":
            status = "Failed: " + str(
                result.get("error_code") or result.get("error_type", "unknown")
            )
        if item.get("validation_issues"):
            status = "Needs source review: " + "; ".join(item["validation_issues"])
        if hidden:
            status = (
                "Hidden for independent review"
                if independent
                else "Earlier proposal hidden; AI-prefilled draft visible"
            )
        rows.append(
            [
                r.criterion_id,
                r.trial_id,
                r.entity,
                r.criterion_type,
                r.source,
                None if hidden else item.get("importance"),
                None if hidden else item.get("rank"),
                None if hidden else item.get("rationale"),
                None if hidden else item.get("quote"),
                status,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                context["assignments"][r.trial_id],
                "Independent" if independent else "AI-assisted",
                context["fingerprints"][r.criterion_id],
                result.get("proposal_id", "Not generated"),
                RUBRIC_VERSION,
            ]
        )
        sources.append(
            [
                r.criterion_id,
                r.trial_id,
                context["titles"].get(r.trial_id, r.trial_id),
                r.entity,
                r.criterion_type,
                r.source,
                r.parent_statement,
                getattr(r, "governing_context", None),
                r.surrounding_context,
                getattr(r, "retrieved_context", None),
                r.logical_operator,
                r.qualifier,
                r.temporal,
                json.dumps(r.model_dump(mode="json"), ensure_ascii=False),
                r.source_uri,
                r.source_version,
                "; ".join(getattr(r, "source_quality_issues", [])),
            ]
        )
    for trial, members in grouped.items():
        result = proposals.get(trial, {})
        usage = result.get("usage_ledger", [])
        trials.append(
            [
                trial,
                context["titles"].get(trial, trial),
                len(members),
                context["assignments"][trial],
                "Independent"
                if trial in blind and not any(r.criterion_id in exposed for r in members)
                else "AI-assisted",
                result.get("status", "Not generated"),
                ": ".join(
                    str(x) for x in [result.get("error_type"), result.get("error_code")] if x
                ),
                result.get("requested_model"),
                ", ".join(sorted({e["resolved_model"] for e in usage if e.get("resolved_model")})),
                result.get("elapsed_seconds"),
                len(usage),
                sum((e.get("usage") or {}).get("input_tokens", 0) for e in usage),
                sum((e.get("usage") or {}).get("output_tokens", 0) for e in usage),
            ]
        )
    return {
        "inputs": context["provenance"],
        "headers": HEADERS,
        "rows": rows,
        "sources": sources,
        "trials": trials,
        "directory": str(Path(directory).resolve()),
        "guide": [
            [
                "Purpose",
                "Review criterion importance for all frozen criteria. AI proposals are "
                "drafts. Human decisions are required before supervised learning.",
            ],
            [
                "Generation snapshot",
                f"{sum(p['status'] == 'proposed' for p in proposals.values())} of "
                f"{len(grouped)} trials have generated draft assessments. "
                "Failed or unavailable numerical values remain blank. "
                "Trial context records failures and API metadata; a completed draft is not "
                "a human-approved clinical label.",
            ],
            [
                "Before entering reviews",
                "Finish pending AI generation before starting final annotation. "
                "If reviewing an incomplete snapshot now, preserve its checkpoint directory "
                "and workbook as that version. Regeneration refuses to overwrite human inputs; "
                "a later proposal batch needs a separate output and revalidated provenance.",
            ],
            [
                "Working question",
                "If this requirement were removed, how meaningfully would the intended "
                "clinical population, treatment suitability, or safety requirements change?",
            ],
            ["Rubric version", RUBRIC_VERSION],
            [
                "Research anchors",
                "Continuous 0–1. Near 0: negligible clinical eligibility relevance in "
                "context. Around 0.5: meaningful secondary requirement. Near 1: central "
                "population, treatment-suitability, or safety requirement. These are "
                "provisional anchors, not five classes or a validated scale.",
            ],
            [
                "What importance means",
                "Apply the same rubric to every criterion in its own trial context. A match "
                "or assignment gap does not determine importance. Importance does not "
                "estimate excluded patient counts or illness severity.",
            ],
            [
                "Start with a pilot",
                "Review a few training trials, record disagreements, and refine the rubric on"
                " development data. Then generate a new versioned proposal release if the "
                "rubric changes. Freeze rubric/prompts before held-out review.",
            ],
            [
                "What to fill",
                "Complete Final importance, Human decision, Human reviewer, Human rationale, "
                "Human source quote, and Review date. Final rank is optional; 1 means most "
                "important and ties are allowed. Review full trial context and source "
                "records.",
            ],
            [
                "Approve or correct",
                "Approve requires a final score exactly equal to the visible AI score. "
                "Correct records a different final score. Both require your own source-"
                "grounded rationale. Do not mark a proposal approved without examining it.",
            ],
            [
                "Independent subset",
                (
                    "The original packet hid proposals for a deterministic trial subset. "
                    "AI-prefilled rows are now AI-assisted, even when the earlier proposals "
                    "remain hidden. Do not use Reviewed independently for exposed rows. A future "
                    "blind packet needs all AI drafts hidden and an unexposed human reviewer."
                    if exposed
                    else "A deterministic 10% of trials per partition, rounded up, have all AI "
                    "proposals hidden. Review these before opening checkpoint files or viewing "
                    "model suggestions. Use Reviewed independently. This subset estimates "
                    "anchoring; it is not itself a new test split."
                ),
            ],
            [
                "Unknown versus zero",
                "Leave Final importance blank and select Needs context if uncertain. Zero is "
                "a substantive judgment. Exclude requires a reviewer, date, and reason. Do "
                "not assign a midpoint to missing evidence.",
            ],
            [
                "Sources",
                "Criterion sources contains full frozen and retrieved context and structured "
                "fields. Shared parent text can contain multiple different requirements. "
                "Preserve inclusion/exclusion, AND/OR, timing, negation, and exceptions. "
                "For very long context, expand the formula bar beyond the maximum row height.",
            ],
            [
                "Review date",
                "Enter a real Excel date or YYYY-MM-DD. Final source quote must be an exact "
                "substring of the supplied source/context. Do not edit source IDs, "
                "fingerprints, split, or proposal provenance.",
            ],
            [
                "Second review",
                "Use a separate copy for an independent second reviewer. Preserve both "
                "originals and an adjudication record. This first-release importer does not "
                "automatically reconcile multiple reviewers or establish reviewer expertise.",
            ],
            [
                "Training boundary",
                "The release command emits human-reviewed records separated by frozen split. "
                "Quarantine records are excluded from learning. Proposal-only, uncertain, "
                "excluded, and independently unreviewed records never become training "
                "targets.",
            ],
            [
                "Remaining work",
                "A trained importance regressor, held-out clinical validation, and automatic "
                "application import are not implemented by this workbook. Old eight-class "
                "pair labels are not importance scores.",
            ],
            [
                "Scope",
                "This workbook is criterion-level importance review, not 4,950 trial-pair "
                "reviews. Pair agreement and verification of unmatchedness require separate "
                "judgments.",
            ],
            ["Corpus SHA-256", context["provenance"]["corpus_sha256"]],
            ["Partitions SHA-256", context["provenance"]["partitions_sha256"]],
            ["Rubric SHA-256", context["provenance"]["rubric_sha256"]],
            ["Proposal checkpoint directory", str(Path(directory).resolve())],
            *(
                [
                    [
                        "AI draft prefill",
                        "Final score, optional rank, rationale, quote and date were "
                        "prefilled by a separate source-only AI assessment. The date is AI "
                        "preparation "
                        "date until a human reviews it. Human decision and reviewer remain blank. "
                        "Prefilled rows are AI-assisted, including previously blinded rows; "
                        "they cannot be claimed as independent human judgments. Review and "
                        "replace the draft fields "
                        "as needed before approving.",
                    ]
                ]
                if exposed
                else []
            ),
        ],
    }


def inspect_review(root, directory, workbook):
    """Read-only import. Never substitutes an AI proposal for a human decision."""
    from openpyxl import load_workbook

    from trialign.data.importance_workbook import workbook_layout

    directory, workbook = data_path(root, directory), data_path(root, workbook)
    payload = review_payload(root, directory)
    expected = {row[0]: row for row in payload["rows"]}
    context = load_context(root)
    records = {r.criterion_id: r for r in context["records"]}
    wb = load_workbook(workbook, data_only=False)
    if "Importance review" not in wb.sheetnames:
        raise ValueError(
            "Workbook has no Importance review sheet. Rebuild it with importance-workbook."
        )
    sheet = wb["Importance review"]
    if list(next(sheet.values)) != HEADERS:
        raise ValueError("Importance review column schema changed.")
    errors, pending, approved, excluded, seen = [], [], [], [], set()
    # The reviewer reads these cells; validate them as well as the main row provenance.
    for spec in workbook_layout(payload)[1:]:
        name, data = spec["name"], spec["rows"]
        if name not in wb.sheetnames:
            errors.append(f"Missing {name} sheet.")
            continue
        observed = list(wb[name].values)

        def normalize(row):
            return ["" if v is None else v for v in row]

        expected_rows = {row[0]: normalize(row) for row in data}
        actual_rows = {row[0]: normalize(row) for row in observed[1:]}
        if (
            list(observed[0]) != spec["headers"]
            or len(observed) - 1 != len(data)
            or actual_rows != expected_rows
        ):
            errors.append(f"{name}: source/context or proposal metadata changed.")
    immutable = [*range(10), *range(17, len(HEADERS))]
    for line, values in enumerate(sheet.iter_rows(min_row=2), 2):
        row = [c.value for c in values]
        if not any(v is not None for v in row):
            continue
        id = row[0]
        prefix = f"Row {line}: "
        if id not in expected or id in seen:
            errors.append(prefix + "unknown or duplicate criterion ID")
            continue
        seen.add(id)
        if any(c.data_type == "f" for c in values):
            errors.append(prefix + "formulas are not valid source or review inputs")
            continue
        if any(
            (row[i] if row[i] is not None else "")
            != (expected[id][i] if expected[id][i] is not None else "")
            for i in immutable
        ):
            errors.append(prefix + "source, proposal, rubric or partition provenance was modified")
            continue
        score, rank, decision, reviewer, reason, quote, reviewed = row[10:17]
        if decision in (None, "", "Needs context"):
            pending.append(id)
            continue
        if decision not in DECISIONS:
            errors.append(prefix + "invalid human decision")
            continue
        if not all(isinstance(v, str) and v.strip() for v in (reviewer, reason)):
            errors.append(prefix + "human reviewer and rationale required")
            continue
        if reviewer.strip().casefold() in {
            "ai",
            "assistant",
            "openai",
            "gpt",
            "chatgpt",
            "model",
            "codex",
        }:
            errors.append(prefix + "model identities cannot approve human labels")
            continue
        try:
            reviewed = reviewed.date() if isinstance(reviewed, datetime) else reviewed
            if not isinstance(reviewed, date):
                reviewed = date.fromisoformat(str(reviewed))
        except (TypeError, ValueError):
            errors.append(prefix + "valid human review date required")
            continue
        if reviewed > datetime.now(UTC).date():
            errors.append(prefix + "review date is in the future")
            continue
        if decision == "Exclude":
            excluded.append(id)
            continue
        if (
            isinstance(score, bool)
            or not isinstance(score, (float, int))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            errors.append(prefix + "explicit finite Final importance from 0 to 1 required")
            continue
        if rank is not None and (
            isinstance(rank, bool)
            or not isinstance(rank, (int, float))
            or not math.isfinite(rank)
            or rank < 1
            or rank != int(rank)
        ):
            errors.append(prefix + "rank must be a positive whole number or blank")
            continue
        if (
            not isinstance(quote, str)
            or len(quote.strip()) < 3
            or normalized(quote) not in normalized(source_text(records[id]))
        ):
            errors.append(prefix + "human quote must be an exact source/context span")
            continue
        independent = row[18] == "Independent"
        if independent != (decision == "Reviewed independently"):
            errors.append(prefix + "decision does not match independent/AI-assisted review mode")
            continue
        if decision == "Approve" and (row[5] is None or score != row[5]):
            errors.append(prefix + "Approve requires the visible AI score; use Correct otherwise")
            continue
        if decision == "Correct" and row[5] is not None and score == row[5]:
            errors.append(prefix + "unchanged score must be Approve")
            continue
        approved.append(
            {
                "criterion_id": id,
                "trial_id": row[1],
                "importance": score,
                "rank": rank,
                "reviewer": reviewer.strip(),
                "rationale": reason,
                "quote": quote,
                "review_date": reviewed.isoformat(),
                "decision": decision,
                "split": row[17],
                "review_mode": row[18],
                "source_fingerprint": row[19],
                "proposal_id": row[20],
                "rubric_version": RUBRIC_VERSION,
                "ai_importance": row[5],
            }
        )
    if seen != set(expected):
        errors.append(f"Workbook omits {len(set(expected) - seen)} frozen criteria.")
    by_trial = defaultdict(list)
    for row in approved:
        by_trial[row["trial_id"]].append(row)
    totals = Counter(r.trial_id for r in records.values())
    for trial, values in by_trial.items():
        if len(values) == totals[trial] and not any(v["importance"] > 0 for v in values):
            errors.append(f"{trial}: all-zero trial importance is undefined for scoring")
        ranked = sorted((v for v in values if v["rank"] is not None), key=lambda v: v["rank"])
        for first, second in zip(ranked, ranked[1:], strict=False):
            if first["importance"] < second["importance"] or (
                first["rank"] == second["rank"] and first["importance"] != second["importance"]
            ):
                errors.append(f"{trial}: final ranks conflict with final numerical values")
                break
    return {
        "inputs": payload["inputs"],
        "approved": approved,
        "pending": pending,
        "excluded": excluded,
        "errors": errors,
        "rows": len(seen),
        "approved_by_split": dict(Counter(r["split"] for r in approved)),
    }


def release_review(
    root, directory, workbook, output, *, approve_research_use=False, allow_partial=False
):
    directory, workbook = data_path(root, directory), data_path(root, workbook)
    if not approve_research_use:
        raise ValueError("Human release requires --approve-research-use.")
    report = inspect_review(root, directory, workbook)
    if report["errors"] or (report["pending"] and not allow_partial):
        raise ValueError(
            f"Release blocked: {len(report['errors'])} errors and "
            f"{len(report['pending'])} pending rows. Run importance-check."
        )
    if not any(r["split"] == "train" for r in report["approved"]):
        raise ValueError("No approved training labels to release.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split in ("train", "validation", "test"):
        path = output / f"{split}.jsonl"
        labels = [r for r in report["approved"] if r["split"] == split]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels))
        files[path.name] = sha(path)
    manifest = {
        "schema_version": SCHEMA,
        "status": "human_reviewed_research_release",
        "approved_for_research_training": True,
        "created_at": now(),
        "inputs": report["inputs"],
        "workbook_sha256": sha(workbook),
        "counts": report["approved_by_split"],
        "pending_or_excluded": len(report["pending"]) + len(report["excluded"]),
        "pending": len(report["pending"]),
        "excluded": len(report["excluded"]),
        "quarantine_excluded": sum(r["split"] == "quarantine" for r in report["approved"]),
        "files": files,
        "target": "criterion_importance_continuous",
        "clinical_validation": "not_established",
        "automatic_model_training": False,
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest
