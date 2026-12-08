"""Importance-weighted trial scoring, contract trial-score-3 (not population overlap)."""

from __future__ import annotations

import math

VERSION = "trial-score-3"


def weighting_comparison(job):
    """Isolate weighting while retaining identical assignments and agreement evidence."""
    weighted = trial_score(job)
    equal_job = {
        **job,
        "scoring_settings": {**weighted["settings"], "importance": "equal"},
        # Human importance overrides otherwise take precedence even in equal mode.
        # Remove them only from this derived comparison, never the saved run.
        "importance_reviews": {},
    }
    equal = trial_score(equal_job)
    delta = (
        weighted["estimate"] - equal["estimate"]
        if weighted["estimate"] is not None and equal["estimate"] is not None
        else None
    )
    return {
        "equal": {k: equal[k] for k in ("estimate", "lower", "upper", "status")},
        "configured": {k: weighted[k] for k in ("estimate", "lower", "upper", "status")},
        "difference_points": delta,
        "importance_mode": weighted["settings"]["importance"],
        "unassessed_importance": weighted.get("unassessed_importance", 0),
        "interpretation": (
            "Same matches, agreement judgments and unmatched penalty; only importance changes. "
            "A score change demonstrates sensitivity to weighting, not clinical improvement. "
            "Ranges reflect unresolved evidence, not statistical confidence intervals."
        ),
    }


def scoring_settings(raw=None):
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValueError("Scoring settings must be an object.")
    penalty = raw.get("unmatched_penalty", 1.0)
    if isinstance(penalty, bool):
        raise ValueError("Unmatched penalty must be a number between 0 and 1.")
    penalty = float(penalty)
    if not math.isfinite(penalty) or not 0 <= penalty <= 1:
        raise ValueError("Unmatched penalty must be between 0 and 1.")
    importance = raw.get("importance", "llm_two_layer")
    if importance not in {"equal", "llm_two_layer", "manual", "trained_mpnet", "trained_tfidf"}:
        raise ValueError(
            "Choose equal, manual, llm_two_layer, trained_mpnet or trained_tfidf importance."
        )
    return {"version": VERSION, "importance": importance, "unmatched_penalty": penalty,
            "normalization": "within_trial_equal_trial"}


def trial_score(job):
    """Return a deterministic view; never rewrite historical evidence or infer partial scores."""
    from trialign.runtime.criterion_units import canonical_records

    # Historical runs retain their equal-weight interpretation unless explicitly rerun.
    settings = scoring_settings(job.get("scoring_settings") or {"importance": "equal"})
    a_rows, a_alias = canonical_records(job.get("criteria_a", []))
    b_rows, b_alias = canonical_records(job.get("criteria_b", []))
    aliases = {**a_alias, **b_alias}
    rows = a_rows + b_rows
    result = {
        "version": VERSION,
        "settings": settings,
        "reference": 50.0,
        "status": "unavailable",
        "estimate": None,
        "lower": None,
        "upper": None,
        "contributions": [],
        "message": "",
        "reviewed_units": 0,
    }
    if job.get("retrieval_pending"):
        result["message"] = "Waiting for candidate assignment; no score yet."
        return result
    ids = [r["criterion_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        result["message"] = "Scoring requires nonempty inputs with unique criterion IDs."
        return result
    a_ids, b_ids = set(a_alias), set(b_alias)
    used = set()
    candidates = []
    # Exact repeated records share a scored requirement. Distinct concepts sharing
    # one source sentence remain separate because entity/fields are part of identity.
    decisions_raw = {(r["criterion_a_id"], r["criterion_b_id"]): r for r in job.get("results", [])}
    decisions = {}
    for c in sorted(
        job.get("candidates", []), key=lambda c: (-c.get("retrieval_score", 0), c["a"], c["b"])
    ):
        if c["a"] not in a_ids or c["b"] not in b_ids:
            result["message"] = "Invalid counterpart IDs in saved run; rerun comparison."
            return result
        left, right = aliases[c["a"]], aliases[c["b"]]
        if left in used or right in used:
            continue  # exact aliases or historical reused rows never add mass twice
        used.update((left, right))
        candidates.append({**c, "a": left, "b": right})
        decisions[left, right] = decisions_raw.get((c["a"], c["b"]), {})
    records = {r["criterion_id"]: r for r in rows}
    reviews = job.get("score_reviews", {})
    units = []
    for c in candidates:
        pair = decisions.get((c["a"], c["b"]), {})
        q, method, reason = None, "unresolved", "Unexamined or unresolved counterpart."
        history = job.get("reviews", {}).get(pair.get("pair_id"), [])
        label = history[-1].get("final_label") if history else pair.get("label")
        eligible = bool(history) or (pair and not pair.get("should_escalate", True))
        # Only logical endpoints have a defined numeric interpretation without new labels.
        if eligible and label in {"equivalent", "contradictory_or_disjoint"}:
            q = 1.0 if label == "equivalent" else 0.0
            method = "human_relationship_endpoint" if history else "supported_relationship_endpoint"
            reason = (
                "Logical agreement endpoint; no conversion of intermediate relationship labels."
            )
        if not history and eligible and pair.get("agreement_score", {}).get("accepted"):
            value = pair["agreement_score"]
            q, method, reason = (
                value["agreement"],
                ("exact_agreement" if pair.get("route") == "exact_agreement" else "llm_proposal"),
                value["rationale"],
            )
        units.append(
            {
                "unit_id": "match:" + c["a"] + ":" + c["b"],
                "criterion_ids": [c["a"], c["b"]],
                "pair_id": pair.get("pair_id"),
                "relationship_review_count": len(history),
                "kind": "matched",
                "mass": 2,
                "agreement": q,
                "method": method,
                "reason": reason,
            }
        )
    for side in ("a", "b"):
        for row in a_rows if side == "a" else b_rows:
            if row["criterion_id"] in used:
                continue
            quality = row.get("source_quality_issues") or row.get("role_unspecified")
            units.append(
                {
                    "unit_id": "unmatched:" + row["criterion_id"],
                    "criterion_ids": [row["criterion_id"]],
                    "pair_id": None,
                    "kind": "unmatched",
                    "side": side.upper(),
                    "mass": 1,
                    "agreement": None if quality else 1 - settings["unmatched_penalty"],
                    "method": "unresolved" if quality else "assignment_gap",
                    "reason": (
                        "No counterpart assigned; an operational penalty, "
                        "not verified protocol absence."
                    ),
                }
            )
    n = len(rows)
    importance = []
    for row in rows:
        id = row["criterion_id"]
        review = (job.get("importance_reviews", {}).get(id) or [None])[-1]
        proposal = job.get("criterion_importance", {}).get(id, {})
        if review:
            value, method, reason = review["importance"], "human_importance", review["rationale"]
        elif settings["importance"] == "equal":
            value, method, reason = 1.0, "equal_baseline", "Explicit equal-importance baseline."
        else:
            value, method, reason = (
                proposal.get("importance"),
                proposal.get("method", "llm_two_layer"),
                proposal.get("rationale", "Importance not assessed; equal-weight fallback only."),
            )
        known = value is not None
        importance.append(
            {
                "criterion_id": id,
                "trial_id": row.get("trial_id"),
                "side": "A" if row["criterion_id"] in a_alias.values() else "B",
                "source": row["source"],
                "entity": row.get("entity", "Criterion"),
                "importance": value,
                "estimated_importance": value if known else 1.0,
                "method": method if known else "unresolved_equal_fallback",
                "rationale": reason,
                "rank": proposal.get("rank"),
                "quote": proposal.get("quote", ""),
                "human_reviewed": bool(review),
            }
        )
    # Current ranks follow effective scores, including reviews; preserve proposal ranks separately.
    for side in ("A", "B"):
        scoped = [r for r in importance if r["side"] == side]
        ranked = [
            r for r in scoped if r["importance"] is not None and r["method"] != "equal_baseline"
        ]
        levels = {
            value: index + 1
            for index, value in enumerate(sorted({r["importance"] for r in ranked}, reverse=True))
        }
        for row in scoped:
            row["current_rank"] = (
                levels.get(row["importance"]) if row["method"] != "equal_baseline" else None
            )
            row["ranked_criteria"] = len(ranked)
    raw_totals = {
        side: math.fsum(r["estimated_importance"] for r in importance if r["side"] == side)
        for side in ("A", "B")
    }
    if any(total <= 0 for total in raw_totals.values()):
        empty = ", ".join(side for side, total in raw_totals.items() if total <= 0)
        result["message"] = (
            f"Trial {empty} has no positive total importance. "
            "Each trial needs at least one positive importance value before normalization."
        )
        return result
    # Importance scores remain on their original 0--1 scale; scoring weights
    # sum to one INSIDE each trial. Each trial receives half the comparison mass.
    for row in importance:
        row["within_trial_weight"] = row["estimated_importance"] / raw_totals[row["side"]]
        row["comparison_weight"] = 0.5 * row["within_trial_weight"]
        row["comparison_share_percent"] = 100 * row["comparison_weight"]
    weights = {r["criterion_id"]: r["within_trial_weight"] for r in importance}
    denominator = 2.0  # one unit-normalized importance budget per trial
    unknown_importance = sum(r["importance"] is None for r in importance)
    low = high = estimate = 0.0
    uncertain_mass = 0
    for unit in units:
        review = (reviews.get(unit["unit_id"]) or [None])[-1]
        if review and review.get("relationship_review_count", 0) != unit.get(
            "relationship_review_count", 0
        ):
            unit["review_outdated"] = True
            review = None  # Later relationship review invalidates an older numeric judgment.
        if review:
            unit.update(
                agreement=review["agreement"], method="human_score", reason=review["rationale"]
            )
            result["reviewed_units"] += 1
        q = unit["agreement"]
        # Retrieval gaps are uncertain even when the operational estimate penalizes them.
        uncertain = q is None or unit["method"] == "assignment_gap"
        lo, hi = (0.0, 1.0) if uncertain else (q, q)
        estimated = 0.5 if q is None else q
        unit["weight"] = sum(weights[id] for id in unit["criterion_ids"])
        unit["raw_importance_weight"] = sum(
            r["estimated_importance"] for r in importance if r["criterion_id"] in unit["criterion_ids"]
        )
        unit["importance_values"] = [
            next(r for r in importance if r["criterion_id"] == id) for id in unit["criterion_ids"]
        ]
        factor = 100 * unit["weight"] / denominator
        side_weights = {
            side: sum(
                r["within_trial_weight"] for r in unit["importance_values"] if r["side"] == side
            )
            for side in ("A", "B")
        }
        low += factor * lo
        high += factor * hi
        estimate += factor * estimated
        uncertain_mass += unit["mass"] if uncertain else 0
        unit.update(
            side=unit.get("side", "BOTH"),
            trial_ids=[records[i].get("trial_id") for i in unit["criterion_ids"]],
            title=" ↔ ".join(
                records[i].get("entity") or "Criterion" for i in unit["criterion_ids"]
            ),
            sources=[records[i]["source"] for i in unit["criterion_ids"]],
            estimated_agreement=estimated,
            importance_share_percent=factor,
            similarity_credit_points=factor * estimated,
            similarity_loss_points=factor * (1 - estimated),
            loss_by_trial={
                side: 100 * side_weights[side] / denominator * (1 - estimated)
                for side in ("A", "B")
            },
            minimum_loss_points=factor * (1 - hi),
            maximum_loss_points=factor * (1 - lo),
            uncertain=uncertain,
            contribution=factor * (estimated - 0.5),
            lower_contribution=factor * (lo - 0.5),
            upper_contribution=factor * (hi - 0.5),
        )
    unmatched = [u for u in units if u["kind"] == "unmatched"]
    matched = [u for u in units if u["kind"] == "matched"]
    matched_weight = sum(u["weight"] for u in matched)
    matched_only = (
        100 * sum(u["weight"] * u["estimated_agreement"] for u in matched) / matched_weight
        if matched_weight > 0
        else None
    )
    unmatched_summary = {
        "version": "unmatched-accounting-1",
        "count": len(unmatched),
        "total_importance": sum(u["weight"] for u in unmatched),
        "importance_share_percent": sum(u["importance_share_percent"] for u in unmatched),
        "estimated_loss_points": sum(u["similarity_loss_points"] for u in unmatched),
        "minimum_loss_points": sum(u["minimum_loss_points"] for u in unmatched),
        "maximum_loss_points": sum(u["maximum_loss_points"] for u in unmatched),
        "matched_loss_points": sum(u["similarity_loss_points"] for u in matched),
        "score_ignoring_unmatched": matched_only,
        "score_including_unmatched": estimate,
        "change_from_including_unmatched": estimate - matched_only
        if matched_only is not None
        else None,
        "unverified_count": sum(u["uncertain"] for u in unmatched),
        "unassessed_severity_count": sum(
            r["importance"] is None or r["method"] == "equal_baseline"
            for u in unmatched
            for r in u["importance_values"]
        ),
        "trials": {},
        "interpretation": (
            "Each criterion retains its own importance regardless of matching. "
            "Each trial's scoring weights sum to 1 and each trial contributes 50%. "
            "Estimated loss is 50 × importance / own-trial importance total × "
            "(1 − estimated agreement). Unverified absence has a loss range. "
            "The matched-only score is a diagnostic that omits unmatched criteria, "
            "not an alternative clinical recommendation. Missing importance uses "
            "an explicit fallback; numeric loss ranges are conditional on these weights."
        ),
    }
    for side in ("A", "B"):
        group = [u for u in unmatched if u["side"] == side]
        unmatched_summary["trials"][side] = {
            "count": len(group),
            "total_importance": sum(u["weight"] for u in group),
            "importance_share_percent": sum(u["importance_share_percent"] for u in group),
            "estimated_loss_points": sum(u["similarity_loss_points"] for u in group),
            "unverified_count": sum(u["uncertain"] for u in group),
        }
    result.update(
        status="provisional"
        if uncertain_mass
        or unknown_importance
        or result["reviewed_units"] != len(units)
        or (settings["importance"] != "equal" and not all(r["human_reviewed"] for r in importance))
        else "reviewed",
        estimate=estimate,
        lower=0.0 if unknown_importance else low,
        upper=100.0 if unknown_importance else high,
        contributions=units,
        total_mass=n,
        total_weight=denominator,
        total_raw_importance=math.fsum(raw_totals.values()),
        trial_importance_totals=raw_totals,
        trial_weight_totals={
            side: math.fsum(r["within_trial_weight"] for r in importance if r["side"] == side)
            for side in ("A", "B")
        },
        trial_comparison_shares={"A": 0.5, "B": 0.5},
        trial_agreement_scores={
            side: 100 * math.fsum(
                r["within_trial_weight"] * unit["estimated_agreement"]
                for unit in units for r in unit["importance_values"] if r["side"] == side
            )
            for side in ("A", "B")
        },
        importance=importance,
        unmatched_summary=unmatched_summary,
        unassessed_importance=unknown_importance,
        duplicate_aliases={k: v for k, v in aliases.items() if k != v},
        raw_criterion_count=len(job.get("criteria_a", [])) + len(job.get("criteria_b", [])),
        uncertain_mass=uncertain_mass,
        assessed_mass=n - uncertain_mass,
        message=(
            "Within-trial weights sum to 1; Trial A and Trial B each contribute 50%. "
            "Importance-weighted eligibility-rule similarity. Matched agreement and unmatched "
            "differences contribute using their criterion importance. "
            + (
                f"{unknown_importance} importance weights are missing: those use an explicit "
                "raw-importance-1 fallback before within-trial normalization, with conservative score bounds 0–100. "
                if unknown_importance
                else ""
            )
            + "Unresolved matched agreement uses a 0.5 placeholder. Assignment gaps are "
            "unverified; bounds are not confidence intervals. Exact repeated records "
            "are counted once; distinct atomic concepts sharing prose are preserved."
        ),
    )
    return result
