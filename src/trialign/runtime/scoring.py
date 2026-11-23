"""Importance-weighted trial scoring, contract trial-score-2 (not population overlap)."""

from __future__ import annotations

import math

VERSION = "trial-score-2"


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
    if importance not in {"equal", "llm_two_layer", "manual"}:
        raise ValueError("Choose equal, manual, or llm_two_layer importance.")
    return {"version": VERSION, "importance": importance, "unmatched_penalty": penalty}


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
                "llm_two_layer",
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
    weights = {r["criterion_id"]: r["estimated_importance"] for r in importance}
    denominator = sum(weights.values())
    if denominator <= 0:
        result["message"] = "All importance weights are zero; at least one must be positive."
        return result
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
        unit["importance_values"] = [
            next(r for r in importance if r["criterion_id"] == id) for id in unit["criterion_ids"]
        ]
        factor = 100 * unit["weight"] / denominator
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
            uncertain=uncertain,
            contribution=factor * (estimated - 0.5),
            lower_contribution=factor * (lo - 0.5),
            upper_contribution=factor * (hi - 0.5),
        )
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
        importance=importance,
        unassessed_importance=unknown_importance,
        duplicate_aliases={k: v for k, v in aliases.items() if k != v},
        raw_criterion_count=len(job.get("criteria_a", [])) + len(job.get("criteria_b", [])),
        uncertain_mass=uncertain_mass,
        assessed_mass=n - uncertain_mass,
        message=(
            "Importance-weighted eligibility-rule similarity. Matched agreement and unmatched "
            "differences contribute using their criterion importance. "
            + (
                f"{unknown_importance} importance weights are missing: those use an explicit "
                "equal-weight fallback for the estimate, with conservative score bounds 0–100. "
                if unknown_importance
                else ""
            )
            + "Unresolved matched agreement uses a 0.5 placeholder. Assignment gaps are "
            "unverified; bounds are not confidence intervals. Exact repeated records "
            "are counted once; distinct atomic concepts sharing prose are preserved."
        ),
    )
    return result
