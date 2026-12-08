"""Numerical contract, missing evidence, durable reviews, and independent score proposals."""

from copy import deepcopy
from io import BytesIO

import pytest
from openpyxl import load_workbook
from test_agentic_runtime import ScriptedProvider, age

from trialign.agents.contracts import Critique, Evidence
from trialign.agents.hooks import RuntimeBudget
from trialign.agents.scoring import Agreement, propose_agreement
from trialign.runtime.report import comparison_workbook
from trialign.runtime.scoring import scoring_settings, trial_score, weighting_comparison
from trialign.runtime.service import ComparisonService


def example():
    def row(id):
        return {"criterion_id": id, "source": id + " criterion", "entity": id}

    return {
        "criteria_a": [row("a1"), row("a2"), row("a3")],
        "criteria_b": [row("b1"), row("b2")],
        "candidates": [{"a": "a1", "b": "b1"}, {"a": "a2", "b": "b2"}],
        "results": [
            {
                "criterion_a_id": "a1",
                "criterion_b_id": "b1",
                "pair_id": "p1",
                "label": "equivalent",
                "should_escalate": False,
            },
            {
                "criterion_a_id": "a2",
                "criterion_b_id": "b2",
                "pair_id": "p2",
                "label": "partial_overlap",
                "should_escalate": False,
                "agreement_score": {
                    "accepted": True,
                    "agreement": 0.5,
                    "rationale": "Reviewed frame",
                },
            },
        ],
        "reviews": {},
    }


def test_worked_formula_and_exact_contribution_reconciliation():
    score = trial_score(example())
    assert score["estimate"] == 62.5
    assert (score["lower"], score["upper"]) == pytest.approx((62.5, 475 / 6))
    assert [u["contribution"] for u in score["contributions"]] == pytest.approx([125 / 6, 0, -25 / 3])
    assert 50 + sum(u["contribution"] for u in score["contributions"]) == score["estimate"]
    assert sum(u["mass"] for u in score["contributions"]) == 5


def test_weighting_comparison_holds_evidence_fixed_and_never_changes_saved_review():
    job = example()
    job["scoring_settings"] = {"importance": "manual"}
    job["criterion_importance"] = {
        row["criterion_id"]: {"importance": 0.2, "rationale": "Draft"}
        for row in job["criteria_a"] + job["criteria_b"]
    }
    job["importance_reviews"] = {
        "a3": [{"importance": 0.9, "rationale": "Important unmatched requirement"}]
    }
    before = deepcopy(job)
    comparison = weighting_comparison(job)
    assert comparison["equal"]["estimate"] == 62.5
    assert comparison["configured"]["estimate"] == pytest.approx(50 * (0.3 / 1.3 + 0.3 / 0.4))
    assert comparison["difference_points"] < 0
    assert job == before
    job["importance_reviews"]["a3"][-1]["importance"] = 0.3
    revised = weighting_comparison(job)
    assert revised["equal"] == comparison["equal"]
    assert revised["configured"]["estimate"] > comparison["configured"]["estimate"]


def test_unknown_is_not_automatic_mismatch_or_inferred_partial_score():
    job = example()
    del job["results"][1]["agreement_score"]
    score = trial_score(job)
    assert score["estimate"] == 62.5
    assert (score["lower"], score["upper"]) == pytest.approx((125 / 3, 100))
    assert score["contributions"][1]["agreement"] is None
    assert score["contributions"][1]["uncertain"]
    job["results"][0]["should_escalate"] = True
    assert trial_score(job)["assessed_mass"] == 0


def test_configurable_unmatched_penalty_changes_only_estimate_not_gap_uncertainty():
    job = example()
    job["scoring_settings"] = {"unmatched_penalty": 0.25, "importance": "equal"}
    score = trial_score(job)
    assert score["estimate"] == 75
    assert (score["lower"], score["upper"]) == pytest.approx((62.5, 475 / 6))
    assert score["contributions"][-1]["mass"] == 1
    for invalid in (-1, 2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            scoring_settings({"unmatched_penalty": invalid})


def test_human_precedence_and_unknown_human_relationship_invalidates_llm_score():
    job = example()
    job["reviews"]["p2"] = [{"final_label": "ambiguous"}]
    assert trial_score(job)["contributions"][1]["agreement"] is None
    job["score_reviews"] = {
        "match:a2:b2": [
            {"agreement": 0.8, "rationale": "new review", "relationship_review_count": 1}
        ]
    }
    assert trial_score(job)["contributions"][1]["agreement"] == 0.8
    before = deepcopy(job)
    assert trial_score(job)["estimate"] == 75
    assert job == before  # deriving a score does not mutate historical evidence


def test_symmetry_permutation_and_invalid_historical_reuse():
    job = example()
    original = trial_score(job)
    swapped = deepcopy(job)
    swapped["criteria_a"], swapped["criteria_b"] = swapped["criteria_b"], swapped["criteria_a"]
    for c in swapped["candidates"]:
        c["a"], c["b"] = c["b"], c["a"]
    for r in swapped["results"]:
        r["criterion_a_id"], r["criterion_b_id"] = r["criterion_b_id"], r["criterion_a_id"]
    assert trial_score(swapped)["estimate"] == original["estimate"]
    job["candidates"].append({"a": "a1", "b": "b2"})
    assert sum(u["mass"] for u in trial_score(job)["contributions"]) == 5
    job = example()
    job["criteria_a"].append({**job["criteria_a"][0], "criterion_id": "duplicate"})
    assert trial_score(job)["estimate"] == original["estimate"]
    assert trial_score(job)["duplicate_aliases"] == {"duplicate": "a1"}
    job["retrieval_pending"] = True
    assert trial_score(job)["estimate"] is None


def test_score_review_survives_reload_and_export(tmp_path):
    service = ComparisonService(tmp_path)
    service.catalog.add([age("A"), age("B")], origin="test")
    job = service.create(
        {"trial_a": "HARNESS-A", "trial_b": "HARNESS-B", "use_llm": False}, synchronous=True
    )
    unit = job["trial_score"]["contributions"][0]
    body = {
        "expected_revision": 0,
        "unit_id": unit["unit_id"],
        "agreement": 0.75,
        "reviewer_id": "Clinician",
        "rationale": "=Literal explanation",
    }
    reviewed = service.review_score(job["run_id"], body)
    assert reviewed["trial_score"]["estimate"] == 75
    assert reviewed["trial_score"]["status"] == "provisional"  # importance still needs review
    with pytest.raises(ValueError, match="another window"):
        service.review_score(job["run_id"], body)
    reloaded = ComparisonService(tmp_path).get(job["run_id"])
    assert reloaded["trial_score"] == reviewed["trial_score"]
    wb = load_workbook(BytesIO(comparison_workbook(reloaded)))
    assert wb["Score contributions"]["H2"].value == 25
    assert wb["Score review history"]["E2"].data_type == "s"
    assert wb["Score review history"]["E2"].value == "=Literal explanation"
    assert reloaded["reviews"] == {}  # distinct from old relationship annotations
    body["expected_revision"] = 1
    body["agreement"] = float("nan")
    with pytest.raises(ValueError):
        service.review_score(job["run_id"], body)


def test_score_critic_initial_assessment_is_blind_and_disagreement_escalates():
    a, b = age("A"), age("B", 21)

    def score(q):
        return Agreement(
            agreement=q,
            rationale="Source comparison",
            common_frame="Age in years",
            evidence=[Evidence(side="A", quote=a.source), Evidence(side="B", quote=b.source)],
        )

    provider = ScriptedProvider(
        [score(0.8), score(0.2), Critique(verdict="accept", issues=[], rationale="ok")]
    )
    result = propose_agreement(a, b, provider, RuntimeBudget(), lambda *args: None)
    assert not result["accepted"]
    assert set(provider.payloads[1]) == {"A", "B"}
    assert "judge" in provider.payloads[2]


@pytest.mark.parametrize(
    "call_limit,expected_score,status", [(3, 50, "limited"), (6, 80, "completed")]
)
def test_continuous_scoring_integrates_without_losing_pair_on_budget(
    tmp_path, call_limit, expected_score, status
):
    from trialign.agents.contracts import Judgment
    from trialign.schemas import RelationshipLabel

    a, b = age("A", temporal="at consent"), age("B", 21, temporal="at screening")
    evidence = [Evidence(side="A", quote=a.source), Evidence(side="B", quote=b.source)]
    judgment = Judgment(
        label=RelationshipLabel.A_MORE_RESTRICTIVE,
        rationale="Constructed provider response for runtime testing, not a clinical label.",
        common_frame="Constructed common frame",
        uncertainty="medium",
        assumptions=[],
        evidence=evidence,
    )
    critique = Critique(verdict="accept", issues=[], rationale="Constructed acceptance")
    agreement = Agreement(
        agreement=0.8,
        rationale="Constructed magnitude for runtime test",
        common_frame="Constructed common frame",
        evidence=evidence,
    )
    provider = ScriptedProvider([judgment, judgment, critique, agreement, agreement, critique])
    service = ComparisonService(tmp_path)
    service.catalog.add([a, b], origin="constructed integration test")
    job = service.create(
        {
            "trial_a": "HARNESS-A",
            "trial_b": "HARNESS-B",
            "use_llm": True,
            "max_model_calls": call_limit,
            "comparison_mode": "legacy_relationship",
            "scoring_settings": {"importance": "equal"},
        },
        synchronous=True,
        provider_override=provider,
    )
    assert job["status"] == status
    assert len(job["results"]) == 1
    assert job["trial_score"]["estimate"] == expected_score
    assert job["model_calls"] == call_limit
    assert service.get(job["run_id"])["trial_score"] == job["trial_score"]


def test_shared_sentence_atomic_concepts_do_not_disable_scoring():
    from trialign.runtime.criterion_units import canonical_records

    source = "Not pregnant or nursing"
    rows = [
        age("A", criterion_id="preg", source=source, entity="Pregnancy Status"),
        age("A", criterion_id="lact", source=source, entity="Lactation Status"),
    ]
    duplicate = rows[0].model_copy(update={"criterion_id": "preg-copy"})
    canonical, aliases = canonical_records([r.model_dump(mode="json") for r in [*rows, duplicate]])
    assert len(canonical) == 2
    assert aliases["preg-copy"] == "preg"
    job = {
        "criteria_a": [r.model_dump(mode="json") for r in [*rows, duplicate]],
        "criteria_b": [age("B").model_dump(mode="json")],
        "candidates": [],
        "results": [],
    }
    score = trial_score(job)
    assert score["estimate"] is not None
    assert score["total_mass"] == 3  # two concepts, not one shared sentence or three records


def test_primary_flow_ranks_then_weights_and_scores_without_directional_judgments(tmp_path):
    from trialign.agents.importance import RankGroup, Ranking, Weight, Weights

    a, b = age("A", temporal="at consent"), age("B", 21, temporal="at screening")
    extra = age(
        "A",
        criterion_id="platelets",
        entity="Platelets",
        source="Platelets >= 100000/mcL",
        value=100000,
        unit="/mcL",
    )

    def ranking(*rows):
        return Ranking(
            groups=[RankGroup(criterion_ids=[r.criterion_id]) for r in rows],
            rationale="Constructed test ranking",
        )

    def weights(*items):
        return Weights(
            weights=[
                Weight(
                    criterion_id=r.criterion_id,
                    importance=value,
                    rationale="Constructed source-based weight",
                    quote=r.source,
                )
                for r, value in items
            ]
        )

    score = Agreement(
        agreement=0.8,
        rationale="Constructed comparison magnitude",
        common_frame="Constructed source frame",
        evidence=[Evidence(side="A", quote=a.source), Evidence(side="B", quote=b.source)],
    )
    provider = ScriptedProvider(
        [
            ranking(extra, a),
            weights((extra, 0.9), (a, 0.4)),
            ranking(b),
            weights((b, 0.4)),
            score,
            score,
            Critique(verdict="accept", issues=[], rationale="Constructed review"),
        ]
    )
    service = ComparisonService(tmp_path)
    service.catalog.add([a, extra, b], origin="constructed importance test")
    job = service.create(
        {"trial_a": "HARNESS-A", "trial_b": "HARNESS-B", "use_llm": True},
        synchronous=True,
        provider_override=provider,
    )
    assert job["comparison_mode"] == "continuous_similarity"
    assert job["status"] == "completed"
    assert job["results"][0]["label"] is None  # no A/B restrictiveness output
    assert job["trial_score"]["unassessed_importance"] == 0
    assert job["trial_score"]["estimate"] == pytest.approx(50 * (0.4 / 1.3 + 1) * 0.8)
    assert provider.roles == [
        "criterion_importance_ranking",
        "criterion_importance_values",
        "criterion_importance_ranking",
        "criterion_importance_values",
        "criterion_agreement",
        "criterion_score_assessment",
        "criterion_score_critique",
    ]
    assert "ranking" in provider.payloads[1]
    assert set(provider.payloads[5]) == {"A", "B"}  # agreement critic remains blind
    unit = next(u for u in job["trial_score"]["contributions"] if u["kind"] == "unmatched")
    assert unit["weight"] == pytest.approx(0.9 / 1.3) and unit["contribution"] < 0
    updated = service.review_importance(
        job["run_id"],
        {
            "expected_revision": 0,
            "criterion_id": "platelets",
            "importance": 0.1,
            "reviewer_id": "Reviewer",
            "rationale": "Reviewed lower clinical importance",
        },
    )
    assert updated["trial_score"]["estimate"] == pytest.approx(50 * (0.4 / 0.5 + 1) * 0.8)
    reloaded = ComparisonService(tmp_path).get(job["run_id"])
    assert reloaded["trial_score"] == updated["trial_score"]
    wb = load_workbook(BytesIO(comparison_workbook(reloaded)))
    assert "Current within-trial rank" in next(wb["Criterion importance"].values)
    assert "Proposed rank" in next(wb["Criterion importance"].values)
    assert "Current within-trial rank" in next(wb["Unmatched impact"].values)
    impacts = list(wb["Unmatched impact"].values)
    assert len(impacts) == 2
    assert impacts[1][2] == "platelets"
    assert impacts[1][5] == 0.1
    assert impacts[1][9] == pytest.approx(50 * 0.1 / 0.5)
    assert wb["Importance review history"]["C2"].value == 0.1


def test_manual_importance_is_not_silently_an_llm_weight(tmp_path):
    service = ComparisonService(tmp_path)
    service.catalog.add([age("A"), age("B")], origin="manual test")
    job = service.create(
        {
            "trial_a": "HARNESS-A",
            "trial_b": "HARNESS-B",
            "use_llm": False,
            "scoring_settings": {"importance": "manual"},
        },
        synchronous=True,
    )
    assert job["trial_score"]["unassessed_importance"] == 2
    assert (job["trial_score"]["lower"], job["trial_score"]["upper"]) == (0, 100)
    assert all(r["method"] == "unresolved_equal_fallback" for r in job["trial_score"]["importance"])


def test_importance_ranking_must_cover_all_criteria_and_values_must_respect_order():
    from trialign.agents.importance import RankGroup, Ranking, Weight, Weights, propose_importance

    a = age("A")
    b = age("A", 21, criterion_id="second")
    ranking = Ranking(
        groups=[
            RankGroup(criterion_ids=[a.criterion_id]),
            RankGroup(criterion_ids=[b.criterion_id]),
        ],
        rationale="Constructed order",
    )
    values = Weights(
        weights=[
            Weight(criterion_id=a.criterion_id, importance=0.2, rationale="test", quote=a.source),
            Weight(criterion_id=b.criterion_id, importance=0.8, rationale="test", quote=b.source),
        ]
    )
    with pytest.raises(ValueError, match="ranking"):
        propose_importance(
            [a, b],
            "Test",
            ScriptedProvider([ranking, values]),
            RuntimeBudget(max_model_calls=2),
            lambda *args: None,
        )
    missing = Ranking(
        groups=[RankGroup(criterion_ids=[a.criterion_id])], rationale="Missing source"
    )
    with pytest.raises(ValueError, match="every criterion"):
        propose_importance(
            [a, b],
            "Test",
            ScriptedProvider([missing]),
            RuntimeBudget(max_model_calls=2),
            lambda *args: None,
        )


def test_shared_projection_uses_real_vectors_and_preserves_trial_provenance():
    import numpy as np

    from trialign.runtime.service import alignment_candidates

    class Encoder:
        calls = 0

        def encode(self, texts):
            self.calls += 1
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    a = [age("A", criterion_id="a1"), age("A", 19, criterion_id="a2")]
    b = [age("B", criterion_id="b1"), age("B", 19, criterion_id="b2")]
    encoder = Encoder()
    projection = {}
    alignment_candidates(a, b, encoder=encoder, projection_out=projection)
    assert encoder.calls == 1  # projection shares the already computed retrieval vectors
    points = {p["criterion_id"]: p for p in projection["points"]}
    assert set(points) == {"a1", "a2", "b1", "b2"}
    assert points["a1"]["side"] == "A" and points["b1"]["side"] == "B"
    assert points["a1"]["x"] == pytest.approx(points["b1"]["x"])
    assert points["a1"]["y"] == pytest.approx(points["b1"]["y"])
    assert all(np.isfinite([p["x"], p["y"]]).all() for p in points.values())
    again = {}
    alignment_candidates(a, b, encoder=encoder, projection_out=again)
    assert again == projection


def test_saved_map_and_backfill_preserve_evidence_and_do_not_call_llm(tmp_path):
    from trialign.runtime.storage import read_run, write_run

    service = ComparisonService(tmp_path)
    service.catalog.add([age("A"), age("B")], origin="projection fixture")
    job = service.create(
        {"trial_a": "HARNESS-A", "trial_b": "HARNESS-B", "use_llm": False}, synchronous=True
    )
    assert len(job["criterion_map"]["points"]) == 2
    original = deepcopy(job)
    stored = read_run(service.directory, job["run_id"])
    stored.pop("criterion_map")
    write_run(service.directory, stored)
    rebuilt = service.build_criterion_map(job["run_id"])
    assert len(rebuilt["criterion_map"]["points"]) == 2
    assert rebuilt["results"] == original["results"]
    assert rebuilt["reviews"] == original["reviews"]
    assert rebuilt["criterion_importance"] == original["criterion_importance"]
    assert rebuilt["model_calls"] == original["model_calls"] == 0
    assert (
        ComparisonService(tmp_path).get(job["run_id"])["criterion_map"] == rebuilt["criterion_map"]
    )


def test_compact_ranking_ids_and_one_bounded_coverage_repair():
    from trialign.agents.importance import RankGroup, Ranking, Weight, Weights, propose_importance

    a, b = age("A"), age("A", 21, criterion_id="second-long-id")
    bad = Ranking(groups=[RankGroup(criterion_ids=["C001"])], rationale="Missing one")
    repaired = Ranking(
        groups=[RankGroup(criterion_ids=["C001"]), RankGroup(criterion_ids=["C002"])],
        rationale="Both included",
    )
    weights = Weights(
        weights=[
            Weight(criterion_id="C001", importance=0.8, rationale="Source reason", quote=a.source),
            Weight(criterion_id="C002", importance=0.4, rationale="Source reason", quote=b.source),
        ]
    )
    provider = ScriptedProvider([bad, repaired, weights])
    events = []
    result = propose_importance(
        [a, b],
        "Test",
        provider,
        RuntimeBudget(max_model_calls=3),
        lambda stage, data: events.append(stage),
    )
    assert set(result["weights"]) == {a.criterion_id, b.criterion_id}
    assert provider.payloads[0]["criteria"][0]["criterion_id"] == "C001"
    assert provider.payloads[1]["repair_feedback"]
    assert provider.payloads[2]["ranking"]["groups"][0]["criterion_ids"] == ["C001"]
    assert "importance.ranking.repair" in events
    assert result["weights"][a.criterion_id]["importance"] == 0.8


def test_unmatched_and_matched_severities_identify_their_trial():
    job = example()
    for side in ("a", "b"):
        for row in job["criteria_" + side]:
            row["trial_id"] = "TRIAL-" + side.upper()
    score = trial_score(job)
    unmatched = next(u for u in score["contributions"] if u["kind"] == "unmatched")
    assert unmatched["side"] == "A" and unmatched["trial_ids"] == ["TRIAL-A"]
    assert unmatched["importance_values"][0]["side"] == "A"
    matched = next(u for u in score["contributions"] if u["kind"] == "matched")
    assert matched["side"] == "BOTH" and matched["trial_ids"] == ["TRIAL-A", "TRIAL-B"]
    assert [i["side"] for i in matched["importance_values"]] == ["A", "B"]


def test_trained_importance_is_explicit_and_runs_without_llm_calls(tmp_path):
    import json

    from trialign.data.partitions import sha
    from trialign.models.pilot_importance import SCHEMA, pilot_manifest
    from trialign.models.runtime import BASELINES

    artifact = tmp_path / "importance-artifact"
    artifact.mkdir()
    weights = {
        "mpnet": {"coef": [0.0] * 768, "intercept": 0.7},
        "tfidf": {"coef": [0.2], "intercept": 0.3, "vocabulary": {"renal": 0}, "idf": [1.0]},
    }
    (artifact / "weights.json").write_text(json.dumps(weights))
    (artifact / "manifest.json").write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "testing_only": True,
                "serializer": "importance-context-1",
                "base_model": BASELINES["mpnet"][0],
                "revision": BASELINES["mpnet"][1],
                "token_limit": 384,
                "files": {"weights.json": sha(artifact / "weights.json")},
            }
        )
    )
    request = {
        "trial_a": "HARNESS-A",
        "trial_b": "HARNESS-B",
        "use_llm": False,
        "scoring_settings": {"importance": "trained_tfidf"},
    }
    disabled = ComparisonService(tmp_path / "disabled")
    disabled.catalog.add([age("A"), age("B")], origin="test")
    with pytest.raises(ValueError, match="importance-pilot"):
        disabled.create(request, synchronous=True)
    service = ComparisonService(tmp_path / "enabled", importance_pilot=artifact)
    service.catalog.add([age("A"), age("B")], origin="test")
    job = service.create(request, synchronous=True)
    assert job["status"] == "completed", job["message"]
    assert job["model_calls"] == 0
    assert len(job["criterion_importance"]) == 2
    assert job["trial_score"]["unassessed_importance"] == 0
    assert {r["method"] for r in job["trial_score"]["importance"]} == {"trained_importance_tfidf"}
    assert job["provider_settings"]["importance_artifact"]["testing_only"]
    reviewed = service.review_importance(
        job["run_id"],
        {
            "expected_revision": job["revision"],
            "criterion_id": age("A").criterion_id,
            "importance": 0.9,
            "reviewer_id": "Test reviewer",
            "rationale": "Reviewed example",
        },
    )
    assert any(
        r["method"] == "human_importance" and r["importance"] == 0.9
        for r in reviewed["trial_score"]["importance"]
    )
    (artifact / "weights.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        pilot_manifest(artifact)


def test_configured_importance_defaults_and_explicit_override(tmp_path, monkeypatch):
    from trialign.models import pilot_importance

    monkeypatch.delenv("TRIALIGN_ENV_FILE", raising=False)
    monkeypatch.delenv("TRIALIGN_IMPORTANCE_MODEL_PATH", raising=False)
    (tmp_path / ".env").write_text("TRIALIGN_IMPORTANCE_MODEL_PATH=models/importance\n")
    monkeypatch.setattr(
        pilot_importance,
        "importance_runtime_manifest",
        lambda path: {"models": ["mpnet"], "frozen_encoder": False},
    )
    service = ComparisonService(tmp_path)
    assert service.importance_pilot == tmp_path / "models/importance"
    assert service.capabilities()["scoring_defaults"]["importance"] == "trained_mpnet"
    monkeypatch.setenv("TRIALIGN_IMPORTANCE_MODEL_PATH", "models/override")
    assert ComparisonService(tmp_path).importance_pilot == tmp_path / "models/override"
    explicit = tmp_path / "explicit"
    assert ComparisonService(tmp_path, importance_pilot=explicit).importance_pilot == explicit


def test_each_unmatched_severity_has_a_quantified_loss_and_reconciles():
    job = example()
    job["criteria_a"] = job["criteria_a"][:2]
    job["candidates"] = job["candidates"][:1]
    job["scoring_settings"] = {"importance": "manual", "unmatched_penalty": 1}
    # Raw importance totals differ: A=1.9, B=1.1. Each trial still contributes half.
    job["criterion_importance"] = {
        id: {"importance": value} for id, value in [("a1", 1), ("b1", 1), ("a2", 0.9), ("b2", 0.1)]
    }
    score = trial_score(job)
    unmatched = {
        u["criterion_ids"][0]: u for u in score["contributions"] if u["kind"] == "unmatched"
    }
    assert score["estimate"] == pytest.approx(50 * (1 / 1.9 + 1 / 1.1))
    assert unmatched["a2"]["similarity_loss_points"] == pytest.approx(50 * 0.9 / 1.9)
    assert unmatched["a2"]["loss_by_trial"] == {"A": pytest.approx(50 * 0.9 / 1.9), "B": 0}
    assert unmatched["b2"]["loss_by_trial"] == {"A": 0, "B": pytest.approx(50 * 0.1 / 1.1)}
    assert unmatched["b2"]["similarity_loss_points"] == pytest.approx(50 * 0.1 / 1.1)
    assert unmatched["a2"]["similarity_loss_points"] == pytest.approx(
        (0.9 / 1.9) / (0.1 / 1.1) * unmatched["b2"]["similarity_loss_points"]
    )
    lower = deepcopy(job)
    lower["criterion_importance"]["a2"]["importance"] = 0.1
    assert trial_score(lower)["estimate"] > score["estimate"]
    summary = score["unmatched_summary"]
    assert summary["score_ignoring_unmatched"] == 100
    assert summary["estimated_loss_points"] == pytest.approx(50 * (0.9 / 1.9 + 0.1 / 1.1))
    assert summary["trials"]["A"]["estimated_loss_points"] == pytest.approx(50 * 0.9 / 1.9)
    assert summary["unverified_count"] == 2
    assert unmatched["a2"]["minimum_loss_points"] == 0
    assert unmatched["a2"]["maximum_loss_points"] == pytest.approx(50 * 0.9 / 1.9)
    assert 100 - summary["matched_loss_points"] - summary["estimated_loss_points"] == pytest.approx(
        score["estimate"]
    )
    # A recorded agreement judgment resolves absence uncertainty, not importance.
    job["score_reviews"] = {"unmatched:a2": [{"agreement": 0, "rationale": "Absent in source"}]}
    confirmed = trial_score(job)
    reviewed = next(u for u in confirmed["contributions"] if u["unit_id"] == "unmatched:a2")
    assert reviewed["minimum_loss_points"] == reviewed["maximum_loss_points"] == pytest.approx(50 * 0.9 / 1.9)
    assert reviewed["weight"] == pytest.approx(0.9 / 1.9)


def test_unmatched_loss_is_distinct_from_reference_bars_and_renormalized_score():
    score = trial_score(example())
    unit = next(u for u in score["contributions"] if u["kind"] == "unmatched")
    assert unit["contribution"] == pytest.approx(-25 / 3)  # Half of the full-agreement loss.
    assert unit["similarity_loss_points"] == pytest.approx(50 / 3)  # A owns half the comparison.
    assert score["unmatched_summary"]["score_ignoring_unmatched"] == 75
    assert score["unmatched_summary"]["change_from_including_unmatched"] == -12.5
    for unit in score["contributions"]:
        assert sum(unit["loss_by_trial"].values()) == pytest.approx(unit["similarity_loss_points"])
        if unit["kind"] == "matched":
            assert unit["loss_by_trial"]["A"] == pytest.approx(2 / 3 * unit["loss_by_trial"]["B"])
    duplicated = example()
    duplicated["criteria_a"].append({**duplicated["criteria_a"][-1], "criterion_id": "copy"})
    assert trial_score(duplicated)["unmatched_summary"] == score["unmatched_summary"]
    job = example()
    job["scoring_settings"] = {"importance": "equal", "unmatched_penalty": 0.25}
    assert trial_score(job)["unmatched_summary"]["estimated_loss_points"] == pytest.approx(25 / 6)
    job["scoring_settings"] = {"importance": "manual"}
    missing = trial_score(job)
    assert missing["unmatched_summary"]["unassessed_severity_count"] == 1
    assert missing["lower"] == 0 and missing["upper"] == 100


def test_current_importance_ranks_are_within_trial_tied_and_review_aware():
    job = example()
    job['scoring_settings'] = {'importance': 'manual'}
    values = {'a1': .2, 'a2': .7, 'a3': .7, 'b1': .9, 'b2': .4}
    job['criterion_importance'] = {
        key: {'importance': value, 'rank': 99, 'rationale': 'Proposal'}
        for key, value in values.items()
    }
    score = trial_score(job)
    rows = {r['criterion_id']: r for r in score['importance']}
    assert {key: r['current_rank'] for key, r in rows.items()} == {
        'a1': 2, 'a2': 1, 'a3': 1, 'b1': 1, 'b2': 2,
    }
    assert rows['a1']['ranked_criteria'] == 3 and rows['b1']['ranked_criteria'] == 2
    job['importance_reviews'] = {
        'a1': [{'importance': .95, 'rationale': 'Reviewed higher importance'}]
    }
    updated = {r['criterion_id']: r for r in trial_score(job)['importance']}
    assert updated['a1']['current_rank'] == 1 and updated['a2']['current_rank'] == 2
    assert updated['a1']['rank'] == 99  # Original proposal is retained, not rewritten.


def test_fallback_and_equal_weights_do_not_create_importance_ranks():
    job = example()
    assert all(r['current_rank'] is None for r in trial_score(job)['importance'])
    job['scoring_settings'] = {'importance': 'manual'}
    job['criterion_importance'] = {'a1': {'importance': .6, 'rationale': 'Assessed'}}
    rows = {r['criterion_id']: r for r in trial_score(job)['importance']}
    assert rows['a1']['current_rank'] == 1 and rows['a1']['ranked_criteria'] == 1
    assert rows['a2']['current_rank'] is None


def test_per_trial_normalization_and_independent_side_scaling():
    job = example()
    job["scoring_settings"] = {"importance": "manual"}
    values = {"a1": .2, "a2": .4, "a3": .6, "b1": .9, "b2": .3}
    job["criterion_importance"] = {key: {"importance": value} for key, value in values.items()}
    before = deepcopy(job)
    score = trial_score(job)
    assert job == before
    assert score["version"] == "trial-score-3"
    assert score["trial_weight_totals"] == pytest.approx({"A": 1, "B": 1})
    assert score["trial_comparison_shares"] == {"A": .5, "B": .5}
    for side in ("A", "B"):
        rows = [r for r in score["importance"] if r["side"] == side]
        assert sum(r["within_trial_weight"] for r in rows) == pytest.approx(1)
        assert sum(r["comparison_weight"] for r in rows) == pytest.approx(.5)
        assert all(r["importance"] == values[r["criterion_id"]] for r in rows)
    assert score["estimate"] == pytest.approx(sum(score["trial_agreement_scores"].values()) / 2)
    scaled = deepcopy(job)
    for key in ("a1", "a2", "a3"):
        scaled["criterion_importance"][key]["importance"] *= .5
    assert trial_score(scaled)["estimate"] == pytest.approx(score["estimate"])
    assert sum(u["importance_share_percent"] for u in score["contributions"]) == pytest.approx(100)
    assert 50 + sum(u["contribution"] for u in score["contributions"]) == pytest.approx(score["estimate"])
    assert 100 - sum(u["similarity_loss_points"] for u in score["contributions"]) == pytest.approx(score["estimate"])


def test_zero_importance_trial_cannot_borrow_the_other_trials_budget():
    job = example()
    job["scoring_settings"] = {"importance": "manual"}
    job["criterion_importance"] = {
        row["criterion_id"]: {"importance": 0 if row["criterion_id"].startswith("a") else .8}
        for row in job["criteria_a"] + job["criteria_b"]
    }
    score = trial_score(job)
    assert score["estimate"] is None
    assert "Trial A" in score["message"]
    assert "Each trial" in score["message"]
