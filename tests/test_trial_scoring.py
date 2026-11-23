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
from trialign.runtime.scoring import scoring_settings, trial_score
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
    assert score["estimate"] == 60
    assert (score["lower"], score["upper"]) == (60, 80)
    assert [u["contribution"] for u in score["contributions"]] == [20, 0, -10]
    assert 50 + sum(u["contribution"] for u in score["contributions"]) == score["estimate"]
    assert sum(u["mass"] for u in score["contributions"]) == 5


def test_unknown_is_not_automatic_mismatch_or_inferred_partial_score():
    job = example()
    del job["results"][1]["agreement_score"]
    score = trial_score(job)
    assert score["estimate"] == 60
    assert (score["lower"], score["upper"]) == (40, 100)
    assert score["contributions"][1]["agreement"] is None
    assert score["contributions"][1]["uncertain"]
    job["results"][0]["should_escalate"] = True
    assert trial_score(job)["assessed_mass"] == 0


def test_configurable_unmatched_penalty_changes_only_estimate_not_gap_uncertainty():
    job = example()
    job["scoring_settings"] = {"unmatched_penalty": 0.25, "importance": "equal"}
    score = trial_score(job)
    assert score["estimate"] == 75
    assert (score["lower"], score["upper"]) == (60, 80)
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
    assert trial_score(job)["estimate"] == 72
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
    assert job["trial_score"]["estimate"] == pytest.approx(100 * 0.8 * 0.8 / 1.7)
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
    assert unit["weight"] == 0.9 and unit["contribution"] < 0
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
    assert updated["trial_score"]["estimate"] == pytest.approx(100 * 0.8 * 0.8 / 0.9)
    reloaded = ComparisonService(tmp_path).get(job["run_id"])
    assert reloaded["trial_score"] == updated["trial_score"]
    wb = load_workbook(BytesIO(comparison_workbook(reloaded)))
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
