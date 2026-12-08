"""Human-release gates and resumable corpus importance proposals."""

from copy import deepcopy
from datetime import date
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook
from test_agentic_runtime import ScriptedProvider, age

from trialign.agents.hooks import RuntimeBudget
from trialign.agents.importance import (
    RUBRIC_VERSION,
    RankGroup,
    Ranking,
    Weight,
    Weights,
    propose_importance,
)
from trialign.data import importance_review as review
from trialign.data.importance_workbook import write_workbook


@pytest.fixture
def packet(tmp_path, monkeypatch):
    rows = [age("A"), age("B"), age("Q")]
    assignments = {
        rows[0].trial_id: "train",
        rows[1].trial_id: "test",
        rows[2].trial_id: "quarantine",
    }
    context = {
        "records": rows,
        "titles": {r.trial_id: "Constructed trial" for r in rows},
        "assignments": assignments,
        "fingerprints": {r.criterion_id: review.digest(r.model_dump(mode="json")) for r in rows},
        "provenance": {
            "blind_trial_ids": [rows[1].trial_id],
            "corpus_sha256": "corpus",
            "partitions_sha256": "partitions",
            "rubric_sha256": "rubric",
        },
    }
    monkeypatch.setattr(review, "load_context", lambda root: deepcopy(context))
    directory = tmp_path / "proposals"
    review.prepare(tmp_path, directory)
    for row in rows:
        assessment = {
            "weights": {
                row.criterion_id: {
                    "importance": 0.7,
                    "rank": 1,
                    "rationale": "Constructed rationale",
                    "quote": row.source,
                }
            }
        }
        review.atomic_json(
            directory / "trials" / f"{row.trial_id}.json",
            {
                "input_id": review.digest([context["provenance"], row.trial_id]),
                "status": "proposed",
                "assessment": assessment,
                "proposal_id": review.digest(assessment),
                "attempt": 1,
            },
        )
    payload = review.review_payload(tmp_path, directory)
    path = tmp_path / "review.xlsx"
    write_workbook(payload, path)
    return SimpleNamespace(
        root=tmp_path, directory=directory, path=path, payload=payload, rows=rows
    )


def human_row(packet, index, score=0.7, decision="Approve"):
    wb = load_workbook(packet.path)
    sheet = wb["Importance review"]
    line = index + 2
    for column, value in enumerate(
        [
            score,
            None,
            decision,
            "Human reviewer",
            "Source-grounded reviewed reason",
            packet.rows[index].source,
            date.today(),
        ],
        11,
    ):
        sheet.cell(line, column).value = value
    wb.save(packet.path)


def test_ai_prefill_exposure_cannot_be_released_as_blinded_human_review(packet):
    id = packet.rows[1].criterion_id
    review.atomic_json(
        packet.directory / "ai_prefill_exposure.json", {id: packet.payload["rows"][1][19]}
    )
    payload = review.review_payload(packet.root, packet.directory)
    assert payload["rows"][1][18] == "AI-assisted"
    assert payload["rows"][1][5:9] == [None] * 4
    write_workbook(payload, packet.path)
    human_row(packet, 1, score=0.6, decision="Reviewed independently")
    assert any(
        "review mode" in e
        for e in review.inspect_review(packet.root, packet.directory, packet.path)["errors"]
    )


def test_blind_subset_has_no_ai_values_and_unreviewed_rows_cannot_release(packet):
    row = packet.payload["rows"][1]
    assert row[5:9] == [None] * 4
    assert row[18] == "Independent"
    report = review.inspect_review(packet.root, packet.directory, packet.path)
    assert report["approved"] == [] and len(report["pending"]) == 3
    with pytest.raises(ValueError, match="Release blocked"):
        review.release_review(
            packet.root,
            packet.directory,
            packet.path,
            packet.root / "release",
            approve_research_use=True,
        )


def test_exported_table_links_resolve_in_exceljs_viewers(packet):
    import posixpath
    from xml.etree import ElementTree
    from zipfile import ZipFile

    with ZipFile(packet.path) as archive:
        tables = 0
        for name in archive.namelist():
            if name.startswith("xl/worksheets/_rels/") and name.endswith(".rels"):
                for relationship in ElementTree.fromstring(archive.read(name)):
                    if relationship.attrib["Type"].endswith("/table"):
                        target = relationship.attrib["Target"]
                        assert not target.startswith("/")
                        resolved = posixpath.normpath(posixpath.join("xl/worksheets", target))
                        assert resolved in archive.namelist()
                        tables += 1
        assert tables == 3
    assert (
        load_workbook(packet.path)["Importance review"]["A2"].value == packet.rows[0].criterion_id
    )


def test_human_scores_keep_partitions_and_quarantine_out_of_training(packet):
    human_row(packet, 0)
    human_row(packet, 1, score=0.6, decision="Reviewed independently")
    human_row(packet, 2)
    report = review.inspect_review(packet.root, packet.directory, packet.path)
    assert report["errors"] == []
    assert report["approved_by_split"] == {"train": 1, "test": 1, "quarantine": 1}
    manifest = review.release_review(
        packet.root,
        packet.directory,
        packet.path,
        packet.root / "release",
        approve_research_use=True,
    )
    assert manifest["quarantine_excluded"] == 1
    assert len((packet.root / "release/train.jsonl").read_text().splitlines()) == 1
    assert len((packet.root / "release/test.jsonl").read_text().splitlines()) == 1
    assert not (packet.root / "release/quarantine.jsonl").exists()
    with pytest.raises(ValueError, match="human reviews"):
        write_workbook(packet.payload, packet.path)


def test_exclude_is_a_completed_disposition_not_an_unfinished_review(packet):
    human_row(packet, 0)
    human_row(packet, 1, score=None, decision="Exclude")
    human_row(packet, 2, score=None, decision="Exclude")
    report = review.inspect_review(packet.root, packet.directory, packet.path)
    assert report["errors"] == [] and report["pending"] == []
    assert len(report["excluded"]) == 2
    manifest = review.release_review(
        packet.root,
        packet.directory,
        packet.path,
        packet.root / "excluded-release",
        approve_research_use=True,
    )
    assert manifest["excluded"] == 2 and manifest["pending"] == 0
    assert manifest["counts"] == {"train": 1}


def test_importance_training_preparation_never_promotes_drafts_or_test_fallback(packet):
    from trialign.data.importance_labels import prepare_importance_training, training_readiness

    ready = training_readiness(packet.root, packet.directory, packet.path)
    assert not ready["training_ready"] and ready["pending"] == 3
    destination = packet.root / "training-labels"
    with pytest.raises(ValueError, match="training blocked"):
        prepare_importance_training(packet.root, packet.directory, packet.path, destination)
    assert not destination.exists()
    human_row(packet, 0)
    ready = training_readiness(packet.root, packet.directory, packet.path, allow_partial=True)
    assert not ready["training_ready"]
    assert ready["blockers"] == ["No human-reviewed validation importance targets."]


@pytest.mark.parametrize(
    "mutation",
    [
        "source",
        "split",
        "duplicate",
        "formula",
        "unsupported_quote",
        "ai_identity",
        "blind_approve",
        "missing_final",
    ],
)
def test_release_rejects_provenance_and_human_review_failures(packet, mutation):
    human_row(packet, 0)
    wb = load_workbook(packet.path)
    s = wb["Importance review"]
    if mutation == "source":
        s["E2"] = "changed source"
    if mutation == "split":
        s["R2"] = "test"
    if mutation == "duplicate":
        s["A3"] = s["A2"].value
    if mutation == "formula":
        s["K2"] = "=0.7"
    if mutation == "unsupported_quote":
        s["P2"] = "An invented clinical statement"
    if mutation == "ai_identity":
        s["N2"] = "assistant"
    if mutation == "blind_approve":
        wb.save(packet.path)
        human_row(packet, 1)
        wb = load_workbook(packet.path)
    if mutation == "missing_final":
        s["K2"] = None
    wb.save(packet.path)
    assert review.inspect_review(packet.root, packet.directory, packet.path)["errors"]


def test_batch_values_keep_global_context_and_rank_constraints():
    rows = [age("A", criterion_id=f"criterion-{i}") for i in range(3)]
    ranking = Ranking(
        groups=[RankGroup(criterion_ids=[r.criterion_id]) for r in rows], rationale="Test"
    )
    proposals = [
        Weights(
            weights=[
                Weight(criterion_id=r.criterion_id, importance=w, rationale="Test", quote=r.source)
            ]
        )
        for r, w in zip(rows, [0.9, 0.6, 0.2], strict=True)
    ]
    provider = ScriptedProvider([ranking, *proposals])
    output = propose_importance(
        rows, "Test trial", provider, RuntimeBudget(), lambda *args: None, value_batch_size=1
    )
    assert [output["weights"][r.criterion_id]["importance"] for r in rows] == [0.9, 0.6, 0.2]
    assert len(provider.payloads[2]["criteria"]) == 3
    assert len(provider.payloads[2]["previous_values"]) == 1
    assert output["weights"][rows[0].criterion_id]["rubric_version"] == RUBRIC_VERSION
    invalid = ScriptedProvider([ranking, proposals[2], proposals[1], proposals[0]])
    with pytest.raises(ValueError):
        propose_importance(
            rows, "Test", invalid, RuntimeBudget(), lambda *args: None, value_batch_size=1
        )


def test_resume_skips_success_and_context_changes_invalidate_checkpoint(packet):
    class NoCalls:
        model = "test"
        version = "test"
        usage_ledger = []

        def generate(self, *args, **kwargs):
            raise AssertionError("Successful trial must not be regenerated")

    summary = review.run_proposals(packet.root, packet.directory, NoCalls())
    assert summary["attempted"] == 0
    manifest = packet.directory / "manifest.json"
    data = __import__("json").loads(manifest.read_text())
    data["inputs"]["rubric_sha256"] = "changed"
    review.atomic_json(manifest, data)
    with pytest.raises(ValueError, match="changed"):
        review.prepare(packet.root, packet.directory)


def test_exhausted_credit_stops_requests_and_temporary_limits_retry_same_request():
    from threading import Event

    class RateLimitError(Exception):
        def __init__(self, code):
            self.code = code

    class Provider:
        calls = 0

        def generate(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RateLimitError(self.code)
            return "proposal"

    provider = Provider()
    provider.code = "credit_balance_exhausted"
    budget = RuntimeBudget(cancelled=Event())
    guarded = review.RateLimitedImportanceProvider(provider, budget, lambda *args: None)
    with pytest.raises(RateLimitError):
        guarded.generate("same request")
    assert provider.calls == 1 and budget.cancelled.is_set()

    provider = Provider()
    provider.code = "rate_limit_exceeded"
    pauses = []
    cancelled = SimpleNamespace(is_set=lambda: False, wait=lambda seconds: pauses.append(seconds))
    guarded = review.RateLimitedImportanceProvider(
        provider, RuntimeBudget(cancelled=cancelled), lambda *args: None
    )
    assert guarded.generate("same request") == "proposal"
    assert provider.calls == 2 and pauses == [45]
