"""BM25 scoring mathematics, BioBERT pooling, and integration contracts."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from trialign.models.bm25 import BM25Encoder


def test_bm25_formula_query_duplicates_and_document_length():
    encoder = BM25Encoder(k1=1.5, b=0.75).fit(
        ["kidney kidney function", "kidney function", "heart"]
    )
    scores = encoder.scores(["kidney"])[0]
    idf = np.log1p(1.5 / 2.5)
    assert scores[0] == pytest.approx(idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / 2)))
    assert scores[1] == pytest.approx(idf)
    assert scores[2] == 0
    np.testing.assert_array_equal(encoder.scores(["kidney kidney"])[0], scores)
    assert np.allclose(np.linalg.norm(encoder.encode(["kidney function"]).toarray(), axis=1), 1)
    assert encoder.scores(["unknownword"]).sum() == 0


def test_bm25_runtime_assignment_is_symmetric_and_keeps_raw_scores(tmp_path):
    from test_agentic_runtime import age

    from trialign.models.runtime import EncoderOptions, RuntimeEncoder
    from trialign.runtime.service import alignment_candidates

    a = [age("A", 18, criterion_id="a1"), age("A", 21, criterion_id="a2")]
    b = [age("B", 18, criterion_id="b1"), age("B", 21, criterion_id="b2")]
    encoder = RuntimeEncoder(tmp_path, "bm25", EncoderOptions())
    projection = {}
    pairs = alignment_candidates(a, b, encoder=encoder, projection_out=projection)
    swapped = alignment_candidates(b, a, encoder=RuntimeEncoder(tmp_path, "bm25", EncoderOptions()))
    assert {(c["a"], c["b"]) for c in pairs} == {(c["b"], c["a"]) for c in swapped}
    texts = [encoder.text(r) for r in a + b]
    raw = encoder.pair_scores(texts, 2)
    assert all(
        c["retrieval_score"] == pytest.approx(raw[int(c["a"][-1]) - 1, int(c["b"][-1]) - 1])
        for c in pairs
    )
    assert len(projection["points"]) == 4
    assert encoder.metadata()["score_type"] == "bidirectional_mean_raw_bm25"


def test_biobert_excludes_special_and_padding_tokens_and_normalizes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from trialign.models.biobert import REVISION, BioBERTEncoder

    calls = []

    def tokenizer_factory(name, **kwargs):
        calls.append(kwargs)

        def tokenize(texts, **options):
            rows = [[101, *map(int, text.split()), 102] for text in texts]
            width = max(map(len, rows))
            return {
                "input_ids": torch.tensor([r + [0] * (width - len(r)) for r in rows]),
                "attention_mask": torch.tensor(
                    [[1] * len(r) + [0] * (width - len(r)) for r in rows]
                ),
                "special_tokens_mask": torch.tensor(
                    [[1] + [0] * (len(r) - 2) + [1] + [1] * (width - len(r)) for r in rows]
                ),
            }

        return tokenize

    class Model:
        config = SimpleNamespace(max_position_embeddings=512, _commit_hash=REVISION)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            x = input_ids.float()
            return SimpleNamespace(
                last_hidden_state=torch.stack([x, torch.ones_like(x), -x / 3], dim=-1)
            )

    encoder = BioBERTEncoder(
        batch_size=2, tokenizer_factory=tokenizer_factory, model_factory=lambda *a, **kw: Model()
    )
    actual = encoder.encode(["3 5", "2"])
    expected = np.array([[4, 1, -4 / 3], [2, 1, -2 / 3]], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert calls[0]["revision"] == REVISION and not calls[0]["trust_remote_code"]
    encoder.batch_size = 1
    np.testing.assert_allclose(encoder.encode(["3 5", "2"]), actual, atol=1e-6)


def test_new_baseline_cli_outputs_use_shared_neighbor_schema(tmp_path, monkeypatch):
    import trialign.cli as cli
    import trialign.models.biobert as bio

    corpus = tmp_path / "criteria.parquet"
    corpus.write_bytes(b"synthetic-test-source")
    records = [
        SimpleNamespace(
            criterion_id="a",
            trial_id="T1",
            comparison_text="kidney function",
            source="kidney function",
        ),
        SimpleNamespace(
            criterion_id="b",
            trial_id="T2",
            comparison_text="kidney function",
            source="kidney function",
        ),
    ]
    monkeypatch.setattr(cli, "load_parquet_corpus", lambda p: records)

    class FakeBioBERT:
        def __init__(self, model, **options):
            assert options["revision"] == bio.REVISION
            assert options["max_seq_length"] == 512

        def encode(self, texts):
            return np.array([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)

    monkeypatch.setattr(bio, "BioBERTEncoder", FakeBioBERT)
    for command in ["baseline-bm25", "baseline-biobert"]:
        output = tmp_path / command
        result = CliRunner().invoke(
            cli.app, [command, "--corpus", str(corpus), "--output-dir", str(output), "--top-k", "1"]
        )
        assert result.exit_code == 0, result.output
        neighbors = pd.read_parquet(output / "neighbors.parquet")
        assert neighbors.columns.tolist() == [
            "query_id",
            "candidate_id",
            "rank",
            "score",
            "model",
            "model_revision",
            "text_field",
        ]
        assert set(zip(neighbors.query_id, neighbors.candidate_id, strict=True)) == {
            ("a", "b"),
            ("b", "a"),
        }
        assert np.isfinite(neighbors.score).all()
        metadata = json.loads((output / "run.json").read_text())
        assert metadata["criteria"] == 2 and metadata["neighbors"] == 2
        if command == "baseline-biobert":
            assert metadata["pooling"] == bio.POOLING and metadata["model_revision"] == bio.REVISION
        else:
            assert metadata["score_type"] == "raw_directional_bm25"


def test_bm25_is_available_in_service_and_saved_model_settings(tmp_path):
    from test_agentic_runtime import age

    from trialign.runtime.service import ComparisonService

    service = ComparisonService(tmp_path)
    service.catalog.add([age("A"), age("B")], origin="test")
    assert {m["id"] for m in service.capabilities()["retrieval_models"]} >= {
        "tfidf",
        "bm25",
        "mpnet",
        "biolord",
        "biobert",
    }
    job = service.create(
        {
            "trial_a": "HARNESS-A",
            "trial_b": "HARNESS-B",
            "use_llm": False,
            "retrieval_model": "bm25",
            "encoder_options": {"bm25_k1": 1.8, "bm25_b": 0.5},
        },
        synchronous=True,
    )
    assert job["status"] == "completed"
    assert job["encoder_metadata"]["options"]["bm25_k1"] == 1.8
    assert job["encoder_metadata"]["score_type"] == "bidirectional_mean_raw_bm25"
    assert job["criterion_map"]["representation_metadata"]["id"] == "bm25"
