"""Long context must reach training and inference, including late qualifiers."""

import pytest

torch = pytest.importorskip("torch")

from trialign.models.importance import ImportanceModel, ImportanceTrainingConfig  # noqa: E402
from trialign.models.long_text import encode_all_windows, token_windows, window_audit  # noqa: E402


class Tokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, **kwargs):
        assert kwargs.get("truncation") is False
        return {"input_ids": [int(t) for t in text.split()]}

    def build_inputs_with_special_tokens(self, ids):
        return [1, *ids, 2]

    def pad(self, features, **kwargs):
        width = max(len(f["input_ids"]) for f in features)
        return {
            key: torch.tensor([f[key] + [0] * (width - len(f[key])) for f in features])
            for key in ("input_ids", "attention_mask")
        }


class Encoder(torch.nn.Module):
    max_seq_length = 16

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, 4)
        self.tokenizer = Tokenizer()
        self.seen = []

    def get_embedding_dimension(self):
        return 4

    def forward(self, features):
        assert features["input_ids"].shape[1] <= self.max_seq_length
        self.seen.extend(features["input_ids"].tolist())
        mask = features["attention_mask"].unsqueeze(-1)
        vectors = self.embedding(features["input_ids"])
        return {"sentence_embedding": (vectors * mask).sum(1) / mask.sum(1)}


def test_windows_cover_every_token_and_count_overlap_once_in_mass():
    tokenizer = Tokenizer()
    text = " ".join(str(i) for i in range(3, 40))
    features, owners, weights, counts = token_windows(tokenizer, [text, "42"], 16, 3)
    recovered = []
    for f, owner in zip(features, owners, strict=True):
        if owner == 0:
            recovered.extend(f["input_ids"][1:-1] if not recovered else f["input_ids"][4:-1])
    assert recovered == list(range(3, 40))
    assert sum(w for w, owner in zip(weights, owners, strict=True) if owner == 0) == 37
    assert counts == [37, 1]
    assert all(len(f["input_ids"]) <= 16 for f in features)
    audit = window_audit(tokenizer, [text], 16, 3)
    assert audit["discarded_tokens"] == 0 and audit["long_inputs"] == 1


@pytest.mark.parametrize("checkpointed", [False, True])
def test_late_tokens_affect_predictions_and_receive_encoder_gradients(checkpointed):
    torch.manual_seed(4)
    encoder = Encoder()
    config = ImportanceTrainingConfig(
        max_seq_length=16,
        chunk_overlap_tokens=3,
        chunk_batch_size=2,
        hidden_size=8,
        dropout=0,
        freeze_encoder=False,
        gradient_checkpointing=checkpointed,
    )
    model = ImportanceModel(config, encoder=encoder)
    prefix = "3 " * 70
    values = model([prefix + "49", prefix + "50"])
    assert not torch.allclose(values[:1], values[1:], atol=1e-7, rtol=0)
    values[0].backward()
    assert encoder.embedding.weight.grad[49].abs().sum() > 0
    assert any(49 in ids for ids in encoder.seen)


def test_window_batch_size_does_not_change_input_identity_or_pooling():
    encoder = Encoder().eval()
    texts = ["3 " * 70 + "49", "51 52", ""]
    with torch.inference_mode():
        a = encode_all_windows(encoder, texts, max_length=16, overlap=3, batch_size=1, device="cpu")
        b = encode_all_windows(encoder, texts, max_length=16, overlap=3, batch_size=4, device="cpu")
    assert a.shape == b.shape == (3, 4)
    assert torch.allclose(a, b, atol=1e-6)


def test_fine_tuning_defaults_keep_all_text_and_validate_overlap():
    config = ImportanceTrainingConfig()
    assert not config.freeze_encoder and config.truncation_policy == "chunk"
    with pytest.raises(ValueError, match="overlap"):
        ImportanceTrainingConfig(max_seq_length=16, chunk_overlap_tokens=15)
