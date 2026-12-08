"""A source-context encoder with a bounded continuous importance regression head."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn

from trialign.data.partitions import sha
from trialign.models.joint import TinyEncoder, device_name
from trialign.models.runtime import BASELINE_TOKEN_LIMITS, BASELINES, serialize_criterion

SERIALIZER = "importance-context-1"
SCHEMA = "trialign-importance-1"


class ImportanceTrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    base_model: Literal["mpnet", "biolord"] = "mpnet"
    device: Literal["cpu", "auto", "cuda", "mps"] = "cpu"
    max_seq_length: int = Field(default=384, ge=16, le=8192)
    truncation_policy: Literal["chunk", "error", "allow_recorded"] = "chunk"
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=8192)
    chunk_batch_size: int = Field(default=4, ge=1, le=128)
    gradient_checkpointing: bool = False
    local_files_only: bool = False
    freeze_encoder: bool = False
    epochs: int = Field(default=10, ge=1, le=1000)
    batch_size: int = Field(default=16, ge=1, le=512)
    gradient_accumulation: int = Field(default=1, ge=1, le=128)
    encoder_learning_rate: float = Field(default=2e-5, gt=0, le=1)
    head_learning_rate: float = Field(default=1e-3, gt=0, le=1)
    hidden_size: int = Field(default=128, ge=4, le=4096)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    weight_decay: float = Field(default=0.01, ge=0, le=1)
    warmup_fraction: float = Field(default=0.1, ge=0, lt=1)
    max_grad_norm: float = Field(default=1, gt=0)
    patience: int = Field(default=3, ge=1, le=1000)
    min_delta: float = Field(default=0, ge=0, lt=1)
    seed: int = Field(default=20261123, ge=0, le=2147483647)
    deterministic: bool = True

    @model_validator(mode="after")
    def token_limit(self):
        if self.base_model == "biolord" and "max_seq_length" not in self.model_fields_set:
            self.max_seq_length = 128
        if self.max_seq_length > BASELINE_TOKEN_LIMITS[self.base_model]:
            raise ValueError("Sequence length exceeds the pinned base model's limit.")
        if "chunk_overlap_tokens" not in self.model_fields_set:
            self.chunk_overlap_tokens = min(64, self.max_seq_length // 6)
        if self.chunk_overlap_tokens >= self.max_seq_length - 4:
            raise ValueError("Chunk overlap must leave space for content and special tokens.")
        return self


def importance_text(record, title):
    """Keep selected atom first; include source context, never judgments, IDs or ranks."""
    pieces = [serialize_criterion(record), "trial_title: " + title]
    for field in ("governing_context", "retrieved_context"):
        value = getattr(record, field, None)
        if value:
            pieces.append(f"{field}: {value}")
    return "\n".join(pieces)


class ImportanceModel(nn.Module):
    def __init__(self, config, *, encoder=None, synthetic=False, cache_folder=None):
        super().__init__()
        self.config, self.synthetic = config, synthetic
        if encoder is None:
            if synthetic:
                encoder = TinyEncoder(max_seq_length=config.max_seq_length)
            else:
                from sentence_transformers import SentenceTransformer

                name, revision = BASELINES[config.base_model]
                encoder = SentenceTransformer(
                    name,
                    revision=revision,
                    device="cpu",
                    cache_folder=str(cache_folder) if cache_folder else None,
                    local_files_only=config.local_files_only,
                )
        self.encoder = encoder
        if not synthetic:
            if config.max_seq_length > encoder.max_seq_length:
                raise ValueError("Configured sequence length exceeds the base encoder limit.")
            encoder.max_seq_length = config.max_seq_length
        if synthetic:
            dimension = encoder.dimensions
        else:
            dimension = (
                encoder.get_embedding_dimension()
                if hasattr(encoder, "get_embedding_dimension")
                else encoder.get_sentence_embedding_dimension()
            )
        self.head = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 1),
            nn.Sigmoid(),
        )
        if config.freeze_encoder:
            self.encoder.requires_grad_(False)

    def forward(self, texts):
        device = next(self.head.parameters()).device
        if self.config.freeze_encoder:
            self.encoder.eval()
        if self.synthetic:
            vectors = self.encoder.encode_train(texts, device)
        elif self.config.truncation_policy == "chunk":
            from trialign.models.long_text import encode_all_windows

            vectors = encode_all_windows(
                self.encoder,
                texts,
                max_length=self.config.max_seq_length,
                overlap=self.config.chunk_overlap_tokens,
                batch_size=self.config.chunk_batch_size,
                device=device,
                checkpoint_windows=self.config.gradient_checkpointing and self.training,
            )
        else:
            if self.config.truncation_policy == "error" and any(
                len(self.encoder.tokenizer(t, truncation=False, verbose=False)["input_ids"])
                > self.config.max_seq_length
                for t in texts
            ):
                raise ValueError("Importance input exceeds token limit; use chunk policy.")
            inputs = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in self.encoder.tokenize(texts).items()
            }
            vectors = self.encoder(inputs)["sentence_embedding"]
        return self.head(vectors).squeeze(-1)


def read_importance_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest.get("schema_version") != SCHEMA
        or manifest.get("serializer") != SERIALIZER
        or not manifest.get("files")
    ):
        raise ValueError("Unsupported importance model artifact or serializer.")
    for name, expected in manifest["files"].items():
        path = (directory / name).resolve()
        if (
            not path.is_relative_to(directory.resolve())
            or not path.is_file()
            or sha(path) != expected
        ):
            raise ValueError("Importance model artifact checksum/path mismatch: " + name)
    return manifest


class TrainedImportanceModel:
    def __init__(self, directory, *, device="cpu", allow_synthetic=False, allow_draft=False):
        from safetensors.torch import load_file

        self.directory = Path(directory)
        self.manifest = read_importance_manifest(directory)
        if self.manifest.get("label_provenance") == "ai_draft_experiment" and not allow_draft:
            raise ValueError("AI-draft importance models require explicit experimental opt-in.")
        synthetic = self.manifest["synthetic"]
        if synthetic and not allow_synthetic:
            raise ValueError(
                "Synthetic importance models are execution checks, not usable weights."
            )
        config = ImportanceTrainingConfig.model_validate(self.manifest["training_config"])
        encoder = None
        if not synthetic:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(
                str(self.directory / "encoder"), device="cpu", local_files_only=True
            )
        self.model = ImportanceModel(config, encoder=encoder, synthetic=synthetic)
        state = "model.safetensors" if synthetic else "head.safetensors"
        component = self.model if synthetic else self.model.head
        component.load_state_dict(load_file(str(self.directory / state)))
        self.model.to(device_name(device)).eval()

    def predict_texts(self, texts, *, progress=None):
        size = self.model.config.batch_size
        values = []
        with torch.inference_mode():
            for start in range(0, len(texts), size):
                values.extend(self.model(texts[start : start + size]).cpu().tolist())
                if progress:
                    progress(
                        phase="predicting importance",
                        batch=start // size + 1,
                        batches=(len(texts) + size - 1) // size,
                    )
        return values
