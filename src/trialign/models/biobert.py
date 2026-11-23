"""Pinned BioBERT with masked mean pooling, not sentence-transformer fallback pooling."""

from __future__ import annotations

import re

import numpy as np

MODEL_ID = "dmis-lab/biobert-v1.1"
REVISION = "551ca18efd7f052c8dfa0b01c94c2a8e68bc5488"
POOLING = "masked-mean-excluding-special-tokens-l2-v1"


class BioBERTEncoder:
    def __init__(
        self,
        model_name=MODEL_ID,
        *,
        revision=REVISION,
        device="cpu",
        batch_size=16,
        max_seq_length=512,
        cache_folder=None,
        local_files_only=False,
        model_factory=None,
        tokenizer_factory=None,
        show_progress=False,
    ):
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("BioBERT requires an immutable 40-character model revision.")
        if device not in {"auto", "cpu", "cuda", "mps"} or batch_size < 1:
            raise ValueError("Invalid BioBERT device or batch size.")
        if not 16 <= max_seq_length <= 512:
            raise ValueError("BioBERT token length must be between 16 and 512.")
        self.name, self.revision, self.device = model_name, revision, device
        self.batch_size, self.max_seq_length = batch_size, max_seq_length
        self.cache_folder, self.local_files_only = cache_folder, local_files_only
        self.model_factory, self.tokenizer_factory = model_factory, tokenizer_factory
        self.model, self.tokenizer = None, None
        self.effective_device = device
        self.pooling = POOLING
        self.show_progress = show_progress

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = self.device
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("Apple MPS is unavailable.")
        opts = {
            "revision": self.revision,
            "local_files_only": self.local_files_only,
            "trust_remote_code": False,
        }
        if self.cache_folder is not None:
            opts["cache_dir"] = str(self.cache_folder)
        self.tokenizer = (self.tokenizer_factory or AutoTokenizer.from_pretrained)(
            self.name, **opts
        )
        model = (self.model_factory or AutoModel.from_pretrained)(
            self.name, weights_only=True, use_safetensors=False, **opts
        )
        if self.max_seq_length > model.config.max_position_embeddings:
            raise ValueError("BioBERT token length exceeds checkpoint capacity.")
        resolved = getattr(model.config, "_commit_hash", None)
        if resolved and self.revision and resolved != self.revision:
            raise ValueError("BioBERT checkpoint revision differs from the requested pin.")
        self.model = model.to(device).eval()
        self.effective_device = device

    def encode(self, texts):
        import torch

        texts = list(texts)
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("BioBERT requires nonempty criterion text.")
        self._load()
        vectors = []
        from tqdm.auto import tqdm

        with torch.inference_mode():
            for start in tqdm(
                range(0, len(texts), self.batch_size),
                desc="BioBERT",
                unit="batch",
                disable=not self.show_progress,
            ):
                inputs = self.tokenizer(
                    texts[start : start + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                    return_special_tokens_mask=True,
                )
                specials = inputs.pop("special_tokens_mask").to(self.effective_device)
                inputs = {k: v.to(self.effective_device) for k, v in inputs.items()}
                mask = inputs["attention_mask"] * (1 - specials)
                lengths = mask.sum(dim=1, keepdim=True)
                if (lengths == 0).any():
                    raise ValueError("BioBERT input has no non-special tokens.")
                hidden = self.model(**inputs).last_hidden_state
                pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / lengths
                vectors.append(pooled.float().cpu().numpy())
        result = np.concatenate(vectors).astype(np.float32)
        lengths = np.linalg.norm(result, axis=1, keepdims=True)
        if not np.isfinite(result).all() or np.any(lengths == 0):
            raise ValueError("BioBERT returned invalid pooled embeddings.")
        return result / lengths
