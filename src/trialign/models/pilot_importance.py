"""Explicit demo runtime for AI-target importance heads; JSON artifacts only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from trialign.data.partitions import sha
from trialign.models.importance import importance_text
from trialign.models.runtime import BASELINES

SCHEMA = "trialign-importance-pilot-1"


def export_runtime_pilot(directory):
    """Convert our locally trained pickle once; runtime never opens pickle files."""
    import joblib

    directory = Path(directory)
    fit = json.loads((directory / "fit.json").read_text())
    heads = joblib.load(directory / "pilot_heads.joblib")
    output = directory / "runtime_model"
    output.mkdir(exist_ok=True)
    vectorizer = heads["lexical_vectorizer"]
    weights = {
        "mpnet": {
            "coef": heads["head"].coef_.tolist(),
            "intercept": float(heads["head"].intercept_),
        },
        "tfidf": {
            "coef": heads["lexical_head"].coef_.tolist(),
            "intercept": float(heads["lexical_head"].intercept_),
            "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
            "idf": vectorizer.idf_.tolist(),
        },
    }
    (output / "weights.json").write_text(json.dumps(weights, allow_nan=False))
    manifest = {
        "schema": SCHEMA,
        "testing_only": True,
        "label_status": fit["label_status"],
        "serializer": "importance-context-1",
        "base_model": fit["base_model"],
        "revision": fit["revision"],
        "token_limit": fit["token_limit"],
        "files": {"weights.json": sha(output / "weights.json")},
        "training_workbook_sha256": fit["source_workbook_sha256"],
        "training_counts": fit["counts"],
        "training_provenance": fit["provenance"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return output


def pilot_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("testing_only") is not True
        or manifest.get("serializer") != "importance-context-1"
        or (manifest.get("base_model"), manifest.get("revision")) != BASELINES["mpnet"]
        or manifest.get("token_limit") != 384
        or set(manifest.get("files", {})) != {"weights.json"}
    ):
        raise ValueError("Unsupported importance pilot artifact")
    if sha(directory / "weights.json") != manifest["files"]["weights.json"]:
        raise ValueError("Importance pilot checksum mismatch")
    return {**manifest, "artifact_sha256": sha(directory / "manifest.json")}


def importance_runtime_manifest(directory):
    """Explicit runtime registration, preserving the old frozen pilot's interpretation."""
    directory = Path(directory)
    raw = json.loads((directory / "manifest.json").read_text())
    if raw.get("schema") == SCHEMA:
        return {**pilot_manifest(directory), "models": ["mpnet", "tfidf"], "frozen_encoder": True}
    from trialign.models.importance import ImportanceTrainingConfig, read_importance_manifest

    manifest = read_importance_manifest(directory)
    config = ImportanceTrainingConfig.model_validate(manifest["training_config"])
    if manifest.get("synthetic") or config.base_model != "mpnet":
        raise ValueError("Runtime importance requires a real MPNet model.")
    if config.freeze_encoder or config.truncation_policy != "chunk":
        raise ValueError("Fine-tuned runtime importance requires unfrozen, all-token MPNet.")
    return {
        **manifest,
        "models": ["mpnet"],
        "frozen_encoder": config.freeze_encoder,
        "long_text_policy": config.truncation_policy,
        "label_status": "AI draft targets; no clinical validation"
        if manifest.get("label_provenance") == "ai_draft_experiment"
        else "Reviewed research targets; no clinical validation",
        "artifact_sha256": sha(directory / "manifest.json"),
    }


def importance_runtime_predictor(directory, root):
    metadata = importance_runtime_manifest(directory)
    if metadata.get("schema") == SCHEMA:
        return PilotImportancePredictor(directory, root)
    return FineTunedImportancePredictor(directory)


class FineTunedImportancePredictor:
    def __init__(self, directory):
        from trialign.models.importance import TrainedImportanceModel

        self.manifest = importance_runtime_manifest(directory)
        # Opt-in happens at the backend --importance-pilot registration boundary.
        self.predictor = TrainedImportanceModel(directory, allow_draft=True)

    def predict(self, records, title, *, model="mpnet", progress=None):
        if model != "mpnet" or not records:
            raise ValueError("This fine-tuned importance artifact supports MPNet only.")
        texts = [importance_text(r, title) for r in records]
        size = self.predictor.model.config.batch_size

        def update(**fields):
            if progress:
                progress(min(len(records), fields["batch"] * size), len(records))

        values = self.predictor.predict_texts(texts, progress=update)
        levels = {v: i + 1 for i, v in enumerate(sorted(set(values), reverse=True))}
        return {
            "weights": {
                r.criterion_id: {
                    "importance": value,
                    "rank": levels[value],
                    "method": "trained_importance_mpnet",
                    "rationale": "Task-fine-tuned MPNet importance prediction using all token "
                    "windows. The prediction is not a clinical explanation or calibrated judgment.",
                    "quote": r.source,
                }
                for r, value in zip(records, values, strict=True)
            },
            "method": "trained_importance_mpnet",
            "artifact_sha256": self.manifest["artifact_sha256"],
            "testing_only": self.manifest.get("testing_only", False),
            "truncated_inputs": 0,
            "long_text_policy": self.predictor.model.config.truncation_policy,
            "criteria": len(records),
        }


class PilotImportancePredictor:
    def __init__(self, directory, root):
        self.directory, self.root = Path(directory), Path(root)
        self.manifest = pilot_manifest(directory)
        self.weights = json.loads((self.directory / "weights.json").read_text())
        for model, expected in (("mpnet", 768), ("tfidf", len(self.weights["tfidf"]["idf"]))):
            head = self.weights[model]
            coef = np.asarray(head["coef"], dtype=float)
            if (
                coef.shape != (expected,)
                or not np.isfinite(coef).all()
                or not np.isfinite(head["intercept"])
            ):
                raise ValueError("Invalid importance regression parameters")
        lexical = self.weights["tfidf"]
        idf = np.asarray(lexical["idf"], dtype=float)
        if (
            not np.isfinite(idf).all()
            or np.any(idf <= 0)
            or len(lexical["vocabulary"]) != len(idf)
            or set(lexical["vocabulary"].values()) != set(range(len(idf)))
        ):
            raise ValueError("Invalid lexical importance vocabulary or IDF")
        self.encoder = None

    def predict(self, records, title, *, model="mpnet", progress=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if model not in {"mpnet", "tfidf"} or not records:
            raise ValueError("Choose a nonempty MPNet or TF-IDF importance batch")
        texts = [importance_text(record, title) for record in records]
        head = self.weights[model]
        truncated = 0
        if model == "tfidf":
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
                vocabulary=head["vocabulary"],
            )
            vectorizer.idf_ = np.asarray(head["idf"], dtype=float)
            vectors = vectorizer.transform(texts)
            values = vectors @ np.asarray(head["coef"]) + head["intercept"]
        else:
            from sentence_transformers import SentenceTransformer

            if self.encoder is None:
                self.encoder = SentenceTransformer(
                    self.manifest["base_model"],
                    revision=self.manifest["revision"],
                    device="cpu",
                    local_files_only=True,
                    cache_folder=str(self.root / "artifacts/model_cache/huggingface/hub"),
                )
                self.encoder.max_seq_length = 384
            arrays = []
            for start in range(0, len(texts), 16):
                if progress:
                    progress(start, len(texts))
                batch = texts[start : start + 16]
                truncated += sum(
                    len(self.encoder.tokenizer(t, truncation=False, verbose=False)["input_ids"])
                    > 384
                    for t in batch
                )
                arrays.append(
                    self.encoder.encode(
                        batch,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                )
            values = np.concatenate(arrays) @ np.asarray(head["coef"]) + head["intercept"]
        values = np.clip(values, 0, 1)
        if not np.isfinite(values).all():
            raise ValueError("Importance predictions must be finite")
        levels = sorted(set(values.tolist()), reverse=True)
        return {
            "weights": {
                record.criterion_id: {
                    "importance": float(value),
                    "rank": levels.index(float(value)) + 1,
                    "method": "trained_importance_" + model,
                    "rationale": f"Experimental {model} regression prediction from criterion "
                    "and trial context. "
                    "Trained against AI draft scores, not human clinical judgments. "
                    "The source is input evidence, not a clinical explanation of this number.",
                    "quote": record.source,
                }
                for record, value in zip(records, values, strict=True)
            },
            "method": "trained_importance_" + model,
            "artifact_sha256": self.manifest["artifact_sha256"],
            "testing_only": True,
            "truncated_inputs": truncated,
            "criteria": len(records),
        }
