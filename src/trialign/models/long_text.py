"""Differentiable all-token window encoding within the base model's context limit."""

from __future__ import annotations

import torch
from torch.nn import functional as F

STRATEGY = "all-token-windows-1"


def token_windows(tokenizer, texts, max_length, overlap):
    """Keep every content token, with overlap at boundaries and no text decoding."""
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= overlap < capacity:
        raise ValueError("Chunk overlap must be smaller than the content-token window.")
    features, owners, weights, counts = [], [], [], []
    for owner, text in enumerate(texts):
        ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        counts.append(len(ids))
        if not hasattr(tokenizer, "build_inputs_with_special_tokens"):
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                stride=overlap,
                return_overflowing_tokens=True,
                return_special_tokens_mask=True,
                return_attention_mask=True,
                return_token_type_ids=False,
                verbose=False,
            )
            recovered = []
            for i, (prepared, mask, special) in enumerate(
                zip(
                    encoded["input_ids"],
                    encoded["attention_mask"],
                    encoded["special_tokens_mask"],
                    strict=True,
                )
            ):
                content = [
                    value for value, added in zip(prepared, special, strict=True) if not added
                ]
                new = content[overlap:] if i else content
                recovered.extend(new)
                if len(prepared) > max_length:
                    raise ValueError("Tokenizer produced a window beyond the encoder limit.")
                features.append({"input_ids": prepared, "attention_mask": mask})
                owners.append(owner)
                weights.append(max(1, len(new)))
            if recovered != ids:
                raise ValueError("Window token coverage differs from the complete input.")
            continue
        for start in range(0, max(1, len(ids)), capacity - overlap):
            chunk = ids[start : start + capacity]
            prepared = tokenizer.build_inputs_with_special_tokens(chunk)
            if len(prepared) > max_length:
                raise ValueError("Tokenizer produced a window beyond the encoder limit.")
            features.append({"input_ids": prepared, "attention_mask": [1] * len(prepared)})
            owners.append(owner)
            # Overlap supplies boundary context; newly covered tokens determine window mass.
            weights.append(max(1, len(chunk) - (overlap if start else 0)))
            if start + capacity >= len(ids):
                break
    return features, owners, weights, counts


def window_audit(tokenizer, texts, max_length, overlap):
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    counts, per_input = [], []
    for text in texts:
        windows, _, _, count = token_windows(tokenizer, [text], max_length, overlap)
        counts.extend(count)
        per_input.append(len(windows))
    return {
        "strategy": STRATEGY,
        "inputs": len(texts),
        "long_inputs": sum(n > capacity for n in counts),
        "content_tokens": sum(counts),
        "windows": sum(per_input),
        "max_windows_per_input": max(per_input, default=0),
        "discarded_tokens": 0,
        "max_window_tokens": max_length,
        "overlap_tokens": overlap,
        "pooling": "new-token-weighted window mean, then L2 normalization",
    }


def encode_all_windows(
    encoder, texts, *, max_length, overlap, batch_size, device, checkpoint_windows=False
):
    """Pool all window embeddings to one representation per criterion, preserving gradients."""
    if not texts:
        raise ValueError("Window encoding requires at least one input.")
    features, owners, weights, _ = token_windows(encoder.tokenizer, texts, max_length, overlap)
    pooled, mass = None, None

    def forward_window(input_ids, attention_mask):
        return encoder({"input_ids": input_ids, "attention_mask": attention_mask})[
            "sentence_embedding"
        ]

    for start in range(0, len(features), batch_size):
        tokens = encoder.tokenizer.pad(
            features[start : start + batch_size], padding=True, return_tensors="pt"
        )
        tokens = {k: v.to(device) for k, v in tokens.items()}
        if checkpoint_windows and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            vectors = checkpoint(
                forward_window, tokens["input_ids"], tokens["attention_mask"], use_reentrant=False
            )
        else:
            vectors = encoder(tokens)["sentence_embedding"]
        owner = torch.tensor(owners[start : start + batch_size], device=device)
        weight = vectors.new_tensor(weights[start : start + batch_size]).unsqueeze(1)
        if pooled is None:
            pooled = vectors.new_zeros((len(texts), vectors.shape[1]))
            mass = vectors.new_zeros((len(texts), 1))
        pooled = pooled.index_add(0, owner, vectors * weight)
        mass = mass.index_add(0, owner, weight)
    return F.normalize(pooled / mass.clamp_min(1), p=2, dim=1)
