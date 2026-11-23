"""A shared, deterministic 2-D view of the actual retrieval representations."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import TruncatedSVD


def project_criteria(vectors, a, b):
    """Project both trials together; never fabricate layout points or refit by side."""
    if vectors.shape[0] != len(a) + len(b):
        raise ValueError("Projection vectors must cover every displayed criterion.")
    if vectors.shape[1] < 1:
        raise ValueError("No representation features available for a criterion map.")
    components = min(2, vectors.shape[1], vectors.shape[0])
    if vectors.shape[1] == 1:
        values = vectors.toarray() if hasattr(vectors, "toarray") else np.asarray(vectors)
    else:
        with warnings.catch_warnings():
            # Identical inputs have zero variance; their true overlap is retained.
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
            values = TruncatedSVD(n_components=components, random_state=0).fit_transform(vectors)
    values = np.pad(values, ((0, 0), (0, max(0, 2 - values.shape[1]))))
    if not np.isfinite(values).all():
        raise ValueError("Criterion map contains non-finite projected coordinates.")
    return {
        "version": "criterion-map-1",
        "method": "shared_2d_truncated_svd",
        "description": "Shared 2-D projection of the selected retrieval representations. "
        "Distances are approximate, not calibrated clinical differences.",
        "points": [
            {
                "criterion_id": r.criterion_id,
                "side": "A" if i < len(a) else "B",
                "x": float(values[i, 0]),
                "y": float(values[i, 1]),
            }
            for i, r in enumerate([*a, *b])
        ],
    }
