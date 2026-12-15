"""Physical-coordinate-aware candidate generation (re-export + helpers)."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .features import Candidate, extract_region_features, generate_candidates


def attach_embeddings(candidates: Sequence[Candidate], embeddings: np.ndarray) -> List[Candidate]:
    """Return new candidates with classical features concatenated with learned embeddings."""
    if len(candidates) != len(embeddings):
        raise ValueError("embeddings must align with candidates")
    out = []
    for c, e in zip(candidates, embeddings):
        feats = np.concatenate([c.features, np.asarray(e, dtype=float).ravel()])
        out.append(
            Candidate(
                cand_id=c.cand_id,
                cy=c.cy,
                cx=c.cx,
                r0=c.r0,
                c0=c.c0,
                r1=c.r1,
                c1=c.c1,
                y_um=c.y_um,
                x_um=c.x_um,
                features=feats,
                prior_score=c.prior_score,
            )
        )
    return out


def spatial_only_features(candidates: Sequence[Candidate]) -> List[Candidate]:
    """Strip to spatial coordinates encoded as 2-D features (for spatial-only GP)."""
    out = []
    for c in candidates:
        feats = np.array([c.y_um, c.x_um], dtype=float)
        out.append(
            Candidate(
                cand_id=c.cand_id,
                cy=c.cy,
                cx=c.cx,
                r0=c.r0,
                c0=c.c0,
                r1=c.r1,
                c1=c.c1,
                y_um=c.y_um,
                x_um=c.x_um,
                features=feats,
                prior_score=0.0,
            )
        )
    return out


__all__ = [
    "Candidate",
    "generate_candidates",
    "extract_region_features",
    "attach_embeddings",
    "spatial_only_features",
]
