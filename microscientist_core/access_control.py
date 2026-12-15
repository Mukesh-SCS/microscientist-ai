"""Prospective policy allowlist and path canonicalization."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

FORBIDDEN_NAME_MARKERS = (
    "feature_aligned",
    "overlap_mask",
    "shape_from_shading",
    "composition_",
    "bsd_height_on_afm",
    "registration_assessment",
    "cross_modal_registration",
    "fire_",
    "eds_",
    "afm_",
    "spectral_cube",
)


# Exceptions: SE and BSD quadrant names must remain allowed.
ALLOWED_SUBSTRINGS = (
    "sem_secondary",
    "sem_se",
    "se_60um",
    "se_700um",  # overview excluded by protocol field choice, not by name alone
    "bsd_ne",
    "bsd_nw",
    "bsd_se",
    "bsd_sw",
    "bsd_NE",
    "bsd_NW",
    "bsd_SE",
    "bsd_SW",
)


class AccessDenied(PermissionError):
    pass


def canonicalize(path: Path) -> Path:
    return path.resolve()


def is_forbidden_name(path: Path) -> bool:
    name = path.name
    lower = name.lower()
    # Southeast BSD must not be confused with SE secondary electron.
    if lower.startswith("bsd_se") or name.startswith("bsd_SE"):
        return False
    if any(a.lower() in lower for a in ("sem_secondary", "sem_se_", "se_60um", "se_700um")):
        return False
    if lower.startswith("bsd_") and any(
        q in lower for q in ("_ne", "_nw", "_se", "_sw")
    ):
        return False
    return any(m in lower for m in FORBIDDEN_NAME_MARKERS)


def assert_allowed_paths(
    paths: Iterable[Path], allow_roots: Sequence[Path]
) -> list[Path]:
    roots = [canonicalize(r) for r in allow_roots]
    out = []
    for p in paths:
        p = Path(p)
        if p.is_symlink():
            raise AccessDenied(f"Symlink rejected: {p}")
        cp = canonicalize(p)
        if not cp.exists():
            raise AccessDenied(f"Missing path: {cp}")
        if not any(cp == r or r in cp.parents for r in roots):
            # also allow file under root
            if not any(str(cp).startswith(str(r) + "/") or cp == r for r in roots):
                raise AccessDenied(f"Path outside allow roots: {cp}")
        if is_forbidden_name(cp):
            raise AccessDenied(f"Forbidden prospective input: {cp.name}")
        out.append(cp)
    return out


def filter_inventory_for_policy(channels: list[dict], field: str) -> list[dict]:
    """Return only survey-legal channel records for a field."""
    allowed_roles = {"survey_se", "bsd_quadrant", "survey_stage_metadata"}
    out = []
    for ch in channels:
        if ch.get("field") != field:
            continue
        if ch.get("role") not in allowed_roles:
            continue
        if ch.get("prospective_allowed") is False:
            continue
        out.append(ch)
    return out
