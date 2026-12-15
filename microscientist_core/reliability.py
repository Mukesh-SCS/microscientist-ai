"""Explicit scientific reliability states. No fabricated confidence percentages."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict


class Reliability(str, Enum):
    VALID = "VALID"
    LIMITED = "LIMITED"
    AMBIGUOUS = "AMBIGUOUS"
    UNOBSERVABLE = "UNOBSERVABLE"
    BLOCKED = "BLOCKED"


def assess_field(
    *,
    has_quadrants: bool,
    placement_corr: float | None,
    overlap_fraction: float | None,
    orientation_resolved: bool | None,
    notes: str = "",
) -> Dict[str, Any]:
    placement = Reliability.VALID
    geometry = Reliability.VALID
    selection = Reliability.VALID

    if overlap_fraction is not None and overlap_fraction <= 0:
        placement = Reliability.BLOCKED
        geometry = Reliability.UNOBSERVABLE
        selection = Reliability.LIMITED
    elif placement_corr is not None:
        if not (placement_corr == placement_corr):  # NaN
            placement = Reliability.LIMITED
            geometry = Reliability.LIMITED
        elif abs(placement_corr) < 0.05:
            placement = Reliability.LIMITED
            geometry = Reliability.LIMITED

    if not has_quadrants:
        geometry = Reliability.BLOCKED if geometry != Reliability.UNOBSERVABLE else geometry
        # SE-based selection may still run
        selection = Reliability.LIMITED if selection == Reliability.VALID else selection

    if orientation_resolved is False:
        geometry = Reliability.AMBIGUOUS

    return {
        "placement": placement.value,
        "geometry": geometry.value,
        "prospective_selection": selection.value,
        "future_evaluation": (
            Reliability.LIMITED.value
            if placement != Reliability.BLOCKED
            else Reliability.BLOCKED.value
        ),
        "notes": notes,
    }
