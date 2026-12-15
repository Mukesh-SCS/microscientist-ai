"""Configurable dataset roots. Never hardcode a username in analysis logic."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Scientific experiment / results layout (no calendar-day naming)
EXPERIMENTS = PROJECT_ROOT / "experiments"
RESULTS = PROJECT_ROOT / "results"
REGISTRATION_DIR = EXPERIMENTS / "registration"
MEASUREMENT_PLANNING_DIR = EXPERIMENTS / "measurement_planning"
EVALUATION_DIR = EXPERIMENTS / "evaluation"
ABLATION_DIR = EXPERIMENTS / "ablation"
ROBUSTNESS_DIR = EXPERIMENTS / "robustness"
TABLES_DIR = RESULTS / "tables"
FIGURES_DIR = RESULTS / "figures"


def data_root() -> Path:
    env = os.environ.get("MICROSCIENTIST_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (PROJECT_ROOT / "data").resolve()


def archive_path() -> Path:
    env = os.environ.get("MICROSCIENTIST_ARCHIVE")
    if env:
        return Path(env).expanduser().resolve()
    return (PROJECT_ROOT / "audit_sources" / "zip_tail.bin").resolve()


# Relative package roots under data_root(), discovered from transfer nesting.
PACKAGE_RELATIVE = {
    "brass": Path(
        "FusionScope_Hackathon_Brass_Dataset_20261202"
    )
    / "FusionScope_Hackathon_Brass_Dataset_20261202",
    "polymer": Path(
        "FusionScope_Hackathon_Polymer_Dataset_20261202"
    )
    / "FusionScope_Hackathon_Polymer_Dataset_20261202",
    "wire": Path(
        "FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths"
    )
    / "Wire_Dataset",
}


def package_root(material: str) -> Path:
    key = material.lower()
    if key not in PACKAGE_RELATIVE:
        raise KeyError(f"Unknown material {material!r}")
    path = data_root() / PACKAGE_RELATIVE[key]
    if not path.is_dir():
        raise FileNotFoundError(f"Package root missing: {path}")
    return path
