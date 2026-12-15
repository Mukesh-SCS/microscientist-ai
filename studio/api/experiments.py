"""Authoritative experiment registry — no silent historical fallback."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from microscientist_core.config import PROJECT_ROOT
from studio.api.naming import CURRENT_EXPERIMENT_ID, enrich_experiment, experiment_label


@dataclass(frozen=True)
class ExperimentRun:
    run_id: str
    label: str
    status: str  # historical | corrected | complete
    scientific_status: str
    prospective_dir: Path
    evaluation_dir: Path
    figure_dir: Path
    default: bool = False
    known_limitations: List[str] = field(default_factory=list)
    expected_artifacts: List[str] = field(default_factory=list)
    history: bool = False
    defect_warning: bool = False

    def artifact(self, name: str) -> Path:
        return self.evaluation_dir / name

    def prospective(self, name: str) -> Path:
        return self.prospective_dir / name

    def availability(self) -> Dict[str, bool]:
        out = {n: (self.evaluation_dir / n).is_file() for n in self.expected_artifacts}
        out["targets.csv"] = (self.prospective_dir / "targets.csv").is_file()
        out["recommendations.json"] = (self.prospective_dir / "recommendations.json").is_file()
        out["evaluation_manifest.json"] = (self.evaluation_dir / "evaluation_manifest.json").is_file()
        return out

    def to_dict(self) -> Dict[str, Any]:
        avail = self.availability()
        raw = {
            "run_id": self.run_id,
            "label": experiment_label(self.run_id),
            "display_name": experiment_label(self.run_id),
            "internal_label": self.label,
            "status": self.status,
            "scientific_status": self.scientific_status,
            "default": self.default,
            "history": self.history,
            "defect_warning": self.defect_warning,
            "prospective_dir": str(self.prospective_dir.relative_to(PROJECT_ROOT)),
            "evaluation_dir": str(self.evaluation_dir.relative_to(PROJECT_ROOT)),
            "figure_dir": str(self.figure_dir.relative_to(PROJECT_ROOT)),
            "known_limitations": list(self.known_limitations),
            "artifact_availability": avail,
            "complete": all(
                avail.get(n, False)
                for n in (
                    "baseline_comparison.csv",
                    "targets.csv",
                    "window_metrics.csv",
                )
            ),
        }
        return enrich_experiment(raw)


_COMMON_ARTIFACTS = [
    "baseline_comparison.csv",
    "window_metrics.csv",
    "budget_sensitivity.csv",
    "registration_sensitivity.csv",
    "geometry_comparison.csv",
    "failure_cases.csv",
    "ablation_results.csv",
    "random_policy_results.csv",
    "proposed_vs_random.csv",
]


def _registry() -> List[ExperimentRun]:
    return [
        ExperimentRun(
            run_id="v1_historical",
            label="Original Baseline Study",
            status="historical",
            scientific_status="FLAGGED_IMPLEMENTATION_DEFECT",
            prospective_dir=PROJECT_ROOT
            / "experiments"
            / "evaluation_v1_frozen"
            / "prospective_v1",
            evaluation_dir=PROJECT_ROOT / "experiments" / "evaluation_v1_frozen",
            figure_dir=PROJECT_ROOT / "experiments" / "evaluation_v1_frozen" / "figures",
            default=False,
            history=True,
            defect_warning=True,
            known_limitations=[
                "Brass full-frame percentile/filter before evaluation-row crop (spatial leakage)",
                "window_metrics repeated policy-level coverage",
                "Placement LIMITED; validated primary NA",
            ],
            expected_artifacts=_COMMON_ARTIFACTS,
        ),
        ExperimentRun(
            run_id="v2_correction",
            label="Spatially Corrected Study",
            status="corrected",
            scientific_status="CORRECTED_PARTIAL",
            prospective_dir=PROJECT_ROOT
            / "experiments"
            / "measurement_planning_v2_correction"
            / "prospective",
            evaluation_dir=PROJECT_ROOT / "experiments" / "evaluation_v2_correction",
            figure_dir=PROJECT_ROOT / "experiments" / "evaluation_v2_correction" / "figures",
            default=False,
            history=True,
            defect_warning=False,
            known_limitations=[
                "1000-rep random sensitivity was skipped in the original v2 script",
                "window_metrics still policy-level duplicates in v2 artifacts",
                "Vendor SfS comparison deferred in v2",
                "Placement LIMITED; validated primary NA",
            ],
            expected_artifacts=[
                "baseline_comparison.csv",
                "window_metrics.csv",
                "budget_sensitivity.csv",
                "registration_sensitivity.csv",
                "geometry_comparison.csv",
                "failure_cases.csv",
                "ablation_results.csv",
            ],
        ),
        ExperimentRun(
            run_id="v3_completion",
            label="Comprehensive Measurement Study",
            status="complete",
            scientific_status="CORRECTED_COMPLETE",
            prospective_dir=PROJECT_ROOT
            / "experiments"
            / "measurement_planning_v2_correction"
            / "prospective",
            evaluation_dir=PROJECT_ROOT / "experiments" / "evaluation_v3_completion",
            figure_dir=PROJECT_ROOT / "results" / "figures",
            default=True,
            history=False,
            defect_warning=False,
            known_limitations=[
                "Placement LIMITED (conditional nominal stage replay)",
                "Validated primary comparison NA",
                "Directional geometry BLOCKED",
                "EDS quantitative proxy NA",
                "Polymer SE/BSD stage-origin offset → BSD fusion LIMITED",
                "M1 ≡ B5 by design (shared Gmag); not independent",
                "M2 is equal-weight fusion, not calibrated uncertainty",
            ],
            expected_artifacts=_COMMON_ARTIFACTS,
        ),
        # Legacy path kept for explicit selection only — never a silent default
        ExperimentRun(
            run_id="v1_legacy_eval_dir",
            label="Archived Baseline Run",
            status="historical",
            scientific_status="FLAGGED_IMPLEMENTATION_DEFECT",
            prospective_dir=PROJECT_ROOT / "experiments" / "measurement_planning" / "prospective",
            evaluation_dir=PROJECT_ROOT / "experiments" / "evaluation",
            figure_dir=PROJECT_ROOT / "experiments" / "evaluation" / "figures",
            default=False,
            history=True,
            defect_warning=True,
            known_limitations=[
                "Same scientific defects as Original Baseline Study",
                "Retained for provenance comparison only",
            ],
            expected_artifacts=_COMMON_ARTIFACTS,
        ),
    ]


_BY_ID: Dict[str, ExperimentRun] = {r.run_id: r for r in _registry()}


def list_experiments() -> List[Dict[str, Any]]:
    return [r.to_dict() for r in _registry()]


def default_run() -> ExperimentRun:
    """Return the current comprehensive study only — never silently fall back to history."""
    r = _BY_ID[CURRENT_EXPERIMENT_ID]
    avail = r.availability()
    if avail.get("baseline_comparison.csv") and avail.get("targets.csv"):
        return r
    raise FileNotFoundError(
        f"Current experiment {CURRENT_EXPERIMENT_ID} is missing baseline/targets artifacts. "
        "Historical studies are available only by explicit selection — no silent fallback."
    )


def get_run(run_id: Optional[str] = None) -> ExperimentRun:
    if run_id is None or run_id == "" or run_id == "default":
        return default_run()
    if run_id not in _BY_ID:
        raise KeyError(f"Unknown experiment run_id={run_id!r}. Known: {sorted(_BY_ID)}")
    return _BY_ID[run_id]


def require_artifact(run: ExperimentRun, name: str, *, kind: str = "evaluation") -> Path:
    path = run.prospective(name) if kind == "prospective" else run.artifact(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"Artifact {name!r} unavailable for run {run.run_id} "
            f"(path {path}). No silent fallback to another experiment."
        )
    return path
