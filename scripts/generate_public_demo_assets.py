#!/usr/bin/env python3
"""Generate approved public synthetic demo assets (no sponsor data).

Demo seeds 9001–9006 are disjoint from scientific benchmark seeds.
Writes studio/web/public/demo/ specimens, results JSON, and replay records.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.features import generate_candidates  # noqa: E402
from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner  # noqa: E402
from microscientist_core.adaptive.observation_store import ObservationStore  # noqa: E402
from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen  # noqa: E402
from microscientist_core.learning.dataset import CHANNEL_NAMES, normalize_channel  # noqa: E402
from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint  # noqa: E402

OUT = ROOT / "studio" / "web" / "public" / "demo"
CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
FACTORIAL_CSV = ROOT / "experiments" / "adaptive_measurement" / "factorial" / "n100" / "comparison.csv"
RESIDUAL_META = ROOT / "experiments" / "reliability_gated_acquisition" / "complete_validation" / "meta.json"
KERNEL_DEC = ROOT / "experiments" / "representation_learning" / "diagnostics" / "learned_kernel_fix" / "development_decision.json"
MAE_HIST = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "history_seed0.json"

# Documented demonstration seeds — not factorial/residual/eval ranges
DEMO_SPECIMENS = [
    {"id": "synth_relief", "seed": 9001, "scenario": "standard", "label": "Surface relief (synthetic)", "theme": "surface_relief"},
    {"id": "synth_composition", "seed": 9002, "scenario": "composition_dominant", "label": "Composition-dominated contrast (synthetic)", "theme": "composition"},
    {"id": "synth_mixed", "seed": 9003, "scenario": "multi_scale", "label": "Mixed evidence (synthetic)", "theme": "mixed"},
    {"id": "synth_noise", "seed": 9004, "scenario": "ood_noise", "label": "High detector noise (synthetic)", "theme": "high_noise"},
    {"id": "synth_missing_bsd", "seed": 9005, "scenario": "missing_bsd", "label": "Missing BSD (synthetic)", "theme": "missing_bsd"},
    {"id": "synth_partial_afm", "seed": 9006, "scenario": "partial_afm", "label": "Partial AFM support (synthetic)", "theme": "partial_afm"},
]

SIDE, PITCH, BUDGET = 24, 0.05, 5


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def to_png(arr: np.ndarray, path: Path, *, nan_gray: float = 0.15) -> None:
    from PIL import Image

    a = np.asarray(arr, dtype=float)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        img = np.full(a.shape, int(nan_gray * 255), dtype=np.uint8)
    else:
        lo, hi = np.percentile(finite, [2, 98])
        if hi <= lo:
            hi = lo + 1e-6
        n = (a - lo) / (hi - lo)
        n = np.clip(n, 0, 1)
        n = np.where(np.isfinite(a), n, nan_gray)
        img = (n * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="L").save(path)


def write_f16(path: Path, arr: np.ndarray) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr, dtype=np.float16)
    data = a.tobytes()
    path.write_bytes(data)
    return {"path": str(path.relative_to(OUT)), "shape": list(a.shape), "dtype": "float16", "sha256": sha256_bytes(data), "bytes": len(data)}


def load_stats() -> Dict[str, tuple]:
    loaded = load_encoder_checkpoint(CKPT, device="cpu")
    raw = loaded["meta"].get("channel_stats") or {}
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}


def prep_stack(maps: Dict[str, Any]) -> Dict[str, np.ndarray]:
    st = {"se": maps["se"].astype(np.float32)}
    if maps.get("ne") is not None:
        st.update({
            "bsd_ne": maps["ne"].astype(np.float32),
            "bsd_nw": maps["nw"].astype(np.float32),
            "bsd_se": maps["seq"].astype(np.float32),
            "bsd_sw": maps["sw"].astype(np.float32),
        })
    return st


def normalize_patch(stack: Dict[str, np.ndarray], r0: int, c0: int, p: int, stats: Dict[str, tuple]):
    chans, avail = [], []
    for name in CHANNEL_NAMES:
        arr = stack.get(name)
        if arr is None:
            chans.append(np.zeros((p, p), np.float32))
            avail.append(0.0)
            continue
        patch = arr[r0 : r0 + p, c0 : c0 + p].astype(np.float32)
        if patch.shape != (p, p):
            chans.append(np.zeros((p, p), np.float32))
            avail.append(0.0)
            continue
        med, scale = stats.get(name, (0.0, 1.0))
        fill = float(np.nanmedian(patch[np.isfinite(patch)])) if np.isfinite(patch).any() else 0.0
        patch = np.nan_to_num(patch, nan=fill)
        chans.append(normalize_channel(patch, med, scale))
        avail.append(1.0)
    return np.stack(chans).astype(np.float32), np.asarray(avail, np.float32)


def run_recorded_adaptive(maps, cands, side=SIDE) -> Dict[str, Any]:
    cfg = AdaptiveGPConfig(seed=int(maps["seed"]), lengthscale_um=1.5, beta=1.5, redundancy_um=1.2)
    gp = AdaptiveGPPlanner(cands, cfg)
    store = ObservationStore(afm=maps["afm"], side=side, pitch_y_um=PITCH, pitch_x_um=PITCH)
    steps = []
    preds_hist = []
    for k in range(BUDGET):
        maps_pred = gp.prediction_maps_on_candidates()
        # Prefer list-of-dict payloads from planner
        if isinstance(maps_pred, dict):
            for key in ("candidates", "rows", "ucb", "mean"):
                val = maps_pred.get(key)
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    samples = val[:40]
                    break
            else:
                samples = []
        else:
            samples = []
        if not samples:
            pred = gp.predict()
            samples = [
                {
                    "cand_id": c.cand_id, "cy": c.cy, "cx": c.cx,
                    "mean": float(pred["mean"][i]), "std": float(pred["std"][i]),
                    "ucb": float(pred["mean"][i] + 1.5 * pred["std"][i]),
                }
                for i, c in enumerate(cands[:40])
            ]
        prop = gp.propose_next()
        if prop is None:
            break
        store.lock(prop)
        rev = store.reveal()
        obs = bool(rev.get("observable"))
        relief = float(rev["relief"]) if obs and rev.get("relief") is not None else None
        if rev.get("status") == "ok":
            gp.observe(prop["cand_id"], float(relief) if obs else float("nan"), observable=obs)
        steps.append({
            "step": k + 1,
            "cand_id": prop["cand_id"],
            "cy": prop["cy"],
            "cx": prop["cx"],
            "observable": obs,
            "relief": relief,
            "mean": float(prop.get("mean", 0) or 0),
            "std": float(prop.get("std", 0) or 0),
            "notes": "recorded local AFM relief" if obs else "unobservable — budget consumed",
        })
        preds_hist.append({"step": k + 1, "samples": samples, "note": "recorded GP snapshot — not live recompute in public demo"})
    return {
        "label": "SYNTHETIC_RECORDED_REPLAY",
        "mode": "offline_acquisition_replay",
        "not_live_microscope": True,
        "not_newly_computed": True,
        "budget_k": BUDGET,
        "steps": steps,
        "prediction_history": preds_hist,
    }


def export_specimen(spec: Dict[str, Any], stats: Dict[str, tuple], extractor: Optional[EmbeddingExtractor]) -> Dict[str, Any]:
    maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="demo").generate()
    sid = spec["id"]
    base = OUT / "specimens" / sid
    prev = base / "previews"
    arr_dir = base / "arrays"

    channels = {"se": maps["se"]}
    if maps.get("gmag") is not None:
        channels["gmag"] = maps["gmag"]
        channels["qsum"] = maps["qsum"]
        channels["bsd_ne"] = maps["ne"]
        channels["bsd_nw"] = maps["nw"]
        channels["bsd_se"] = maps["seq"]
        channels["bsd_sw"] = maps["sw"]
    channels["afm"] = maps["afm"]
    # Feature maps
    se = maps["se"].astype(float)
    gy, gx = np.gradient(se)
    channels["se_grad"] = np.hypot(gx, gy)

    array_meta = {}
    for name, arr in channels.items():
        to_png(arr, prev / f"{name}.png")
        array_meta[name] = write_f16(arr_dir / f"{name}.f16.bin", arr)

    cands = generate_candidates(
        se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
        side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=8, field_id=sid,
    )
    # Locked top-K by BSD or SE
    if maps.get("gmag") is not None:
        scored = sorted(cands, key=lambda c: -float(c.features[3]))
    else:
        scored = sorted(cands, key=lambda c: -float(c.features[0]))
    locked = []
    used = []
    for c in scored:
        if any(np.hypot(c.y_um - y, c.x_um - x) < 1.2 for y, x in used):
            continue
        locked.append({
            "rank": len(locked) + 1,
            "cand_id": c.cand_id,
            "cy": c.cy, "cx": c.cx, "side": SIDE,
            "r0": c.r0, "c0": c.c0, "r1": c.r1, "c1": c.c1,
            "y_um": c.y_um, "x_um": c.x_um,
            "score": float(c.prior_score),
            "features": [float(x) for x in c.features],
        })
        used.append((c.y_um, c.x_um))
        if len(locked) >= BUDGET:
            break

    # Center patch for ONNX demo
    cy, cx = locked[0]["cy"], locked[0]["cx"] if locked else (128, 128)
    half = 32
    r0, c0 = max(0, cy - half), max(0, cx - half)
    stack = prep_stack(maps)
    x_norm, avail = normalize_patch(stack, r0, c0, 64, stats)
    write_f16(arr_dir / "onnx_patch_x.f16.bin", x_norm)
    (arr_dir / "onnx_patch_avail.f32.bin").write_bytes(avail.astype(np.float32).tobytes())

    embedding = None
    recon_preview = None
    if extractor is not None:
        emb = extractor.embed_patch(stack, r0, c0, 64)
        embedding = emb.astype(float).tolist()
        # Recon via torch for recorded preview (browser will also run ONNX)
        import torch
        from microscientist_core.learning.embeddings import load_encoder_checkpoint as _load
        model = _load(CKPT, "cpu")["model"]
        with torch.no_grad():
            xt = torch.from_numpy(x_norm[None])
            at = torch.from_numpy(avail[None])
            mask = torch.ones(1, 1, 64, 64)
            out = model.forward(xt, at, mask)
            recon_full = out["recon"][0].numpy()  # [C,H,W]
            recon = recon_full[0]  # SE channel preview
        write_f16(arr_dir / "onnx_patch_recon.f16.bin", recon_full.astype(np.float32))
        to_png(recon, prev / "mae_recon_se.png")
        to_png(np.abs(x_norm[0] - recon), prev / "mae_residual_se.png")
        recon_preview = "previews/mae_recon_se.png"

    replay = run_recorded_adaptive(maps, cands)
    (base / "adaptive_replay.json").write_text(json.dumps(replay, indent=2))
    (base / "locked_targets.json").write_text(json.dumps(locked, indent=2))

    meta = {
        "id": sid,
        "label": spec["label"],
        "theme": spec["theme"],
        "seed": spec["seed"],
        "scenario": spec["scenario"],
        "synthetic": True,
        "scientific_benchmark": False,
        "note": "Approved synthetic demonstration specimen — not FusionScope sponsor data",
        "shape": [int(maps["se"].shape[0]), int(maps["se"].shape[1])],
        "pitch_um": PITCH,
        "has_bsd": maps.get("gmag") is not None,
        "has_afm": True,
        "registration": "SYNTHETIC / recorded demo",
        "channels": list(channels.keys()),
        "arrays": array_meta,
        "previews": {k: f"previews/{k}.png" for k in channels},
        "locked_targets": "locked_targets.json",
        "adaptive_replay": "adaptive_replay.json",
        "onnx_patch": {
            "cy": cy, "cx": cx, "r0": r0, "c0": c0, "patch_px": 64,
            "x": "arrays/onnx_patch_x.f16.bin",
            "avail": "arrays/onnx_patch_avail.f32.bin",
            "recon": "arrays/onnx_patch_recon.f16.bin" if (arr_dir / "onnx_patch_recon.f16.bin").is_file() else None,
            "channel_order": list(CHANNEL_NAMES),
            "recorded_embedding": embedding,
            "recorded_recon_shape": [5, 64, 64] if (arr_dir / "onnx_patch_recon.f16.bin").is_file() else None,
            "recon_preview": recon_preview,
        },
        "window_side_px": SIDE,
        "sync_navigation": False,
    }
    (base / "specimen.json").write_text(json.dumps(meta, indent=2))
    return meta


def _finite_json(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_json(v) for v in value]
    return value


def export_scientific_results() -> Dict[str, Any]:
    results_dir = OUT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"synthetic_only": True, "exploratory_real_excluded": True}

    # Factorial aggregate from CSV if present
    factorial = []
    if FACTORIAL_CSV.is_file():
        rows = list(csv.DictReader(FACTORIAL_CSV.open()))
        methods = sorted({r["method"] for r in rows if r.get("K") == "5" or r.get("K") == 5 or str(r.get("K")) == "5"})
        # CSV may use different schema — try coverage column
        for m in methods:
            vals = [float(r["coverage"]) for r in rows if r.get("method") == m and str(r.get("K")) == "5"]
            if not vals:
                continue
            factorial.append({
                "method": m,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
                "source": "experiments/adaptive_measurement/factorial/n100",
            })
    # Fallback to published numbers if CSV schema differs
    if not factorial:
        factorial = [
            {"method": "bsd_magnitude", "mean": 0.3519, "std": 0.0523, "n": 87},
            {"method": "equal_weight_fusion", "mean": 0.3309, "std": 0.0572, "n": 87},
            {"method": "B_classical_adaptive", "mean": 0.2992, "std": 0.0560, "n": 100},
            {"method": "A_classical_static", "mean": 0.2971, "std": 0.0754, "n": 100},
            {"method": "D_learned_adaptive", "mean": 0.0695, "std": 0.1103, "n": 100},
            {"method": "random", "mean": 0.0508, "std": 0.0413, "n": 100},
        ]
        out["factorial_note"] = "Values from frozen RESULTS / DEMO_FACTORIAL_K5 (CSV parse fallback)"
    out["factorial_n100"] = factorial
    (results_dir / "factorial_n100.json").write_text(json.dumps({"rows": factorial, "label": "SYNTHETIC_FACTORIAL_N100"}, indent=2))

    if RESIDUAL_META.is_file():
        residual = _finite_json(json.loads(RESIDUAL_META.read_text()))
        (results_dir / "residual_complete_validation.json").write_text(json.dumps(residual, indent=2))
        out["residual"] = residual
    if KERNEL_DEC.is_file():
        kd = json.loads(KERNEL_DEC.read_text())
        (results_dir / "learned_kernel_diagnostic.json").write_text(json.dumps(kd, indent=2))
        out["kernel_diagnostic"] = kd
    if MAE_HIST.is_file():
        hist = json.loads(MAE_HIST.read_text())
        (results_dir / "mae_training_curve.json").write_text(json.dumps(hist, indent=2))
        out["mae_history_epochs"] = len(hist) if isinstance(hist, list) else len(hist.get("epochs", hist.get("train", [])))

    out["negative_results"] = [
        "Learned MicroEncoder embeddings underperform classical descriptors on n=100 factorial",
        "Learned-kernel lengthscale fix: development NO-GO",
        "Learned gate incremental benefit on residual GP ≈ 0",
        "No overall superiority of residual GP vs BSD magnitude",
    ]
    (results_dir / "summary.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # Prefer Pillow; fall back to imageio/matplotlib if needed
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pillow", "-q"])

    stats = load_stats()
    extractor = None
    if CKPT.is_file():
        loaded = load_encoder_checkpoint(CKPT, device="cpu")
        extractor = EmbeddingExtractor(loaded["model"], stats=stats, device="cpu")

    catalog = []
    for spec in DEMO_SPECIMENS:
        print("exporting", spec["id"], spec["scenario"], flush=True)
        catalog.append(export_specimen(spec, stats, extractor))

    sci = export_scientific_results()
    index = {
        "synthetic": True,
        "sponsor_data": False,
        "demo_seed_range": "9001-9006",
        "scientific_seed_ranges_excluded": ["1-30", "1000-1099", "2000-2039", "3000+"],
        "specimens": catalog,
        "results": "results/summary.json",
        "limitations": [
            "All specimens are synthetic_world_v2 demonstrations",
            "Adaptive logs are recorded offline replays — not newly computed live GP unless labeled",
            "MicroEncoder is experimental; classical methods remain defaults",
        ],
    }
    (OUT / "catalog.json").write_text(json.dumps(index, indent=2))
    # Keep legacy preview paths for older demo router
    legacy = OUT / "previews"
    legacy.mkdir(exist_ok=True)
    import shutil
    src = OUT / "specimens" / "synth_relief" / "previews"
    for name in ("se.png", "gmag.png", "afm.png"):
        if (src / name).is_file():
            shutil.copy2(src / name, legacy / name)
    if (OUT / "specimens" / "synth_relief" / "previews" / "mae_recon_se.png").is_file():
        shutil.copy2(OUT / "specimens" / "synth_relief" / "previews" / "mae_recon_se.png", legacy / "mae_recon.png")
        shutil.copy2(OUT / "specimens" / "synth_relief" / "previews" / "mae_residual_se.png", legacy / "mae_residual.png")

    print(json.dumps({"n_specimens": len(catalog), "results_keys": list(sci.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
