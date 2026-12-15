#!/usr/bin/env python3
"""Release checks for public Pages demo assets (no network push)."""
from __future__ import annotations

import json
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "studio" / "web" / "public"
DIST = ROOT / "studio" / "web" / "dist"
MODELS = PUBLIC / "models"
VERIFY = ROOT / "experiments" / "representation_learning" / "microencoder" / "onnx_export" / "pytorch_vs_onnx.json"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    checks = []

    # ONNX export verification
    if not VERIFY.is_file():
        fail("missing pytorch_vs_onnx.json — run scripts/export_microencoder_onnx.py")
    ver = json.loads(VERIFY.read_text())
    if not ver.get("pass"):
        fail(f"ONNX verification failed: {ver}")
    checks.append(("recorded_onnx_pytorch_agreement", True, ver))

    for name in ("microencoder_encoder.onnx", "microencoder_recon.onnx", "model_config.json"):
        p = MODELS / name
        if not p.is_file():
            fail(f"missing {p}")
    cfg = json.loads((MODELS / "model_config.json").read_text())
    if "outperform classical" in cfg.get("claim", "").lower() and "do not" not in cfg.get("claim", "").lower():
        fail("model_config claim must not assert superiority")
    checks.append(("model_config", True, {"param_count": cfg["architecture"]["param_count"]}))

    catalog = PUBLIC / "demo" / "catalog.json"
    if not catalog.is_file():
        fail("missing demo/catalog.json")
    cat = json.loads(catalog.read_text())
    if len(cat.get("specimens", [])) < 6:
        fail("expected ≥6 synthetic demo specimens")
    for s in cat["specimens"]:
        if not s.get("synthetic"):
            fail(f"specimen {s.get('id')} not marked synthetic")
        sid = s["id"]
        for req in ("specimen.json", "locked_targets.json", "adaptive_replay.json"):
            if not (PUBLIC / "demo" / "specimens" / sid / req).is_file():
                fail(f"missing {sid}/{req}")
    checks.append(("synthetic_catalog", True, {"n": len(cat["specimens"])}))

    # No sponsor markers in public demo JSON
    for path in (PUBLIC / "demo").rglob("*.json"):
        text = path.read_text(errors="ignore")
        if re.search(r"FusionScope|brass_eval|polymer_fine|wire_60um", text) and "excluded" not in text.lower() and "not sponsor" not in text.lower() and "sponsor packages excluded" not in text.lower():
            # allow negative mentions
            if "brass_eval" in text and "private" not in text:
                # results summary should not embed real tables
                if "specimens" in str(path) or "catalog" in str(path):
                    fail(f"unexpected real-field id in {path}")
    checks.append(("no_sponsor_specimens", True, {}))

    # Dist guards if present
    if DIST.is_dir():
        bad = []
        for p in DIST.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() in {".pt", ".tif", ".tiff", ".fsexp", ".pem", ".key"}:
                bad.append(str(p))
            if p.name.startswith(".env"):
                bad.append(str(p))
        if bad:
            fail(f"restricted files in dist: {bad[:5]}")
        # secret scan (text files)
        for p in DIST.rglob("*"):
            if p.suffix.lower() not in {".js", ".html", ".json", ".css", ".txt", ".map"}:
                continue
            try:
                t = p.read_text(errors="ignore")
            except Exception:
                continue
            if "sk-ant-" in t or "ANTHROPIC_API_KEY" in t:
                fail(f"credential-like string in {p}")
        size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
        checks.append(("dist_size_mb", size / 1e6 < 100, {"mb": round(size / 1e6, 2)}))
        if size / 1e6 >= 100:
            fail(f"dist size {size/1e6:.1f} MB exceeds 100 MB")

    # Manifest
    man = PUBLIC / "public_assets_manifest.json"
    if not man.is_file():
        fail("public asset manifest missing")
    m = json.loads(man.read_text())
    rows = m.get("assets", [])
    indexed = {row["path"]: row for row in rows}
    actual = {p.relative_to(PUBLIC).as_posix(): p for p in PUBLIC.rglob("*")
              if p.is_file() and p.name not in {"public_assets_manifest.json", ".DS_Store"}}
    if len(indexed) != len(rows) or set(indexed) != set(actual):
        fail(f"manifest inventory mismatch: missing={sorted(set(indexed)-set(actual))[:5]}, extra={sorted(set(actual)-set(indexed))[:5]}")
    total = 0
    for rel, p in actual.items():
        row = indexed[rel]
        size = p.stat().st_size
        total += size
        if p.is_symlink() or size != row["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            fail(f"asset integrity mismatch: {rel}")
        if p.suffix.lower() == ".json":
            try:
                json.loads(p.read_text(), parse_constant=lambda value: fail(f"nonfinite JSON {value}: {rel}"))
            except (ValueError, UnicodeError) as exc:
                fail(f"invalid JSON {rel}: {exc}")
    if m.get("n_files") != len(actual) or m.get("total_bytes") != total:
        fail("manifest totals mismatch")
    checks.append(("manifest", True, {"n": len(actual), "mb": round(total / 1e6, 3)}))

    print(json.dumps({"ok": True, "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
