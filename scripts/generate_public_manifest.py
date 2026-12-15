#!/usr/bin/env python3
"""Generate SHA-256 manifest for every public model/dataset asset under studio/web/public."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "studio" / "web" / "public"
OUT = ROOT / "studio" / "web" / "public" / "public_assets_manifest.json"
RESULTS_OUT = ROOT / "results" / "public_assets_manifest.json"

EXCLUDE_NAMES = {".DS_Store", "generate.log"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(rel: str) -> dict:
    if rel.startswith("models/"):
        return {
            "kind": "model",
            "source": "exported from experiments/representation_learning/microencoder/mae/best_seed0.pt",
            "redistribution": "APPROVED_SYNTHETIC_PUBLIC_DEMO",
        }
    if rel.startswith("demo/specimens/") or rel.startswith("demo/results/") or rel.startswith("demo/catalog"):
        return {
            "kind": "synthetic_dataset",
            "source": "synthetic_world_v2 demo seeds 9001–9006",
            "redistribution": "APPROVED_SYNTHETIC_PUBLIC_DEMO",
        }
    if rel.startswith("demo/"):
        return {
            "kind": "figure_or_preview",
            "source": "recorded experimental artifacts / synthetic previews",
            "redistribution": "APPROVED_SYNTHETIC_PUBLIC_DEMO",
        }
    if rel.startswith("ort/"):
        return {
            "kind": "runtime",
            "source": "onnxruntime-web WASM",
            "redistribution": "THIRD_PARTY_LICENSE_ONNXRUNTIME",
        }
    return {"kind": "static", "source": "studio/web/public", "redistribution": "PUBLIC"}


def main() -> int:
    rows = []
    total = 0
    for path in sorted(PUBLIC.rglob("*")):
        if not path.is_file():
            continue
        if path.name in EXCLUDE_NAMES:
            continue
        rel = str(path.relative_to(PUBLIC)).replace("\\", "/")
        if rel == "public_assets_manifest.json":
            continue
        digest = sha256_file(path)
        size = path.stat().st_size
        total += size
        meta = classify(rel)
        rows.append({
            "path": rel,
            "bytes": size,
            "sha256": digest,
            **meta,
        })
    manifest = {
        "generated_by": "scripts/generate_public_manifest.py",
        "n_files": len(rows),
        "total_bytes": total,
        "total_mb": round(total / 1e6, 3),
        "notes": [
            "Public browser assets are downloadable; UI-hidden reference channels are not a security boundary.",
            "No FusionScope sponsor data, credentials, or private checkpoints.",
            "MicroEncoder ONNX is an experimental research model.",
        ],
        "assets": rows,
    }
    OUT.write_text(json.dumps(manifest, indent=2))
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"n_files": len(rows), "total_mb": manifest["total_mb"], "out": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
