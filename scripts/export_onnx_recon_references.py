"""Write recorded reconstruction tensors for public demo specimens (no retrain).

Uses the shipped ONNX recon graph + existing onnx_patch_x/avail binaries.
Safe to re-run; does not modify frozen factorial results.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC_ROOT = ROOT / "studio" / "web" / "public" / "demo" / "specimens"
MODELS = ROOT / "studio" / "web" / "public" / "models"
CFG = json.loads((MODELS / "model_config.json").read_text())


def f16_to_f32(buf: bytes) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16)
    return u16.view(np.float16).astype(np.float32)


def write_f16(path: Path, arr: np.ndarray) -> None:
    path.write_bytes(np.asarray(arr, dtype=np.float32).astype(np.float16).tobytes())


def main() -> None:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("onnxruntime required: pip install onnxruntime") from exc

    recon_path = MODELS / CFG["files"]["reconstruction_onnx"]
    sess = ort.InferenceSession(str(recon_path), providers=["CPUExecutionProvider"])
    n = 0
    for specimen_dir in sorted(SPEC_ROOT.iterdir()):
        meta_path = specimen_dir / "specimen.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        patch = meta.get("onnx_patch") or {}
        x_rel = patch.get("x")
        a_rel = patch.get("avail")
        if not x_rel or not a_rel:
            continue
        x = f16_to_f32((specimen_dir / x_rel).read_bytes())
        avail = np.frombuffer((specimen_dir / a_rel).read_bytes(), dtype=np.float32)
        channels = len(patch.get("channel_order") or []) or 5
        px = int(patch.get("patch_px") or 64)
        x = x.reshape(1, channels, px, px)
        avail = avail.reshape(1, channels)
        mask = np.ones((1, 1, px, px), dtype=np.float32)
        out = sess.run(None, {"x": x, "avail": avail, "mask": mask})
        # outputs: recon, embedding (order from model_config)
        names = [o.name for o in sess.get_outputs()]
        recon = out[names.index("recon")] if "recon" in names else out[0]
        recon = np.asarray(recon, dtype=np.float32)[0]  # [C,H,W]
        out_bin = specimen_dir / "arrays" / "onnx_patch_recon.f16.bin"
        write_f16(out_bin, recon)
        patch["recon"] = "arrays/onnx_patch_recon.f16.bin"
        patch["recorded_recon_shape"] = list(recon.shape)
        # Flatten SE channel preview stats only — full tensor is the binary
        patch["recorded_recon_se_stats"] = {
            "mean": float(recon[0].mean()),
            "std": float(recon[0].std()),
            "min": float(recon[0].min()),
            "max": float(recon[0].max()),
        }
        meta["onnx_patch"] = patch
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        n += 1
        print(f"wrote {out_bin.relative_to(ROOT)} shape={recon.shape}")
    print(f"done specimens={n}")


if __name__ == "__main__":
    main()
