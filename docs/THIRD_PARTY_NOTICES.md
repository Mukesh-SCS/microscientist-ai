# Third-party notices

The MicroScientist AI project license (see `LICENSE`) covers original project code and documentation.
It does **not** grant rights to third-party datasets, sponsor packages, or runtime components listed below.

## Runtime / tooling (public demo)

| Component | Use | Notes |
| --- | --- | --- |
| onnxruntime-web | Browser WASM ONNX inference | Separate license from Microsoft/ONNX Runtime project |
| React / Vite / Tailwind / Recharts / Lucide | Studio UI | Respective open-source licenses via npm |
| FastAPI / NumPy / SciPy / PyTorch (connected mode) | Local research stack | Respective open-source licenses |

## Models

Public MicroEncoder ONNX weights under `studio/web/public/models/` were trained on **synthetic** `synthetic_world_v2` data only.
They are labeled **EXPERIMENTAL** and are **not** a claim of superiority over classical survey descriptors.
Redistribution of these synthetic-trained weights is intended for demonstration/research of this repository’s public demo; do not treat them as certified measurement models.

## Datasets

Sponsor FusionScope / challenge packages under `data/` and `audit_sources/` are **not** redistributed in the public release ZIP or GitHub Pages build.
Do not assume the project MIT license applies to those materials.
