# MicroScientist AI

**Self-Supervised Representation Learning and Uncertainty-Guided Adaptive Acquisition for Correlative Microscopy**

*Find It, Measure It* · Microscopy Hackathon 3 · Challenge 1.22  
Mukesh Mani Tripathi and Priyanka Dwibedi

Offline acquisition-replay research system for reliability-aware measurement planning: a scientific engine (`microscientist_core`) plus **MicroScientist AI Studio** (React + FastAPI), with optional Claude scientific-agent tooling.

**Live Demo (GitHub Pages):** [https://mukesh-scs.github.io/microscientist-ai/](https://mukesh-scs.github.io/microscientist-ai/)  
*(Public synthetic demonstration — recorded replay; enable Pages after approved push.)*

## Research question

Can self-supervised microscopy survey representations and uncertainty-guided sequential acquisition improve discovery of scientifically informative regions under **limited measurement budgets** and **unreliable multimodal evidence**?

We evaluate this with frozen static planners (Challenge 1.22 primary track), a controlled synthetic factorial benchmark, and exploratory real-specimen replay. Combining Gaussian processes with self-supervised learning is treated as an **engineering evaluation**, not a claim of broad methodological novelty.

## Highlights

| Area | Status |
| --- | --- |
| Static survey → K=5 window planning (B0–B5, M1, M2) | Frozen · default experiment `v3_completion` |
| Registration / directional geometry | **LIMITED** / **BLOCKED** (retained) |
| Corrected factorial n=100 (64 px embeddings) | BSD **0.352** > classical adaptive **0.299** ≫ learned **0.069** |
| Independent residual GP (seeds 2000–2039) | Residual − classical adaptive **+5.14 pp** (95% CI **+3.49…+6.88**); trails BSD; prior explains most; learned gate n.s. |
| Learned-kernel lengthscale fix | Development **NO-GO**; further GPU training unnecessary |
| Exploratory real physical-window replay | Stage-mapped native AFM · **EXPLORATORY / LIMITED · excluded from headline** |
| MicroEncoder masked survey autoencoder | Negative scientific result (preserved); public ONNX demo is experimental |
| Claude + Studio Adaptive Investigation | Server-owned lock→reveal; public Pages has **no** API key |

Central scientific narrative, tables, and negative findings: **[`RESULTS.md`](RESULTS.md)** (authoritative final results first).

Studio methods (classical defaults): BSD Detector Magnitude · SE Gradient Analysis · Multimodal Evidence Fusion · Static / Adaptive Gaussian Process · Physics-Informed Residual Gaussian Process · Experimental Learned Representation Planner (not default / not claimed superior).

## Repository layout

| Path | Role |
| --- | --- |
| `microscientist_core/` | Scientific engine (scoring, policies, adaptive, learning) |
| `microscientist_core/adaptive/` | MicroAdaptive: candidates, GP surrogate, UCB, sessions |
| `microscientist_core/learning/` | MicroEncoder: dataset, MAE/AE, training, embeddings |
| `studio/api/` | FastAPI bridge, Claude tools, adaptive session API |
| `studio/web/` | React + TypeScript + Tailwind Studio UI |
| `experiments/` | Frozen eval/planning + `adaptive_measurement/` + `representation_learning/` |
| `splits/` | Immutable protocol / parameter freezes |
| `results/` | Tables and figures |
| `docs/` | Dataset, methodology, protocol, limitations |
| `scripts/` | Studio launcher, demo, public release zip |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.

# Verify frozen protocol hashes
python -c "from microscientist_core.protocol import verify_freeze_hash; assert verify_freeze_hash()"

# Public tests (no private sponsor data required)
python -m pytest -m "not integration" -q
python -m unittest test_baseline -q
```

Optional CUDA PyTorch (MicroEncoder training / embedding extraction):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Studio UI

Node 20+ required.

```bash
chmod +x scripts/run_studio.sh scripts/demo_two_minute.sh
bash scripts/run_studio.sh
# API :8000 · UI http://127.0.0.1:5173
```

Without FusionScope packages, use the **synthetic_demo** field for the full UI workflow (including **Adaptive Investigation** with Play / Pause). Mounted packages under `data/` enable live SEM/AFM previews of sponsor fields.

Default Studio experiment: **Comprehensive Measurement Study** (`v3_completion`). Historical `v1` / `v2` remain selectable.

### GitHub Pages (public synthetic demo)

### Public demo assets (ONNX + synthetic)

```bash
# Export MicroEncoder MAE → ONNX (CPU; no retraining)
python scripts/export_microencoder_onnx.py

# Generate approved synthetic demo specimens (seeds 9001–9006)
python scripts/generate_public_demo_assets.py

# SHA-256 manifest for every public asset
python scripts/generate_public_manifest.py

# Verify ONNX agreement + catalog + dist guards
python scripts/verify_public_demo.py
```

Browser inference uses `onnxruntime-web` (WASM). MicroEncoder remains an **experimental** research model — classical methods stay the scientific defaults.


Standalone browser demo — **no** FastAPI, GPU, private datasets, or Claude keys.

```bash
cd studio/web
npm ci
npm run build:pages
npm run preview -- --base /microscientist-ai/
# open http://127.0.0.1:4173/microscientist-ai/
```

Workflow: `.github/workflows/deploy-pages.yml` (builds with `VITE_BASE_PATH=/microscientist-ai/`, `VITE_DEMO_MODE=true`).  
Enable **Settings → Pages → GitHub Actions** on the repository after an approved push. Do not publish secrets, `.pt` weights, or sponsor data.

**Deploy after owner approval**

1. Push the approved branch to GitHub (owner only).
2. Repository **Settings → Pages → Source: GitHub Actions**.
3. Confirm workflow `deploy-pages.yml` succeeds; site is at `https://<owner>.github.io/microscientist-ai/`.
4. Public site must remain demo-mode only (synthetic assets + browser WASM ONNX; no FastAPI, no Claude keys).
5. Verify SHA-256 via `python scripts/verify_public_demo.py` against the published tree if needed.

Connected scientific mode (local or secured HTTPS API): set `VITE_DEMO_MODE=false` and `VITE_API_BASE=https://…` in `studio/web/.env` (see `.env.example`). Claude keys remain server-side only; public Claude exposure requires auth, rate limits, and restricted CORS.

### Docker

```bash
docker compose build && docker compose up
# http://127.0.0.1:8000  (API + built UI when MICROSCIENTIST_SERVE_STATIC=1)
# Honors PORT (default 8000); binds 0.0.0.0 inside the container
```

Runtime image uses `requirements-prod.txt` (no PyTorch/CUDA). Training/export extras: `requirements-dev.txt`.  
Raw sponsor datasets are **not** baked into the image. Missing `data/` does not block startup — use **synthetic_demo**.

### Render (connected Studio)

Blueprint: [`render.yaml`](render.yaml) — single Docker web service, health check `/api/health`.

1. Connect the GitHub repo in Render → **Blueprint** → apply `render.yaml` (or create a Docker web service manually).
2. Confirm env defaults: `MICROSCIENTIST_SERVE_STATIC=1`, `MICROSCIENTIST_AI_OFFLINE=1`, `MICROSCIENTIST_PUBLIC_CLAUDE=0`.
3. Do **not** set `ANTHROPIC_API_KEY` until judge access is intentionally enabled.
4. Optional judge Claude later (still not public): set secrets `JUDGE_ACCESS_TOKEN` (≥16 chars), `ANTHROPIC_API_KEY`, then `MICROSCIENTIST_AI_OFFLINE=0` and `MICROSCIENTIST_PUBLIC_CLAUDE=1`. Call `/api/agent/ask` or `/stream` with `Authorization: Bearer <JUDGE_ACCESS_TOKEN>`. Unauthenticated asks fall back offline.
5. Free **512 MB** plan: single worker; see `results/render_memory_probe.json` before enabling heavy concurrent adaptive sessions.

GitHub Pages remains the **independent** offline synthetic demo (`npm run build:pages` / `deploy-pages.yml`) — not replaced by Render.

## Scientific workflow (conceptual)

1. **Survey** — SE and available BSD only (prospective inputs).
2. **Plan** — static policies or sequential MicroAdaptive (GP-UCB).
3. **Lock** — hash requested windows before any AFM reveal.
4. **Reveal** — local recorded observation only (server-enforced).
5. **Score** — top-decile AFM-gradient coverage is **scoring-only**; never used inside the adaptive loop.

The online adaptive reward is a **local AFM relief / gradient summary** on valid pixels of the requested region. Unobservable regions consume budget and are logged as missing — no free replacement, no encoding as zero relief.

## Experiments

### Frozen Challenge track (primary)

Prospective policies on brass / polymer / wire under conditional nominal placement. Correction records `v1` → `v2` → `v3` are preserved; freezes are not overwritten.

```bash
python scripts/run_evaluation.py   # verifies prospective hashes first
```

### Adaptive measurement

```bash
# Reproducibility drivers (frozen science; no new training)
python experiments/adaptive_measurement/run_registration_feasibility.py
python experiments/adaptive_measurement/run_synthetic_benchmark.py
python experiments/adaptive_measurement/run_factorial_benchmark.py
python experiments/adaptive_measurement/run_exploratory_real.py   # needs mounted data; EXPLORATORY only
```

These scripts are part of the public release allowlist. Real-specimen exploratory runs remain **EXPLORATORY / LIMITED** and are excluded from headline claims.

### Representation learning (MicroEncoder)

```bash
# Requires CUDA torch + GPU
python experiments/representation_learning/run_microencoder_train.py
python experiments/representation_learning/run_representation_eval.py
python experiments/representation_learning/run_linear_probe.py
```

Synthetic pretraining uses development specimens only. Held-out AFM / EDS / evaluation imagery are **not** training targets. Checkpoints (`.pt`) are kept locally; the public release zip omits weight files by default.

## Claude scientific agent

Studio can run a multi-step Anthropic tool agent over frozen tables and adaptive sessions. Keys load only from project-root `.env` on the server — never exposed to the frontend or release zip.

Adaptive tools (engine computes numerical decisions; Claude coordinates):

`start_investigation` · `inspect_available_evidence` · `propose_next_measurement` · `inspect_prediction` · `inspect_uncertainty` · `lock_measurement` · `reveal_recorded_observation` · `update_scientific_model` · `summarize_investigation`

Deterministic offline assistant remains available without an API key.

## Key scientific limitations

- Real-data **registration remains LIMITED**; validated primary comparison **NA**.
- Directional geometry **BLOCKED**; quantitative EDS proxy **NA** where support is insufficient.
- Real runs on previously examined specimens are labeled **EXPLORATORY** — not independent validation.
- On the current synthetic factorial, **learned embeddings alone underperform** classical survey features; adaptive vs static classical is a small, non-significant edge at K=5.
- Synthetic success **does not** establish real-instrument performance.

See `RESULTS.md` for full tables, bootstrap intervals, and negative findings.

## Reproducibility and release

| Item | Location |
| --- | --- |
| Protocol / parameter freeze hashes | `RESULTS.md` header · `splits/` |
| Public release zip | `bash scripts/make_public_release_zip.sh microscientist-ai-final-release.zip` |
| Allowlist | `configs/public_release_allowlist.txt` |
| Final acceptance log | `results/release_validation.json` |
| Browser validation | `results/browser_validation/` |

Protocol freeze SHA-256 must verify before trusting scores. Prospective targets are hashed before AFM scoring.

## License and data

- Code: MIT ([`LICENSE`](LICENSE))
- Cite: [`CITATION.cff`](CITATION.cff)
- **Do not publish** sponsor raw datasets, `.fsexp` containers, secrets, or restricted figures
- **Do not push or publish until the project owner approves**
