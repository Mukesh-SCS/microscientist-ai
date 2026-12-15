# MicroScientist AI: Evidence-Guided Correlative Microscopy and Adaptive Measurement Planning

**Self-supervised microscopy representations, physics-informed Gaussian process acquisition, and evidence-grounded scientific agents.**

*Find It, Measure It* · Microscopy Hackathon 3 · Challenge 1.22  
**Team:** Mukesh Mani Tripathi · Priyanka Dwibedi

| Try it | URL |
| --- | --- |
| **GitHub Pages** (offline synthetic demo) | https://mukesh-scs.github.io/microscientist-ai/ |
| **Render** (connected Studio API + UI) | https://microscientist-ai.onrender.com/ |
| **Source** | https://github.com/Mukesh-SCS/microscientist-ai |

**Problem.** Under a fixed AFM budget, which survey regions should be measured when SE/BSD evidence is incomplete, registration is imperfect, and learned embeddings may not help?

**Solution.** Frozen classical planners, a controlled synthetic factorial, physics-informed residual GPs, and a Studio that keeps Claude server-side with spend controls. Public Pages never call Claude or a private backend.

---

## Research question

Can self-supervised microscopy survey representations and uncertainty-guided sequential acquisition improve discovery of scientifically informative regions under **limited measurement budgets** and **unreliable multimodal evidence**?

We evaluate this with frozen static planners (Challenge 1.22 primary track), a controlled synthetic factorial benchmark, and exploratory real-specimen replay. Combining Gaussian processes with self-supervised learning is treated as an **engineering evaluation**, not a claim of broad methodological novelty.

## Live applications

| Capability | GitHub Pages | Render (connected) |
| --- | --- | --- |
| Six approved synthetic specimens | Recorded arrays + replay | Server-side `synthetic_world_v2` (same seeds 9001–9006) |
| Adaptive investigation | Recorded replay only | Live server-side GP session |
| Brass / polymer / wire imagery | Not shipped | Research Results tables; imagery only if mounted |
| Claude scientific agent | **Never** | Optional; judge access code + durable spend ledger |
| ONNX MicroEncoder demo | Browser WASM | Same demo assets when static served |

## Headline results (authoritative: [`RESULTS.md`](RESULTS.md))

| Finding | Value |
| --- | --- |
| Corrected factorial | n=100 synthetic specimens |
| Classical adaptive GP coverage | ≈ 0.299 |
| Static classical GP | ≈ 0.297 |
| Learned adaptive planner | ≈ 0.069 |
| BSD magnitude (87 eligible) | ≈ 0.352 |
| Classical adaptive vs static | Statistically inconclusive |
| Independent residual GP | 40 specimens; ≈ +5.14 pp vs classical adaptive |
| Physics prior | Explains most of the residual gain |
| Real adaptive experiments | Exploratory — excluded from headline |

Do **not** claim validated real-world improvement, calibrated physical geometry, or instrument-time savings.

## System architecture

```
Survey SE/BSD → static / GP-UCB / residual planners → lock K windows → reveal AFM (server-owned)
                      ↑
              MicroScientist Studio (React)
                      ↕  same-origin /api
              FastAPI + microscientist_core
                      ↕  optional
              Claude tools (judge auth + spend ledger)
```

Pages build sets `VITE_DEMO_MODE=true` and serves recorded synthetic artifacts in-browser only.

## Scientific contributions

1. Frozen Challenge 1.22 static planners with correction records (v1→v2→v3) preserved.
2. Synthetic factorial + independent residual GP evaluation with negative learned-representation results retained.
3. Studio adaptive investigation with server-owned lock/reveal (clients cannot self-authorize AFM).
4. Public connected profile: six synthetic specimens; sponsor imagery never substituted.

## Honest limitations

Registration remains **LIMITED**; directional geometry **BLOCKED**. Learned embeddings underperform classical descriptors on the synthetic factorial. Adaptation gains vs static classical GP are inconclusive. Synthetic success does not establish instrument performance. Recorded synthetic references in the browser are **not confidential**. See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Installation (Windows / Linux, CPU)

```bash
python3 -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.   # Windows PowerShell: $env:PYTHONPATH="."

python -c "from microscientist_core.protocol import verify_freeze_hash; assert verify_freeze_hash()"
python -m pytest -m "not integration" -q
python -m unittest test_baseline -q
```

### Studio UI

Node 20+.

```bash
# Linux/macOS
bash scripts/run_studio.sh
# API :8000 · UI http://127.0.0.1:5173

# Windows (typical)
cd studio/web && npm ci && npm run dev
# separate terminal:
uvicorn studio.api.main:app --reload --port 8000
```

Copy [`.env.example`](.env.example) → `.env` for local Claude (server-side only).

### Docker

```bash
docker compose build && docker compose up
# http://127.0.0.1:8000  (API + UI when MICROSCIENTIST_SERVE_STATIC=1)
```

CPU-only `requirements-prod.txt`. No sponsor datasets in the image.

### Protected Claude (Render)

Keep Claude **disabled** until P0 spend-ledger and auth tests pass. Public Claude requires a durable **Postgres** ledger (`DATABASE_URL`); SQLite is local/dev only (`AI_SPEND_ALLOW_SQLITE=1`). Reservations that exceed the request cap are **rejected** (never silently clipped). Round cost is estimated from the **counted** system/tools/messages context using official Anthropic category rates (5‑minute cache-write for input upper bound + max output) — not a fixed 6 000-token × multiplier formula. Interrupted provider calls charge reserved amounts conservatively. Neon schemas created before `settled_usd` / `overspend` are migrated with additive `ALTER TABLE … IF NOT EXISTS` (no drops).

| Variable | Suggested |
| --- | --- |
| `MICROSCIENTIST_AI_OFFLINE` | `1` until ready |
| `MICROSCIENTIST_PUBLIC_CLAUDE` | `0` until ready |
| `JUDGE_ACCESS_TOKEN` | ≥16 chars (dashboard secret) |
| `ANTHROPIC_API_KEY` | dashboard secret |
| `AI_GLOBAL_SPEND_CAP_USD` | `5` (zero disables spending) |
| `AI_SESSION_SPEND_LIMIT_USD` | `0.50` |
| `AI_REQUEST_SPEND_LIMIT_USD` | `0.10` |
| `AI_IDENTITY_SPEND_LIMIT_USD` | `2` |
| `AI_MAX_CONCURRENT_REQUESTS` | `1` |
| `AI_MAX_TOOL_ROUNDS` | `4` |
| `AI_MAX_OUTPUT_TOKENS` | `1024` (avoid dashboard overrides like 4096 with stale reserve logic) |
| `AI_RATE_LIMIT_PER_WINDOW` | `3` |
| `AI_RATE_LIMIT_WINDOW_S` | `60` |
| `DATABASE_URL` | Neon pooled URL (`…-pooler…neon.tech/…?sslmode=require`) — required for public Claude |
| `AI_SPEND_POOL_MAX` | `3` (bounded pool) |
| `MICROSCIENTIST_DEPLOYMENT_PROFILE` | `public_connected` |

Judges unlock via Studio **Unlock Claude** (HTTPS/same-origin + bearer in memory only). Credentials are checked before ledger initialization; unlock fails closed when Postgres is unavailable. Public deployments default to Sonnet only. Anonymous visitors get the deterministic assistant. Pages builds never attach credentials. Claude security is operational access control + spend caps — not a claim of formal verification.

## Documentation

| Doc | Content |
| --- | --- |
| [`RESULTS.md`](RESULTS.md) | Authoritative results + corrections |
| [`docs/DATASET.md`](docs/DATASET.md) | Real/synthetic data, scales, redistribution |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Planners, MAE, GP-UCB, residual GP, Claude tools |
| [`docs/EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md) | Dated protocol + current experiment index |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Scientific and deployment limits |
| [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) | Licenses and notices |

## Dataset access and redistribution

Sponsor FusionScope packages are **not** redistributed in this repository or Docker image. Public demo uses approved synthetic seeds 9001–9006 (`synthetic_world_v2`). Contact the hackathon organizers for restricted data access.

## Citation and license

Please cite this repository and [`RESULTS.md`](RESULTS.md) when referencing the corrected factorial and residual evaluations. See `LICENSE` and [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md). Acknowledgments: Microscopy Hackathon 3 organizers and Quantum Design / FusionScope for challenge datasets (restricted).

---

## Repository layout

| Path | Role |
| --- | --- |
| `microscientist_core/` | Scientific engine |
| `studio/api/` | FastAPI, Claude tools, spend ledger, synthetic profile |
| `studio/web/` | React Studio UI |
| `experiments/` | Frozen evaluation artifacts |
| `splits/` | Immutable protocol freezes |
| `results/` | Tables, figures, validation |
| `docs/` | Publication documents |
| `scripts/` | Launchers, demo asset generation, browser checks |
