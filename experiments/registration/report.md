# Day 1 / Phase 1 report

## Commands executed

```bash
.venv/bin/python -m pip install tifffile scikit-image matplotlib pandas pytest PyYAML
.venv/bin/python -m pip check
.venv/bin/python -m unittest -q
.venv/bin/python -m microscientist_core.cli freeze
.venv/bin/python -m microscientist_core.cli paths
.venv/bin/python -m microscientist_core.cli inventory
PYTHONPATH=. .venv/bin/python scripts/check_integrity.py
PYTHONPATH=. .venv/bin/python scripts/run_registration_diagnostics.py
PYTHONPATH=. .venv/bin/python -m pytest -q
PYTHONPATH=. .venv/bin/python -m unittest -q
```

## Environment

See `docs/ENVIRONMENT.md`. Python 3.10.12 isolated `.venv`. No PyTorch.

## Archive / dataset

| Item | Value |
| --- | --- |
| Archive SHA-256 | `a7d002b980aff8901a7e37839103cdb82cb6049bf1d7ddb40589baba1d6ae91c` |
| Size | 705527304 (match) |
| CRC | outer + three inner OK |
| Inventory channels | 263 |
| Integrity matched open files | brass 94, polymer 122, wire 42 |

## Protocol

| Item | Value |
| --- | --- |
| Freeze SHA-256 | `13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8` |
| Seed | 20261215 |
| K | 5 |
| Created before development pixels | yes |

## Development registration (measured)

### Brass rows `[0,400)`

- Nominal AFM overlap inside development crop: **n_valid = 23055** (thin strip; AFM mainly overlaps lower SEM rows that fall in evaluation).
- Nominal magnitude correlation on validation support: **NA (NaN)** — insufficient stable agreement.
- Translation search: no usable finite improvement (`search_best_corr_fit` NA).
- Sponsor landmark **not** used for independent estimate.

### Polymer broad

- n_valid = 415380
- Nominal |G| correlation vs AFM gradient: **0.0044** (near zero)
- `regionIsCorrelated` false in metadata

### Wire

- No Phase 1 quantitative placement validation on 60 µm field (evaluation-only).
- Quadrants absent.

## Quadrant orientation (measured)

| Field | Best candidate | score | Decision |
| --- | --- | --- | --- |
| Brass dev | `swap_flip_x` | 0.019 | **AMBIGUOUS** — refuse directional claims |
| Polymer broad | `swap_flip_x` | 0.024 | **AMBIGUOUS** — refuse directional claims |
| Wire | n/a | n/a | quadrants unavailable |

Formulas remain provisional detector proxies. Saved in `splits/pairing.json`.

## Tests

| Suite | Result |
| --- | --- |
| Original unittest | 5 passed |
| pytest | 26 passed |

Synthetic success ≠ microscopy performance.

## Per-material readiness

| Material | Placement | Geometry | Prospective selection | Future evaluation |
| --- | --- | --- | --- | --- |
| Brass | LIMITED | AMBIGUOUS | GO (SE/BSD survey) | LIMITED |
| Polymer broad (dev) | LIMITED | AMBIGUOUS | GO (dev only) | n/a (dev) |
| Polymer fine | not analyzed (eval) | — | GO at selection time | LIMITED pending placement |
| Wire 60 µm | LIMITED | BLOCKED (no BSD) | LIMITED (SE-only) | LIMITED |

## What was not done

No evaluation selection, no evaluation scoring, no dashboard, no Claude, no training, no commits/pushes.

## Team / credits

Team per Day 1 prompt: Mukesh Mani Tripathi and Priyanka Dwibedi. Claude credit: submitted; approval unknown.
