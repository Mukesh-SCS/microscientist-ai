# Dataset

Hackathon 3 · Challenge 1.22 · FusionScope correlative microscopy packages (brass, polymer, superconducting wire).

**Status:** Internal review draft — not a public release. Do not commit raw frames, `.fsexp` containers, or archive bytes. Confirm redistribution with the sponsor before publishing imagery.

## Local layout

Transferred packages live under `data/` (gitignored). Package roots are mapped in `microscientist_core.config.PACKAGE_RELATIVE` and recorded in `experiments/registration/dataset_paths.json`.

Integrity: outer archive expected size **705,527,304** bytes. Hashes and CRC checks: `experiments/registration/dataset_integrity.json`. Inventory: `experiments/registration/dataset_inventory.csv` (**263** file records — not 263 independent scientific measurements; JSON sidecars and previews inflate the count).

## Materials and fields

| Material | Survey | Development | Evaluation | BSD | AFM notes |
| --- | --- | --- | --- | --- | --- |
| Brass | 1000×1000 SE + 4 BSD | SEM rows `[0,400)` | SEM rows `[400,1000)` | Yes | 500×500; thin stage overlap with SE; placement LIMITED |
| Polymer broad | 1000×1000 | Development only | — | Yes | `regionIsCorrelated` false |
| Polymer fine | 1000×1000 SE 15 kV + BSD | — | Evaluation | Yes | Nested ~22 µm AFM |
| Wire 60 µm | 4000×4000 SE | — | Evaluation | **No** | 500×500 AFM retrace; nested 20 µm excluded from scoring |

Excluded: wire 20 µm acquisition files, wire 700 µm experiment, unpaired brass survey SE.

## Coordinate convention

Pixel-center sampling; stage units µm; index order row_y, col_x. Unequal SEM/AFM pitch is expected. Overlap masks and feature-aligned AFM are scoring-only (forbidden to prospective policies).

## EDS / composition caveats

Brass Cu/Zn maps are instrument-reported contrast, not calibrated concentration. Polymer element-map names are not PS/LDPE ground truth. Quantitative EDS hit proxy: **NA** (insufficient development support for a frozen threshold).

## Further audit detail

Detailed package audit, risks, feasibility, and official challenge text are retained under `docs/archive/`. Raw archive bytes (when present) stay gitignored under `audit_sources/`.
