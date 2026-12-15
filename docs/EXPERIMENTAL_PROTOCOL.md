# Experimental protocol

Audit date: 14 December 2026.  
Status: protocol only. No real-image metric in this document has been measured. The hypothesis is untested.

## Hypothesis

Evidence-aware adaptive measurement planning can reduce the number or cost of microscopy observations while retaining the scientific reliability of full multimodal acquisition.

Operational form used here: on a finished FusionScope session, a policy that sees only the fast electron images selects a fixed set of windows. Those windows are then scored against AFM and EDS that the policy did not see. The policy is compared with random selection and with contrast-only selection at the same window count and the same window area.

“Cost” in the primary comparison is the number and area of windows. A time cost is reported only for the brass and polymer EDS maps, where real time is 4050 s for the full 90×90 frame and dwell is 500000 µs per pixel. AFM `afm_scanRate` is recorded and is not converted to seconds until the unit is confirmed from FusionScope documentation or the sponsor.

This experiment is acquisition replay. It does not operate a microscope.

## Conditions fixed before any threshold is tuned

Write `splits/protocol_freeze.json` on 15 December before opening evaluation crops for scoring. The file stores the coordinate rectangles below and the random seed `20261215`.

Development, for choosing filters, quadrant pairing, and rank weights:

- Polymer broad area only (stage origin about (−715.13, 33.47) µm, 34.059 µm square). This field does not overlap the polymer fine field.
- A development strip of the brass SEM frame: rows `[0, 400)` of the 1000×1000 SEM grid. Thresholds may be looked at here.

Evaluation, touched only after the freeze:

- Brass SEM rows `[400, 1000)`, restricted to pixels inside the AFM coordinate-overlap mask when the score needs AFM.
- Polymer fine field (40 µm SE/BSD, nested ~22 µm AFM/FIRE, 90×90 EDS).
- Wire 60 µm field only.

Held out of every score, because they are nested or unpaired:

- Wire 20 µm AFM topography and phase. They lie inside the 60 µm square (origin (−10.569, −29.731) µm, 20 µm, inside origin (−34.758, −66.809) µm, 60 µm). They may be shown as a zoom after the 60 µm decision is logged.
- Wire 700 µm experiment (`SuperconductingWire11`). Report it as a separate scale check. Do not estimate a transform that maps it onto the 60 µm field.
- Brass survey SE (origin (343.44, −502.96) µm). It has no AFM pair.

If a development choice is changed after an evaluation number is computed, record the change and recompute. Do not keep the earlier number.

## Channels the policy may see

Allowed at selection time:

- SE image on its native grid
- four BSD quadrants, on the brass and polymer fields
- stage metadata that a survey scan would already have: origin, width, height, pixel count, beam voltage if it is in the SE sidecar

Forbidden at selection time:

- AFM height, phase, trace/retrace, and any `*_feature_aligned_to_sem` array
- FIRE adhesion, stiffness, error, and topography
- EDS maps, point spectrum, and spectral cubes
- saved composition and shape-from-shading images, when the policy claims to decide from raw quadrants
- `cross_modal_registration.json` anchor pixels, `registration_assessment.json`, and overlap masks

Overlap masks and AFM/EDS enter only in the scoring script, after `targets.csv` is written and hashed.

The vendor shape-from-shading height is a third geometry method in the comparison table. It is not a feature for the policy and not the ground truth. AFM height on the overlap is the comparison measurement, with the calibration limits in the dataset audit.

## Policies at a matched budget

Budget for each field: K = 5 square windows. Window side on the SEM grid is `max(32, min(shape) // 20)` pixels, the same rule as the current prototype, recorded in the output JSON. Windows are suppressed so that centers are at least five half-widths apart, matching the current non-maximum rule. Every policy uses that same K, side length, and suppression. If fewer than K windows fit in the valid area, record the shortfall and do not pad with low-scoring windows that violate suppression.

1. Random. Seed `20261215`. Draw centers uniformly from pixels that are at least one half-width from the border. Apply suppression.
2. Contrast-only. Score is the absolute deviation of a smoothed SE image from its median, averaged in the window. No BSD and no AFM.
3. Quadrant evidence, brass and polymer. Score uses only quadrant sum contrast and quadrant-difference slope magnitude, with weights fixed on the development strip and then frozen. SE may be included only if the frozen weight file says so.
4. SE-only evidence, wire. The quadrant policy is not run. The wire row of the results table says “quadrants absent.”

AFM-assisted ranking, as in the current `microscientist.py` demo, may be reported only in a column labeled retrospective. It is not a competitor in the prospective table, because it sees the measurement it is supposed to request.

## Placement for scoring

Scoring needs AFM and EDS in the SEM frame. The placement used for scoring is declared here and is not available to policies 1–4.

- Brass: the package similarity transform (scale from the two pixel pitches, rotation 0, translation from the published anchor). Our own estimated transform is a separate row. If we use our estimate for scoring, the anchor pixels are excluded from the correlation we report for that estimate.
- Polymer fine and broad: stage-coordinate placement only. No new landmark is added after seeing evaluation scores.
- Wire 60 µm: nominal shared origin and 60 µm extent, resampled with the pitch ratio. The correlated flag on the AFM region is reported beside the score and is not treated as proof.

Pixels outside the AFM extent are excluded from geometry scores. They remain eligible as places the policy might request AFM, which is the point of the planner: a request that lands outside the already-scanned AFM is a miss relative to this replay, and it is also a scientifically useful request that this dataset cannot answer. Report both the fraction of requests that land inside the existing AFM and the scores inside that intersection. Do not drop the misses.

## Metrics

Geometry, on overlap pixels only, after the declared placement:

- Pearson correlation between AFM gradient magnitude and BSD opposing-quadrant slope magnitude
- Pearson correlation between AFM gradient magnitude and the gradient magnitude of the saved shape-from-shading height
- Slope RMSE after both maps are divided by their own 99th percentile on the development strip, then applied unchanged to evaluation. State that this is a scale-free comparison
- Height RMSE in micrometres only if slope is integrated and the integration constant is fit on the development strip. If that fit is unstable, report the failure and keep the slope correlation

Do not use SSIM or a classifier accuracy as the geometry result.

Contrast, brass evaluation strip:

- A predeclared proxy for the inclusion: the connected EDS Cu (or Zn) region defined by a threshold chosen only on development rows. If development rows do not contain enough of the inclusion to set a threshold, do not invent one. Use the sponsor’s landmark only as a qualitative figure and mark the detection score “not estimated.”
- Window hit: a selected window covers at least 20% of the proxy area, or the proxy covers at least 20% of the window. The 20% value is frozen in `protocol_freeze.json`. Change it only by editing that file before evaluation.

Planner, equal K and equal area:

- fraction of the AFM high-relief proxy covered by the union of windows, where high relief is AFM gradient above its 90th percentile on evaluation pixels, computed after selection
- fraction of the EDS proxy covered, brass only
- fraction of windows that fall inside the pre-existing AFM extent
- wall-clock time of the selector on CPU, as a software cost, separate from instrument time

EDS instrument time for a requested 90×90 map is 4050 s for the full frame actually acquired. For a hypothetical smaller map, scale by pixel count only if dwell stays 0.5 s and overhead stays zero, and label the result “dwell-scaled, overhead ignored.” Do not scale AFM time from `afm_scanRate`.

Uncertainty reported with every window:

- fraction of the window inside the AFM overlap
- trace/retrace AFM disagreement inside the window, computed at score time
- quadrant-sum versus AFM-gradient disagreement, at score time
- a refuse flag when the overlap fraction is 0, when polymer FIRE would have been required, or when the field has no quadrants

Reliability means: the prospective policy’s coverage of the AFM and EDS proxies is at least the coverage of the contrast-only policy, at the same K, on the evaluation regions. “Reduced observations” means K windows cover that proxy while the full frame is the reference acquisition. If coverage is worse, record a negative result. One field is not a confidence interval. Report the three evaluation regions separately and do not average them into one percentage.

## Leakage checks before a number is kept

The scoring script reads `targets.csv` and refuses to run if that file’s directory contains AFM, EDS, or registration JSON in the policy input manifest. The manifest is a list of paths opened before `targets.csv` is written.

Development and evaluation rectangles are compared. A window center in rows `[0, 400)` of brass is a development product and is omitted from the evaluation table.

Nested wire 20 µm pixels are not counted in the 60 µm coverage fraction.

## Reproducibility record for each run

- git commit or, while the tree is dirty, a hash of `microscientist.py` and the policy file
- SHA-256 of every TIFF or NPY opened
- `protocol_freeze.json`
- environment file: Python version, NumPy, SciPy, Pillow, and Torch if it was imported
- command line and UTC time
- the failure list, including empty results

Synthetic unit tests stay in the suite. Their shift recovery is a regression test of the code path. It is not entered in the results table.

## What a negative result looks like

The protocol succeeds scientifically if the table is complete, including the case where quadrant evidence does not beat contrast-only or random. That outcome rejects the operational hypothesis on these fields. It is a valid hackathon result if the failure is traced to a named cause: bad quadrant pairing, placement error, an AFM extent that does not cover the selected chemistry, or polymer EDS that does not separate phases.

---

## Amendment v1 (measurement planning and evaluation)

**Status:** Amendment to `splits/protocol_freeze.json` (original SHA-256 `13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8`). Original freeze file unchanged. Parameter freeze: `splits/parameter_freeze_v1.json`.

Adds secondary baselines B2–B5 and M2 (equal-weight fusion; SEM-only fallback on wire). Does not replace B0/B1/M1. Directional geometry remains BLOCKED; use orientation-invariant `Gmag` only. Budget sensitivity K∈{1..5} as prefixes of frozen ranked lists. Placement LIMITED — nominal stage replay labeled conditional/exploratory; validated primary NA/BLOCKED where registration unvalidated. EDS quantitative proxy NA. Prospective isolation enforced; targets hashed under `experiments/measurement_planning/prospective/` before scoring. Full method definitions: `docs/METHODOLOGY.md`.

### Authorization record

Phase 2 execution was authorized by the project owner on **2026-12-14 11:33 AM EST**. The owner reported that organizers clarified participants may start development after selecting a challenge and forming a team. **No direct organizer message text or organizer timestamp was provided** — do not fabricate one.
