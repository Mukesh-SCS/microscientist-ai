# Results

Central scientific results for MicroScientist AI (Challenge 1.22 + adaptive / representation extensions).  
**Latest corrected results are presented first.** Coverage uses **conditional nominal stage placement** unless noted. Validated primary registration comparison: **NA / LIMITED**.

| Artifact | Value |
| --- | --- |
| Protocol freeze SHA-256 | `13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8` |
| Parameter freeze SHA-256 | `9cf90d3db5eff1a88515b6a25eeadf1f7ac6017b0e94d6640a851060726a7ac7` |
| Prospective `targets.csv` | `31a470fb51e45152c5f12806cbdbd2f7ca51b9748480f7a8de2189bccec290e1` |
| MicroEncoder MAE seed0 | `6651796be09232a79cab453406320e237aafa0a6d0a57b5da8ca9b1ed5134c13` |
| Default Studio experiment | `v3_completion` |
| Public pytest | **115 passed** (2 integration deselected) |
| Integration (mounted FusionScope) | **2 passed** |
| Browser Pages (Chromium + Firefox) | **OK** · encode + reconstruct WASM ONNX max|Δ| ≈ **1.81e-5** · canvas 64×64 · 0 localhost API hits |
| Public assets manifest | **163** (generate.log removed) |
| Release decision | **GO_WITH_LIMITATIONS** (no push until owner approval) |
| Claude structured (final) | **19/21 (90.5%)** · ~$1.44 · 373k tokens |
| Real-data physical replay | **EXPLORATORY / LIMITED — excluded from headline** |
| Algorithm development after this release | **STOPPED** |

---

## Authoritative final results (release candidate)

### 1. Synthetic factorial benchmark (corrected n=100; embedding patch **64 px**)

Independent test seeds **1000–1099**. Early **n=40** used **48 px** embeddings and is preserved separately under `experiments/adaptive_measurement/factorial/n40_preserved/` — **not** an unchanged continuation of n=100.

**Correction timing/scope:** n=40 was an early diagnostic with mismatched embedding patch size (48 px) vs MAE training (64 px). The corrected n=100 factorial re-ran the full protocol with **training-matched 64 px** embeddings; results must not be pooled or described as a simple sample-size extension of n=40.

| Method | Mean K=5 | n |
| --- | ---: | ---: |
| BSD Detector Magnitude (complete-modality) | **0.352** | 87 |
| Multimodal Evidence Fusion | 0.331 | 87 |
| Adaptive Gaussian Process (classical) | 0.299 | 100 |
| Static Gaussian Process (classical) | 0.297 | 100 |
| SE Intensity Contrast | 0.291 | 100 |
| Experimental Learned Representation Planner | 0.069 | 100 |
| Random Sampling | 0.051 | 100 |

Paired bootstrap: classical adaptive − learned adaptive **+0.230** CI **[+0.205, +0.252]** (learned underperforms). Classical adaptive − static: **+0.002** CI **[−0.009, +0.014]** (n.s.). Classical adaptive − BSD: **−0.058** CI **[−0.069, −0.047]**.

### 2. Independent residual-GP synthetic evaluation (seeds 2000–2039)

Complete validation with prior-only static arm (`experiments/reliability_gated_acquisition/complete_validation/`). Does **not** overwrite factorial n=100.

| Method | Mean K=5 | n |
| --- | ---: | ---: |
| BSD Detector Magnitude | **0.360** | 35 |
| Physics-Informed Prior (static) | 0.351 | 40 |
| Physics-Informed Residual GP (reliability-gated) | 0.345 | 40 |
| Residual GP (classical kernel) | 0.343 | 40 |
| Adaptive Gaussian Process | 0.294 | 40 |
| Static Gaussian Process | 0.283 | 40 |

Bootstrap (paired), reported in percentage points:
- Residual GP − classical adaptive GP: **+5.14 pp** (paired 95% CI **+3.49 to +6.88 pp**)
- Learned-gate incremental vs classical-kernel residual: **+0.2 pp** CI **[−0.1, +0.5] pp** → **not significant / NEGLIGIBLE**
- Residual GP trails BSD magnitude on matched complete-modality specimens: **−2.0 pp** CI **[−2.9, −1.2] pp**
- Residual gated − prior-only static: **−0.6 pp** CI **[−1.2, +0.0] pp** → **static physics-informed prior explains most** of the measured improvement vs classical adaptive

**Learned-kernel correction is NO-GO. Further GPU training is unnecessary.**

### 3. Final learned-kernel diagnostic (no GPU training)

Checkpoint: existing MicroEncoder MAE seed0. Development-only lengthscale selection.

| Setting | Feature ls | Dev-holdout mean K=5 |
| --- | ---: | ---: |
| Classical adaptive | — | **0.312** |
| Learned ls=development (median pairwise L2≈11.45) | 11.45 | 0.086 |
| Learned ls=composite | 4.14 | 0.081 |
| Learned ls=original (collapsed) | 1.0 | 0.065 |

**Decision: NO-GO** for independent kernel-fix eval (bootstrap ls_dev−orig mean +0.021 but CI includes 0; still ≪ classical). Prior factorial / residual results **preserved unchanged**.

### 4. Exploratory real-specimen replay (stage-coordinate native AFM)

Label: **EXPLORATORY / LIMITED**. **Excluded from headline claims.**  
Corrected mapping uses explicit stage transforms onto the **native AFM grid** (no SEM index normalization, no AFM resize onto survey, no clamping out-of-support requests into valid observations). Prior index-mapped artifacts are preserved under `experiments/adaptive_measurement/exploratory_real_physical_index_mapped/` for provenance only.

Registration remains **LIMITED**. Synthetic factorial / residual results above are **not** independent real-world validation.

Re-run artifact: `experiments/adaptive_measurement/exploratory_real_physical/physical_budget_comparison.csv` (after corrected script).

Do **not** promote these as headline method claims. Registration remains LIMITED.

### 5. Challenge 1.22 static study (frozen `v3_completion`)

Corrected brass/polymer/wire static planners remain the Challenge primary track. See sections below for full tables. Directional geometry **BLOCKED**; EDS quantitative proxy **NA**; validated primary **NA**.


### 6. Claude structured scientific evaluation (final)

Script: `scripts/eval_claude_agent.py`. Safeguards all pass (AFM withheld in survey/planning; lock→reveal).

| Metric | Value |
| --- | ---: |
| Structured cases | 21 |
| Claude pass | **19 / 21 (90.5%)** |
| Offline structured (counted) | 12 / 14 (85.7%) |
| Tokens | 373,281 |
| Estimated API cost (list) | **$1.44** |
| Tool calls | 109 |

Failures (2): `n40_vs_n100_not_continuation`, `exploratory_real_limited` — scientific conclusions correct; checker `forbid_claims` matched negated substrings. Claude correctly states MicroEncoder negative factorial result and residual-GP incremental ≈0 / prior-driven benefit.

### Release stance

Strongest supported synthetic selectors: **BSD Detector Magnitude / Multimodal Evidence Fusion** (when BSD present), then classical static or adaptive GP. Physics-informed residual GP improves on classical adaptive via the **prior**, not learned embeddings. MicroEncoder remains a **negative** scientific result. Real adaptive replay stays **EXPLORATORY**.

Figures: `results/figures/residual_complete_validation_K5.png`, `residual_coverage_vs_budget.png`, `learned_kernel_diagnostic.png`, `exploratory_physical_budget.png`, `factorial_synthetic_K5_n100.png`.

---

## Historical narrative (Challenge + extensions)

The sections below retain the original Challenge 1.22 studies, corrected static evaluation, early adaptive/MicroEncoder work, and provenance. Prefer the **Authoritative final results** block above for submission claims.

## Development diagnostics

- Inventory **263** file records (not unique scientific planes).
- Brass development Qmag↔AFM-grad (native): **−0.0507**; orientation **AMBIGUOUS** (best signed score ≪ 0.05).
- Phase-1 brass correlation **NA** explained by thin AFM∩dev-row overlap (~7843 native AFM samples in development band).
- Polymer broad Qmag↔AFM-grad: **~0.007**; `regionIsCorrelated` false.
- Weak association persists → LIMITED nominal replay; directional geometry **BLOCKED**.

## Scoring defect (preserved)

`eval_row_stage_band` initially unpacked `(x,y)` as `(y,x)`, emptying brass proxies.  
Preserved: `experiments/evaluation/original_defect_preserved/`.  
Corrected rerun below — **no** policy/target retuning. `scoring.py` changed after parameter freeze; freeze file unchanged.

## Baseline coverage (K=5, corrected)

Fraction of held-out top-decile AFM gradient proxy covered. Native AFM samples in denominator.

| Field | B0 | B1 | B2 | B3 | B4 | B5 / M1 | M2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| brass_eval | 0.0142 | 0.0119 | 0.0072 | 0.0091 | **0.0214** | 0.0044 | 0.0090 |
| polymer_fine | **0.0777** | 0.0217 | 0.0373 | 0.0355 | 0.0000 | **0.0710** | 0.0094 |
| wire_60um | **0.0188** | 0.0061 | 0.0162 | 0.0153 | NA | NA | 0.0072 |

Wire B4/B5/M1: **unavailable** (no BSD). M2 = SEM-only fallback (not an independent BSD improvement).

Brass: n_proxy=8805, n_ref_overlap=88044. Polymer/wire: n_proxy=25000, n_ref_overlap=250000.

## Random baseline (1000 reps)

| Field | Median | p05 | p95 |
| --- | ---: | ---: | ---: |
| brass_eval | 0.0106 | 0.0003 | 0.0799 |
| polymer_fine | 0.0087 | 0.0000 | 0.0431 |
| wire_60um | 0.0126 | 0.0045 | 0.0223 |

- Polymer **M1** (0.071) is above random p95 under nominal placement (exploratory).
- Brass M1/M2 and wire M2 lie within the random band; wire M2 and B1 are below the primary B0 seed.
- Primary B0 on polymer (0.078) is a high draw relative to the random distribution — seed luck, not a method claim.

## Geometry

| Comparison | Value | Status |
| --- | --- | --- |
| Brass Qmag vs AFM-grad (nominal) | 0.012 | LIMITED exploratory |
| Polymer Qmag vs AFM-grad (nominal) | 0.026 | LIMITED exploratory |
| Signed orientation | — | **BLOCKED** |
| Vendor shape-from-shading | — | **NA** this run |
| Wire quadrants | — | **NA** |

## EDS

Quantitative Cu/Zn hit proxy: **NA** (insufficient development support for a frozen threshold).

## Ablation / robustness

Prespecified method table = baseline columns above (`experiments/ablation/`).  
Budget K=1…5 prefixes and registration displacements {0, 0.5, 1, 2} µm: `experiments/robustness/`. Displacements were **not** optimized for max coverage.

## Challenge compliance

| Official task | Assessment |
| --- | --- |
| 1 Explain contrast | **LIMITED** — prospective recommendations distinguish relief / compositional / ambiguous hypotheses; no modality-accuracy metric |
| 2 Predict geometry | **BLOCKED** directional; **LIMITED** magnitude exploratory; negative weak correlations retained |
| 3 Find and measure | **COMPLETE** (locked windows + conditional coverage + recommendations) |
| 4 Transfer | **COMPLETE** across brass/polymer/wire with explicit missing-BSD NA |

## Conclusions

1. Placement remains **LIMITED**; do not promote methods on nominal scores alone.
2. Orientation-invariant BSD magnitude does **not** establish geometry; signed claims stay blocked.
3. **M2 did not outperform** strong conventional SEM baselines or random on brass/wire under nominal replay; on polymer, M1 matched B5 and beat random p95, but B0’s lucky seed also did — treat as provisional.
4. Reliability-aware fusion without fitted weights behaved like a diluted average; development evidence did not justify learned weights.
5. Negative and refused results are first-class outcomes for the submission.

## Next work (submission packaging — not a new calendar “phase”)

- Challenge-compliance figures with physical scales; abstention examples.
- Optional vendor reconstruction comparison row if scientifically separable from prospective inputs.
- Do not retune on evaluation outcomes.

## Provenance

```bash
export PYTHONPATH=.
python -c "from microscientist_core.protocol import verify_freeze_hash; assert verify_freeze_hash()"
python -m pytest -q && python -m unittest test_baseline -q
python scripts/run_evaluation.py   # verifies prospective hashes first
```

Tables: `results/tables/`. Figures: `results/figures/`. Failure log: `experiments/evaluation/failure_cases.csv`.

## Scientific summary (1–2 pages)

**Question.** After a fast SEM/BSD survey, which compact windows should receive slower AFM or EDS follow-up, and can reliability-aware fusion beat conventional SE contrast and random selection under a matched budget?

**Method.** Acquisition replay on FusionScope brass, polymer fine, and wire 60 µm fields. Prospective policies (B0–B5, M1, M2) see only allowed survey channels. Windows: K=5; sides 50/50/200 px; strict Chebyshev suppression. Targets locked and hashed before AFM scoring. Primary metric: coverage of the top-decile AFM gradient proxy on the native AFM grid. Placement is LIMITED (nominal stage); validated primary comparison remains NA. Directional geometry is BLOCKED; EDS quantitative proxy is NA.

**Findings.** Detector–relief association on development is weak. Under conditional nominal replay, M2 does not outperform strong SEM baselines or random on brass/wire. On polymer, M1/B5 (0.071) exceed the random p95, while a lucky B0 seed also scores high — provisional, not a generalization claim. Negative, refused, and LIMITED results are retained.

**Product.** MicroScientist AI Studio exposes frozen tables, locked planners, multimodal previews (when data are mounted), and an evidence-grounded agent that refuses fabricated confidence.

**Demo.** `bash scripts/demo_two_minute.sh` then `bash scripts/run_studio.sh`.

## Studio application

- API: `studio/api/main.py` (FastAPI)
- UI: `studio/web` (React, TypeScript, Tailwind)
- Release prep: `LICENSE`, `CITATION.cff`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`
- Not pushed pending owner approval


## Scientific audit (Studio improvement pass)

### Why M1 and B5 produce identical windows
`M1_quadrant_evidence` is assigned the **same score array** as `B5_bsd_diffmag` (orientation-invariant Gmag) in `policies.build_policy_maps`. Declared before evaluation. Verified: brass and polymer locked windows match exactly; wire both unavailable. **Not** an independent improvement.

### Why M2 underperforms on brass
Frozen brass coverages (nominal): B4=0.0214 > B0=0.0142 > B1=0.0119 > M2=0.0090 > M1/B5=0.0044. M2 is equal-weight fusion of SE contrast, SE gradient, BSD sum, and Gmag with **no fitted weights** (development association too weak). Averaging dilutes the stronger B4 signal. Negative result preserved — **no eval retuning**.

### AFM/EDS recommendation consistency
Window **ranking** uses policy scores only. Modality labels are a **post-selection** survey heuristic on local evidence (center pixel in frozen v1). Different ROIs under one policy may get AFM vs EDS when local SE/BSD ratios differ. This is **not** AFM/EDS leakage into selection. Labels remain hypotheses (reliability LIMITED); quantitative EDS proxy stays NA.

### Polymer / wire
Polymer M1/B5=0.071 above random p95 (exploratory nominal). Wire B4/B5/M1 NA; M2 SEM-only=0.0072 below random median.

### Registration
LIMITED everywhere; validated primary NA; sync navigation disabled in Studio.


## Correction v2 (implementation fix — hypothesis unchanged)

Original v1 artifacts are preserved under `experiments/evaluation_v1_frozen/` and flagged for brass full-frame normalization leakage. Parameter/protocol freezes were **not** overwritten.

### Defects corrected (code)
1. **Spatial split leakage:** brass evaluation now crops rows `[400,1000)` *before* filters/percentiles; native indices restored via `native_row_offset`.
2. **Physical overlap:** partial windows use AFM physical-area support, not SEM pixel counts.
3. **Runtime accounting:** `scoring_runtime_s` vs `selector_runtime_s` (selection at lock time).
4. **Registration sensitivity:** extended ± displacements labeled separately; never optimized for coverage.
5. **Coordinates/loader:** axis-aware crops; reject non-spectral 3-D; nonfinite geometry refused; polymer SE/BSD origin offset documented (~0.1 µm Y).
6. **Planner API:** no silent policy fallback; wire BSD → `unavailable`.
7. **Agent:** M2 answers use the active material (not hardcoded brass).

### Brass coverage (nominal) — v1 flagged vs v2 correction

| Policy | v1 (leaky norm) | v2 (crop-first) |
| --- | ---: | ---: |
| B0 | 0.0142 | 0.0142 |
| B1 | 0.0119 | 0.0114 |
| B2 | 0.0072 | 0.0145 |
| B3 | 0.0091 | 0.0070 |
| B4 | 0.0214 | 0.0107 |
| B5/M1 | 0.0044 | 0.0044 |
| M2 | 0.0090 | 0.0109 |

M1≡B5 unchanged. M2 still does not beat B0 on brass under v2. Polymer M1 remains 0.071. Negative findings retained.

Records: `splits/correction_records/correction_v2_*.json`. Outputs: `experiments/measurement_planning_v2_correction/`, `experiments/evaluation_v2_correction/`.

Public CI: `pytest -m "not integration"` (no private data). Integration tests optional on hosts with FusionScope packages.


## Correction v3 (completion — hypothesis unchanged)

Preserves v1 and v2. Reuses locked v2 prospective targets (not rewritten). New evaluation artifacts only: `experiments/evaluation_v3_completion/`. Record: `splits/correction_records/correction_v3_complete.json`.

### Completed in v3
1. **1000-rep random sensitivity** with crop-local eligibility + native index restore for scoring.
2. **rep0 ≡ primary B0** verified on brass, polymer, wire (windows and coverage).
3. **Real per-window metrics** (native AFM counts, physical support fraction, proxy contribution, observability) — not policy-level duplicates.
4. **Vendor shape-from-shading** retrospective comparison (not a prospective input).
5. **Polymer SE/BSD origin offset** marked LIMITED (no performance-tuned alignment).
6. Evaluation CLI refuses overwrite of locked manifests unless `--force` + new `--out-dir` / `--run-id`.

### Corrected random distribution (v3)

| Field | Median | p05 | p95 | Primary B0 (rep0) |
| --- | ---: | ---: | ---: | ---: |
| brass_eval | 0.0106 | 0.0003 | 0.0799 | 0.0142 |
| polymer_fine | 0.0087 | 0.0000 | 0.0431 | 0.0777 |
| wire_60um | 0.0126 | 0.0045 | 0.0223 | 0.0188 |

Primary B0 is one seeded draw; median is distributional. Polymer B0 and M1 remain above random p95 under nominal placement (exploratory). Brass M2 (0.0109) ≈ random median; does not beat B0.

### Geometry (v3)

| Comparison | Value | Status |
| --- | ---: | --- |
| Brass Qmag↔AFM-grad | 0.0024 | LIMITED exploratory |
| Polymer Qmag↔AFM-grad | 0.0263 | LIMITED exploratory |
| Brass vendor SfS↔AFM-grad | NA (support n=87791; corr non-finite) | LIMITED / refused numeric claim |
| Polymer vendor SfS↔AFM-grad | 0.0649 | LIMITED exploratory retrospective |
| Signed orientation | — | **BLOCKED** |
| Polymer SE/BSD stage offset | ~0.1 µm Y | **LIMITED** (no eval-max warp) |

### Studio / release
- Experiment registry: `v1_historical`, `v2_correction`, `v3_completion` (default), legacy path explicit only.
- Shared workspace state: `runId`, `fieldId`, `policyId`, `regionId`, `channelId`, `replayMode`.
- AI Scientist: structured tools; M1 keyword no longer hijacks M2 questions; answers bound to requested run.
- Public synthetic demo field `synthetic_demo` (not sponsor data).
- Public ZIP via `scripts/make_public_release_zip.sh` + `configs/public_release_allowlist.txt`.

### Remaining limitations (unchanged scientific stance)
- Placement LIMITED; validated primary NA.
- Directional geometry BLOCKED; EDS quantitative proxy NA.
- M1≡B5 by design; M2 = equal-weight fusion (not calibrated uncertainty / Bayesian IG).
- Do not retune on revealed evaluation outcomes.
- No push/publish without project-owner approval.


## Claude scientific agent integration (cslambda08)

Official Anthropic SDK wired into Studio (`studio/api/claude_agent.py`) with multi-step tool calling over the frozen experiment registry. Deterministic offline assistant preserved (`force_offline` / missing key / API error → `studio/api/agent.py`). API keys load only from project-root `.env` via `load_dotenv(".env")` on the server — never exposed to the frontend, GitHub, or `/api/agent/status`.

### Scientific branding (UI only)
Immutable `run_id` / policy IDs / paths / hashes unchanged. Display names:

| ID | Display |
| --- | --- |
| `v3_completion` (default) | Comprehensive Measurement Study |
| `v2_correction` | Spatially Corrected Study |
| `v1_historical` | Original Baseline Study |
| `v1_legacy_eval_dir` | Archived Baseline Run |
| `M1_quadrant_evidence` / `B5_bsd_diffmag` | BSD Detector Magnitude (grouped in UI) |
| `M2_reliability_fusion` | Multimodal Evidence Fusion (Equal Weight) |

Workspace prefs migrate `msa_workspace_v1` → `v2` so sticky historical runs no longer override the comprehensive default. Figures bind to the selected experiment’s `figure_dir` only (no cross-version fallback).

### Models
| Role | Model |
| --- | --- |
| Primary scientific agent | `claude-sonnet-5-5` |
| Advanced review | `claude-opus-5-5` |
| Lightweight | `claude-haiku-5-5` |

### Tools & safeguards
Prospective planning mode withholds evaluation metrics. Held-out AFM reveal requires **server-side** `target_lock_verified` and `replay_state=revealed` (agent `force_after_lock` removed). No raw thinking streamed to clients. Metadata-only channel tools; no imagery upload to Anthropic.

### Acceptance demo (polymer investigation)
| Item | Result |
| --- | --- |
| M1 / B5 coverage | **0.0710** (declared equivalence) |
| M2 coverage | **0.0094** |
| Primary B0 / random median / p95 | **0.0777** / **0.0087** / **0.0431** |
| Registration / EDS / geometry | LIMITED / NA / BLOCKED |
| Artifact | `results/claude_polymer_acceptance.json` |

### Corrected structured agent benchmark
Script: `scripts/eval_claude_agent.py` → `results/claude_agent_eval_structured*.json`.  
**Calling a tool no longer counts as scientific correctness.** Historical keyword∪tool smoke (`results/claude_agent_eval.json`, 30 Q) is superseded as an accuracy claim.

| Suite | Offline | Claude | Notes |
| --- | ---: | ---: | --- |
| Structured scientific checks (final, 21) | **12/14 (85.7%)** counted | **19/21 (90.5%)** | ~$1.44 / ~373k tokens / 109 tools |
| Historical keyword smoke | 5/5 | not re-cited as accuracy | `--smoke` preserved |

**Do not claim absolute scientific accuracy** from these rates alone. See authoritative §6 for failure detail.

### Tests (final release acceptance)
| Check | Result |
| --- | --- |
| Public pytest `-m "not integration"` | **115 passed** |
| Integration (mounted brass package) | **2 passed** |
| Unittest baseline | **5 OK** |
| Protocol freeze hash | **OK** |
| `tsc -b` via `npm run build` / `build:pages` | **OK** |
| Public demo adapter (`scripts/test_public_demo_adapter.cjs`) | **OK** |
| `verify_public_demo.py` (164 assets) | **OK** |
| Playwright Chromium + Firefox Pages | **OK** · 9 routes each · `apiHits=0` |
| Browser WASM ONNX vs recorded embedding | max\|Δ\| **1.811981201171875e-05** · pass |
| Docker daemon | **Unavailable** this host |

Artifact: `results/release_validation.json`. Browser evidence: `results/browser_validation/`.

### UI screenshots
- Browser validation: `results/browser_validation/chromium_*.png`, `firefox_*.png`
- ONNX infer: `results/browser_validation/chromium_onnx_infer.png`
- Studio branded: `results/figures/studio_workspace_branded.png`, `studio_scientist_branded.png`, `studio_settings_branded.png`

### Remaining limitations
- Placement LIMITED; validated primary NA; directional geometry BLOCKED; EDS proxy NA.
- Stage-mapped physical adaptive replay stays **EXPLORATORY / LIMITED** and **excluded from headline**.
- Structured offline checks still miss some phrasing/number cases (8/10).
- Docker image not rebuilt here (no daemon).
- Cost estimates are list-price approximations.
- No push/publish without project-owner approval.


## Adaptive sequential measurement (exploratory extension)

Uncertainty-guided sequential AFM-region planning. Frozen Challenge 1.22 static planners and evaluation artifacts are **unchanged**. New code lives under `microscientist_core/adaptive/` and `experiments/adaptive_measurement/`. Real-specimen runs are labeled **EXPLORATORY** (not independent validation).

### Registration feasibility (Task 1)
Prespecified synthetic shifts + brass development center-crop only — **no evaluation-time alignment optimization**.

| Setting | Pair | Corr | Status |
| --- | --- | ---: | --- |
| Synthetic identity | Gmag↔AFM-grad | 0.771 | SYNTHETIC_KNOWN |
| Synthetic identity | SE↔AFM-grad | 0.728 | SYNTHETIC_KNOWN |
| Prespecified AFM shift (2,1) px | Gmag↔AFM-grad | 0.724 | SYNTHETIC_PRESPECIFIED |
| Missing AFM support | Gmag↔AFM-grad | 0.495 | SYNTHETIC_MISSING_SUPPORT |
| Brass development center crop | Gmag↔AFM-grad | −0.013 | **EXPLORATORY_LIMITED** |

**Conclusion:** real-data registration remains **LIMITED**; validated primary **NA**. Weak BSD–AFM agreement is consistent with incompatible/weak physical association under nominal placement, not resolved by the prespecified metadata-constrained checks.

### Controlled synthetic benchmark (Task 4)
Independent test seeds `{101…105}`; development seed `7` reserved. Budget K=5, side=24. Simulator assumptions in `experiments/adaptive_measurement/synthetic/assumptions.json` (Gaussian bumps, SE≈slope, BSD from signed slopes, missing AFM holes, optional AFM index shifts). **Synthetic success ≠ real-instrument performance.**

Mean top-decile coverage at K=5 (5 seeds):

| Method | Mean coverage | Std |
| --- | ---: | ---: |
| Random | 0.106 | 0.047 |
| SE intensity | 0.540 | 0.084 |
| BSD magnitude | 0.549 | 0.066 |
| Equal-weight fusion | 0.544 | 0.087 |
| Static GP (batch UCB / prior) | 0.544 | 0.087 |
| **Adaptive GP (sequential UCB)** | **0.491** | 0.055 |

**Negative / nuanced finding (preserved):** with a strong survey prior on this simulator, adaptive UCB does **not** beat static SE/BSD/fusion at K=5 (exploration cost). All informative methods beat random (~0.11). Static GP matches equal-weight fusion because the empty-GP prior score is the same SE+Gmag blend. AFM index-shift ablation: adaptive coverage remains similar (shift mean ≈ 0.48–0.52 across seeds).

Figures: `results/figures/adaptive_synthetic_coverage_K5.png`, `adaptive_synthetic_cumulative.png`.

### Exploratory real-data comparison (Task 5)
Downsampled survey + AFM zoom for tractable candidates. **Not independent validation** — previously revealed specimens.

| Field | Random | SE | BSD | Fusion | Static GP | Adaptive GP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| brass_eval | 0.0001 | **0.079** | 0.017 | 0.027 | 0.017 | 0.065 |
| polymer_fine | 0.017 | 0.012 | 0.024 | 0.024 | 0.024 | **0.039** |
| wire_60um | 0.011 | 0.001 | NA | NA | 0.001 | **0.014** |

Adaptive runtime ≈ 0.02–0.04 s / field (CPU). Unobservable count = 0 on these downsampled grids. Do **not** claim generalization from these exploratory numbers.

### Representation learning (Task 3)
| Experiment | Status |
| --- | --- |
| PyTorch CAE / deep kernel | **STOPPED** — no NVIDIA driver (`nvidia-smi` failed); real registration LIMITED forbids fabricated supervision |
| sklearn RF / gradient boosting | **DEFERRED** — sklearn unavailable in venv |
| Ridge linear probe (synthetic classical features → local AFM relief) | corr **0.968**, RMSE 0.120, n_train=483, n_test=484, 11 params, CPU |

Artifact: `experiments/representation_learning/STATUS.json`, `linear_probe_synthetic.json`.

### Claude / Studio Adaptive Investigation (Task 6)
Restricted tools: `start_investigation`, `propose_next_measurement`, `inspect_prediction`, `inspect_uncertainty`, `lock_measurement`, `reveal_recorded_observation`, `update_scientific_model`, `summarize_investigation`. Server enforces lock→reveal; Claude cannot authorize its own AFM access. Replay UI: **Adaptive Investigation** mode (prediction/uncertainty samples, selected region, revealed relief, coverage) — labeled offline acquisition replay, **not** live microscope control. API: `/api/adaptive/start`, `/api/adaptive/tool`.

### Reproducibility

```bash
export PYTHONPATH=.
python experiments/adaptive_measurement/run_registration_feasibility.py
python experiments/adaptive_measurement/run_synthetic_benchmark.py
python experiments/adaptive_measurement/run_exploratory_real.py   # needs mounted data
python experiments/representation_learning/run_linear_probe.py
python -m pytest -q tests/test_adaptive_planner.py
```

### Scientific limitations
- Real registration LIMITED; no independent held-out specimen for adaptive claims.
- Adaptive GP underperforms strong static priors on the current synthetic world at K=5.
- Deep learning and RF/GB not trained on this host.
- No push/publish without project-owner approval.


## MicroEncoder + MicroAdaptive (self-supervised + sequential acquisition)

Research extension: whether learned survey embeddings and sequential GP-UCB feedback improve region selection under limited budgets. Frozen Challenge 1.22 artifacts unchanged. Combining GP + SSL is an engineering evaluation, **not** claimed as broad methodological novelty.

### MicroEncoder (synthetic development pretrain)
Hardware: 2× RTX 3090 (`cuda:0` primary, `cuda:1` ablations). Torch `2.6.0+cu124`. Params **2,846,597** (<5M). Patch 64×64 (3.2 µm at 0.05 µm/px synthetic pitch). Mask ratio 0.5. AdamW 3e-4, batch 64, max 40 epochs, patience 8. Spatially disjoint train/val + specimen split. **No AFM/EDS/evaluation supervision.**

| Run | Device | Best val loss | Epochs | Peak GPU MB | Duration s |
| --- | --- | ---: | ---: | ---: | ---: |
| MAE seed 0 | cuda:0 | 1.123 | 40 | 1073 | 20.3 |
| MAE seed 1 | cuda:1 | 1.121 | 40 | 1073 | 21.2 |
| Standard AE seed 2 | cuda:1 | 0.395 | 40 | 1082 | 21.2 |
| MAE SE-only seed 0 | cuda:0 | 1.222 | 9 (early stop) | 1073 | 3.8 |

Representation diagnostics (val; reconstruction ≠ discovery):

| Model | Val MAE | Grad MAE | Embed var | Eff. dim 99% |
| --- | ---: | ---: | ---: | ---: |
| Random init | 1.033 | 1.297 | ~0 | 8 |
| Masked AE | **0.743** | **0.670** | 0.275 | 9 |
| Standard AE | 1.035 | 1.168 | 0.581 | **2** (collapse risk) |
| MAE SE-only | 1.026 | 1.289 | ~0 | 11 |
| Classical proxy | — | — | 2.32 | 42 |

Curves: `results/figures/microencoder_mae_seed0_curve.png`. Checkpoints under `experiments/representation_learning/microencoder/`.

### Factorial synthetic benchmark — frozen n=100 (complete)
Protocol `dd34c808…`; checkpoint MAE seed0 `6651796b…`; embedding patch **64 px** (training-matched).  
Preserved early n=40 (48 px embeddings) under `factorial/n40_preserved/` — **do not pool** without documenting the patch mismatch.

Mean top-decile coverage @ K=5 (100 test seeds 1000–1099):

| Method | Mean | Median | Std | n | Mean runtime s | Mean unobs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0.051 | 0.049 | 0.041 | 100 | 0.0001 | 0.00 |
| Spatial-only adaptive | 0.054 | — | 0.052 | 100 | 0.027 | — |
| SE intensity | 0.291 | — | 0.123 | 100 | 0.0005 | 0.00 |
| BSD magnitude (complete-modality) | **0.352** | 0.358 | 0.052 | 87 | 0.0004 | 0.00 |
| Equal-weight fusion | 0.331 | 0.336 | 0.057 | 87 | 0.0006 | 0.00 |
| A Classical + static GP | 0.297 | 0.297 | 0.075 | 100 | 0.015 | 0.02 |
| B Classical + adaptive GP | 0.299 | 0.295 | 0.056 | 100 | 0.029 | 0.01 |
| C Learned + static | 0.064 | 0.000 | 0.103 | 100 | 0.018 | 0.00 |
| D Learned + adaptive | 0.069 | ~0 | 0.110 | 100 | 0.032 | 0.00 |
| Hybrid classical+learned adaptive | 0.245 | 0.264 | 0.075 | 100 | 0.035 | 0.01 |

Paired bootstrap (n=100):
- B−A: **+0.002** CI **[−0.009, +0.014]** — not significant
- B−D (classical adaptive − learned adaptive): **+0.230** CI **[+0.205, +0.252]** — classical dominates learned
- hybrid−B: **−0.055** CI **[−0.070, −0.039]** — hybrid hurts
- B−BSD (n=87 complete-modality): **−0.058** CI **[−0.069, −0.047]** — BSD magnitude still stronger than classical GP

Figures: `results/figures/factorial_synthetic_K5_n100.png`, `factorial_coverage_vs_budget_n100.png`.  
Artifacts: `experiments/adaptive_measurement/factorial/n100/`.

### MicroEncoder failure diagnostics (development only)
Artifact: `experiments/representation_learning/diagnostics/encoder_diagnostics.json`.

| Issue | Severity | Finding |
| --- | --- | --- |
| n40 patch mismatch | HIGH | Factorial n40 used 48 px embeddings vs 64 px training |
| GP feature-kernel collapse | HIGH | Mean pairwise z-scored L2≈9.67 with `feature_lengthscale=1` → RBF factor ≈0; product kernel nullifies embeddings |
| Global average pool | MEDIUM | Local morphology compressed vs classical mean/std/p90 |
| Recon ≠ utility | MEDIUM | MAE trains survey reconstruction, not AFM-relief ranking |

Development ridge probes (Spearman, AFM relief): classical **0.643**, MAE **0.524**, random encoder **0.406**, hybrid **0.679**.  
**Conditional GPU retrain: NOT authorized** — no credible benefit vs fixing kernel scale / using classical priors.

### Reliability-gated residual GP (`experiments/reliability_gated_acquisition/`)
Development holdout GO (n=10): residual adaptive 0.345 vs classical adaptive 0.312; B−Δ CI **[+0.011, +0.061]**. Learned Spearman vs residual 0.35 → `learned_weight=0.25` gated in. Gate frozen in `gate_freeze_v1.json`.

**Independent evaluation** (new seeds 2000–2039, n=40; not the frozen 100):

| Method | Mean K=5 |
| --- | ---: |
| BSD magnitude | **0.360** (n=35) |
| Residual reliability-gated | 0.345 |
| Residual classical-kernel only | 0.343 |
| SE intensity | 0.302 |
| B Classical adaptive | 0.294 |
| A Classical static | 0.283 |
| Random | 0.043 |

Bootstrap residual−B: **+0.051** CI **[+0.035, +0.069]**.  
Learned gate adds **≈0** vs classical-kernel residual (0.345 vs 0.343) → improvement is the **physics-informed residual prior**, not embeddings. BSD magnitude remains strongest complete-modality baseline on this simulator.

### Exploratory real native-grid audit
Downsampled adaptive coverage ≠ Challenge native-grid tables. Physical window preserved on brass; **not** on polymer/wire. Native−down coverage deltas: brass +0.005, polymer +0.072, wire **+0.543**. Report: `exploratory_real/native_audit_report.json`. Registration remains **LIMITED**; label **EXPLORATORY**.

### Studio / Claude
Adaptive Investigation: budget counter, prediction UCB samples, uncertainty note, Play/Pause; classical methods remain default. Expanded structured agent cases in `scripts/eval_claude_agent.py` (core + final). Lock→reveal enforced; full-field coverage withheld mid-investigation.

### Submission stance
Strongest supported synthetic selectors under this protocol: **BSD magnitude / equal-weight fusion** (when BSD present), then classical static or adaptive GP. MicroEncoder is retained as a negative scientific result. Residual GP is an optional exploratory extension with independent positive Δ vs classical adaptive, still trailing BSD magnitude.

### Reproducibility

```bash
export PYTHONPATH=.
python experiments/representation_learning/run_encoder_diagnostics.py
python experiments/adaptive_measurement/run_factorial_complete_100.py
python experiments/reliability_gated_acquisition/run_development_gating.py
python experiments/reliability_gated_acquisition/run_independent_eval.py
python experiments/adaptive_measurement/run_exploratory_native_audit.py
python -m pytest -q -m "not integration"
```

Checkpoint SHA-256 (MAE seed0): `6651796be09232a79cab453406320e237aafa0a6d0a57b5da8ca9b1ed5134c13`  
RF/GB: **SKIPPED**. Further SSL GPU training: **NOT authorized**. Deep kernel: **DEFERRED**.
