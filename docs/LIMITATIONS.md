# Scientific Limitations, Failure Analysis and Validity Boundaries

The strongest evidence concerns a fixed-budget simulator comparison. The most consequential unresolved issue for physical samples is registration. More precise statistics on nominally placed windows would not resolve whether those windows correspond to the intended structures.

## 1. Internal validity

### Spatial isolation and correction history

The first brass analysis applied survey preprocessing across a development–evaluation boundary. Filtering and normalization can transmit information even if every selected center lies on the correct side. An earlier scoring defect also exchanged coordinate components when locating the evaluation band.

[Correction v2](../splits/correction_records/correction_v2_complete.json) crops before feature computation and restores native coordinates. [Completion v3](../splits/correction_records/correction_v3_complete.json) checks the seeded random draw and computes window-specific support. These changes preserve the recorded hypothesis, but the corrections followed inspection. Only the corrected estimates should be quoted as current. The early and corrected analyses are not independent confirmations.

### Context, controls and initialization

The [early factorial](../experiments/adaptive_measurement/factorial/n40_preserved/meta.json) used 48-pixel embedding patches instead of the training size of 64. The [corrected factorial](../experiments/adaptive_measurement/factorial/n100/meta.json) reran the overlapping seeds. This removes one discrepancy while leaving the historical run unsuitable for pooling or estimating a sample-size effect.

The GP comparison also changes the initial score when the representation changes. The classical model starts from a regional survey score, while the learned model starts from the mean embedding coordinate. Static and adaptive arms are paired within each representation. A difference across representations therefore measures the complete planner configuration. It cannot isolate an intrinsic property of the encoder.

## 2. Spatial and physical validity

| Limitation and scientific consequence | Implemented mitigation | Remaining boundary |
|---|---|---|
| **Cross-modal registration.** A misplaced footprint can turn a hit into a miss. Shared stage coordinates and correlation flags do not establish local alignment. | [Native-coordinate mapping](../microscientist_core/coordinates.py), evaluation-band restriction and [displacement sensitivity](../experiments/evaluation_v3_completion/registration_sensitivity.csv) | There is no independently validated transform for the primary comparison. Do not infer feature-level colocalization or optimize placement against evaluation coverage. |
| **BSD orientation and gain.** Axis exchanges and sign ambiguity alter directional predictions. Material response can mimic relief. | [Quadrant magnitude](../microscientist_core/quadrants.py) is invariant to exchanges and sign flips. Invalid sums are masked. | Gain, orientation and conversion to physical slope remain unresolved. No quantitative normals, integrated heights or calibrated topography follow. |
| **Partial AFM support.** A missing reference may correspond to an informative unmeasured site. | Requests remain eligible. [Window metrics](../experiments/evaluation_v3_completion/window_metrics.csv) retain support, and missing observations consume budget without a zero response. | Coverage concerns the observed intersection. It cannot measure utility outside the scan. Median filling before smoothing can also affect gradients next to gaps. |
| **EDS and FIRE.** Stored elemental contrast and mechanical response depend on acquisition and calibration. | Exclusion from prospective scoring and refusal of unsupported inclusion measurements | No validated development threshold for the brass inclusion, calibrated concentration, polymer phase assignment or modulus estimate is available. |
| **Missing modalities.** Deleting incomplete specimens would change the population being compared. | Wire quadrant methods are unavailable. Fusion falls back to SE. The encoder accepts availability flags. BSD contrasts use paired subsets. | Complete-case performance cannot be extrapolated to missing detectors. An availability flag cannot reconstruct absent evidence. |

### Physical footprint and instrument time

The [physical replay](../experiments/adaptive_measurement/exploratory_real_physical/physical_budget_comparison.csv) checks survey side length within 5% of the requested value. Rounded sides differ on polymer and wire. A tolerance on side length does not guarantee identical areas, non-overlap or native sample counts. The residual static queue additionally lacks the pairwise spatial suppression used by the prior-only control. Repeated coverage of the same structure can depress its union score.

The scorer reports requested area and realized support separately. Neither captures positioning, settling, drift, tip condition, scan direction or detector overhead. No matched live sequence establishes acquisition-time savings. A small area fraction cannot be converted into a speedup or a validated instrument schedule.

## 3. External validity and synthetic transfer

The [simulator](../microscientist_core/adaptive/synthetic_world_v2.py) creates height and survey channels from shared latent variables. The synthetic AFM derives directly from height. The detector signal explicitly encodes derivatives of that same field. In particular, the same additive noise realization enters all four quadrants and cancels in signed differences. Stressing noise in this generator does not establish robustness to independently noisy detectors.

The benchmark includes partial support, composition-dominant contrast, shifts, weak association and absent BSD. These controls expose several failure modes. They cannot establish the distribution of real materials, scanner errors or interactions between measurement and specimen. The 40 residual-test seeds are independent draws from the same generator family. They are not an external laboratory cohort.

The three [real replay fields](DATASET.md) differ in pitch, material, acquisition extent and available channels. Field-level reporting prevents a pooled result from hiding those differences. With no repeated independent material series or prospective experimental acquisition, generalization to another instrument or specimen remains unknown.

## 4. Representation learning and sequential utility

### Why reconstruction did not translate into selection

The masked model learns to reconstruct survey pixels and gradients. A decoder with spatial skip connections can use information absent from the pooled embedding. The [extractor](../microscientist_core/learning/embeddings.py) also marks a channel unavailable if a centered context does not fit. A valid 24-pixel measurement window can lack a full 64-pixel context.

The [reconstruction diagnostics](../experiments/representation_learning/eval/representation_metrics.json) show lower validation image error for the masked model than for random initialization on the probe patches. Nevertheless, the [paired factorial comparison](../RESULTS.md) favors classical adaptive descriptors by 22.97 percentage points. The patch correction, random-encoder control and downstream ridge probe help distinguish objectives. They do not identify a single cause. Reconstruction error cannot certify acquisition utility.

The [SE-only patch count](DATASET.md) also differs from the current driver’s implied count. The multichannel validation dataset estimates its own scaling statistics. These points limit exact historical reconstruction and comparisons across training modes.

### Kernel scaling and the rejected correction

A unit feature length scale in a high-dimensional standardized space can make nearly every off-diagonal feature covariance negligible. A spatial kernel multiplied by this factor cannot restore the lost covariance. The [development scale diagnostic](../experiments/representation_learning/diagnostics/learned_kernel_fix/development_decision.json) restored substantial similarity at the median distance, yet the coverage improvement interval crossed zero. The corrected kernel failed its promotion rule. Neither a successful numerical change nor a development-only gain demonstrates improved unseen-specimen performance.

### Limited improvement from adaptation and gating

At five requests the static GP has already observed the first request. The adaptive contrast measures the benefit of **subsequent** reranking. Its classical interval spans both small losses and gains. The comparison does not prove equivalence or predict behavior at larger budgets.

The [residual study](../experiments/reliability_gated_acquisition/complete_validation/meta.json) compares the learned mixture with a classical residual model and with the survey prior alone. The learned increment was +0.18 percentage points with an interval crossing zero. The static prior had a slightly higher mean than the gated model. The gate is a fixed development decision and does not estimate per-request reliability. The evidence favors the prior as the main explanation for the improvement over ordinary adaptive GP. It does not support attributing the full effect to learning, active adaptation or uncertainty calibration.

## 5. Statistical eligibility

- **Sampling unit.** The [paired bootstrap](../microscientist_core/adaptive/evaluation.py) resamples specimen differences. Patches, prefixes, channels and random repetitions on a field are correlated. Treating them as replicates would narrow intervals artificially.
- **Missingness.** BSD comparisons use 87 of 100 factorial specimens and 35 of 40 residual specimens. All-specimen and complete-case means have different denominators. Paired estimates apply only to jointly eligible observations.
- **Uncertainty.** Percentile intervals condition on the generator, scenario mixture and chosen controls. Multiple contrasts and reused development specimens limit confirmatory interpretation. Bootstrap spread does not quantify registration bias or calibrated per-window confidence.
- **Endpoint.** The top-decile gradient proxy favors steep structure. Ties can change the reference fraction. A flat but chemically important region can score poorly. No conclusion about universal scientific value, information gain or chemical discovery follows.

## 6. Software, reasoning and access boundaries

| Component | What the implementation checks | What remains unresolved |
|---|---|---|
| [Claude tools](../studio/api/claude_agent.py) | Server-side tools supply recorded values, numerical operations and access checks. Planning responses withhold restricted comparisons. | Model wording, tool selection and interpretation may be wrong. The [case checker](../results/claude_agent_eval_structured_summary.json) includes two failed connected cases. Pattern matching can mishandle negation. A pass rate cannot certify autonomous scientific reasoning. |
| [Session state](../studio/api/studio_sessions.py) | Scope changes revoke review grants. The server verifies target locks and controls reveals. | Session identifiers and owner labels do not establish individual identity. Public retrospective data can be consulted independently. Workflow enforcement is insufficient for confidential multi-user isolation. |
| [Pages adapter](../studio/web/src/demo/router.ts) | Serves recorded synthetic results and replay. [ONNX Runtime Web](../studio/web/src/demo/onnxInference.ts) performs genuine patch inference. | Reference arrays and recorded targets are downloadable. A disabled button does not enforce secrecy. Browser inference does not recompute the benchmark, retrain a model or drive an instrument. |
| [Render service](../render.yaml) | One [server worker](../scripts/docker_entrypoint.sh), concurrency and session limits, forced offline defaults and an optional bearer check | In-memory sessions and rate counters reset. The default temporary spending ledger has no demonstrated persistence across redeployments. A local smoke test cannot establish sustained cloud capacity or availability. Keep public Claude disabled pending verified authentication and durable spending enforcement. |

## 7. Claim validity

| Classification | Claims supported at this level |
|---|---|
| **Demonstrated** | Recorded synthetic paired effects at five requests, execution of guarded replay, public asset integrity checks and browser inference on the supplied examples |
| **Exploratory** | Conditional physical-field coverage, nominal geometry associations, development probes and explanations of representation failure |
| **Unsupported** | Superior learned acquisition, significant classical adaptive benefit in the factorial, a distinct learned-gate advantage, validated real-world transfer, calibrated confidence or acquisition-time savings |
| **Out of scope** | Microscope actuation, certified metrology, quantitative chemical or mechanical diagnosis and unsupervised instrument operation |
