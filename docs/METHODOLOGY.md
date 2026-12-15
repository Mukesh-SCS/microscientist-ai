# Scientific Methodology and Computational Architecture

## 1. Which measurement should come next?

A survey provides a secondary-electron image $S$, optional backscattered-electron detector quadrants and survey geometry. A candidate $i$ is a square window $W_i$ with a center, physical footprint, survey descriptor and prior score. For a budget $K$, the planner requests at most $K$ windows. The static study locks the entire ranking before reading references. Sequential replay may condition the next request on previously revealed **local** AFM measurements.

The scientific objective is to cover as much of a held-out high-gradient set as possible at a fixed requested area. That set is unavailable at decision time. Static policies rank survey evidence. Sequential policies optimize a surrogate acquisition score. Only the independent scorer measures final coverage. In particular, choosing a large predicted local gradient need not maximize the number of *new* high-gradient samples covered.

The [protocol](EXPERIMENTAL_PROTOCOL.md) specifies comparisons and eligibility. The [results record](../RESULTS.md) gives measured effects.

## 2. Geometry and observability

For an $H\times W$ array of physical width $L_x$ and height $L_y$, pitches are $p_x=L_x/W$ and $p_y=L_y/H$. With increasing axes and stage origin $(x_0,y_0)$, [the grid implementation](../microscientist_core/coordinates.py) gives

$$
x=x_0+(c+1/2)p_x,\qquad y=y_0+(r+1/2)p_y,
$$

$$
c=(x-x_0)/p_x-1/2,\qquad r=(y-y_0)/p_y-1/2.
$$

For a decreasing axis, measure inward from its upper edge instead. Survey indices are zero-based and rectangles are half-open. The scorer maps the first and last included pixel centers and expands the bounding box by half a pitch. It tests native AFM sample centers against this physical box. Resizing a whole AFM array to the survey shape would silently assume equal stage extents.

The coordinate library also implements anisotropic scaling after planar rotation, followed by translation. The reported static scores use nominal stage coordinates. A transform fitted to maximize agreement on an evaluation image would change the question. Neither signed detector orientation nor primary cross-modal placement has been validated.

For sequential native-grid replay the mapping function intersects the request with AFM support. When given a matched physical side, it rounds that length separately in AFM rows and columns and rejects a window that cannot fit. The default geometric support threshold is 0.25. Finite sample support is checked separately. A partially intersecting request can therefore contribute to retrospective coverage while failing to provide a usable online observation.

## 3. Classical survey evidence

[Policy maps](../microscientist_core/policies.py) use a finite-pixel scaling operator on each survey or eligible crop. Let $q_j$ denote its $j$th percentile for the map being scaled.

$$
R(v)=\operatorname{clip}\left(\frac{v-q_1}{\max(q_{99}-q_1,10^{-12})},0,1\right).
$$

Fewer than eight valid samples leave the map undefined. Write $G_\sigma$ for Gaussian smoothing in pixels and $U_7$ for a 7 × 7 uniform filter with nearest-edge extension. SE NaNs are filled with the finite median for filtering, or zero if no finite samples exist. Scaling retains the original validity mask.

| Policy | Implementation |
|---|---|
| Random sampling (B0) | Seeded draw from geometrically eligible centers with spatial suppression |
| SE intensity contrast (B1) | $R(\lvert G_2 S-\operatorname{median}(G_2 S)\rvert)$, taking the median on valid SE sites |
| SE gradient (B2) | $R(\lVert\nabla G_1 S\rVert_2)$ with unit pixel spacing |
| SE texture (B3) | $R(\max(U_7(S^2)-(U_7 S)^2,0))$ |
| BSD sum contrast (B4) | $R(\lvert G_2 Q-\operatorname{nanmedian}(Q)\rvert)$, with NaNs zero-filled for smoothing and the median taken **before** smoothing |
| BSD difference magnitude (B5) | $R(D)$ as defined below |
| Quadrant evidence (M1) | The same array as B5 |
| Equal-weight evidence fusion (M2) | Pixelwise mean of eligible B1, B2, B4 and B5 maps. Without quadrants, use B1, B2 and B3 |

For [quadrant processing](../microscientist_core/quadrants.py), $q_{SE}$ denotes the southeast detector, distinct from the secondary-electron survey. All four arrays must share a two-dimensional shape. All four readings must be finite and their sum must exceed $10^{-12}$.

$$
\begin{aligned}
Q &= q_{NE}+q_{NW}+q_{SE}+q_{SW},\\
d_x &= q_{NE}+q_{SE}-q_{NW}-q_{SW},\\
d_y &= q_{NE}+q_{NW}-q_{SE}-q_{SW},\\
D &= \sqrt{(d_x/Q)^2+(d_y/Q)^2}.
\end{aligned}
$$

Exchanging axes or reversing signs preserves $D$. Gain imbalance, material contrast and detector response can still affect it. There is no calibrated conversion to slope or height. M1 and B5 consequently provide one detector ranking under two historical identifiers.

M2 drops maps with fewer than eight finite values or standard deviation below $10^{-8}$. Each pixel averages finite contributors only. A pixel without contributors remains undefined. This rule supplies no probability of reliability.

**The synthetic controls differ.** The [v2 simulator](../microscientist_core/adaptive/synthetic_world_v2.py) returns $D_s=\sqrt{d_x^2+d_y^2}$ without division by $Q$. Synthetic intensity and BSD controls use regional means of $S$ and $D_s$. Synthetic equal-weight fusion averages those two means. Substituting B1, B5 or M2 would change the experiment.

## 4. Static measurement planning

[Prospective selection](../microscientist_core/prospective.py) checks allowed survey paths, extracts the evaluation crop before feature computation and restores the native row offset on output. The side $s=\max(32,\lfloor\min(H,W)/20\rfloor)$ uses the full native survey dimensions. With $h=\lfloor s/2\rfloor$, the window starts at $(r-h,c-h)$ and extends $s$ pixels on each axis.

The [selector](../microscientist_core/selection.py) enumerates centers from $h$ inclusive to the corresponding dimension minus $h$ exclusive, subject to row restrictions. It divides the filtered sum of valid scores by the valid count. Windows with no finite mean cannot rank. Sort descending by mean, then ascending by row and column. After a selection, reject centers satisfying

$$
\max(\lvert r-r_i\rvert,\lvert c-c_i\rvert)\leq 5h.
$$

B0 uses the same geometric restrictions. Stop at five or when eligible centers run out. Budget curves use prefixes. For $k$ selected windows, the summed requested area is $k s^2p_xp_y$. The [corrected table](../experiments/evaluation_v3_completion/baseline_comparison.csv) gives approximately 9.7084, 20 and 45 µm² for five brass, polymer and wire requests, respectively. Equal budgets apply **within** fields. Area does not encode travel, stabilization, dwell or readout.

## 5. MicroEncoder

### Survey tensors and masks

The [dataset](../microscientist_core/learning/dataset.py) orders channels as SE, BSD northeast, northwest, southeast and southwest. With channel median $m$, the divisor uses $1.4826(\operatorname{median}(\lvert x-m\rvert)+10^{-6})+10^{-8}$. Values are centered and clipped after scaling to the interval [−5, 5]. Below 16 finite samples the stored location and scale default to zero and one. Partly missing patches use a finite patch median for NaNs. Unavailable channels receive zero data and a zero availability flag.

The multichannel training dataset independently drops each available BSD channel with probability 0.15. SE is spared. Let $A$ broadcast the five availability flags and let $M$ be a single spatial visibility mask. The [encoder](../microscientist_core/learning/encoder.py) receives ten planes

$$
X_{\mathrm{in}}=\operatorname{concat}(X\odot A\odot M,A).
$$

At 64 × 64, an 8 × 8 grid of independent random draws is thresholded at 0.5 and expanded by nearest-neighbor interpolation. A visible block has $M=1$. The hidden fraction varies by draw. Embedding extraction uses full spatial visibility.

### Architecture

| Stage | Output for one patch | Operation |
|---|---|---|
| Stem and block 1 | 32 × 64 × 64 | 3 × 3 convolution, batch normalization, GELU, then two convolution–normalization–GELU layers |
| Blocks 2–4 | 64 × 32 × 32, 128 × 16 × 16, 256 × 8 × 8 | Each starts with a stride-two 3 × 3 downsampling convolution, followed by a two-layer block |
| Embedding | 64 | Global average pool to 256 values and linear projection |
| Decoder seed | 256 × 4 × 4 | Linear expansion and reshape |
| Reconstruction | 5 × 64 × 64 | Four upsampling blocks with output widths 128, 64, 32, 32, followed by a 1 × 1 head and output resizing |

The [decoder](../microscientist_core/learning/decoder.py) uses stride-two 2 × 2 transposed convolutions, additive 1 × 1 projected skips from blocks 3, 2 and 1, and two convolution–normalization–GELU layers per block. It bilinearly aligns unequal skip shapes and resizes the final output as needed. The decoder thus has access to spatial information that the planner’s pooled vector lacks.

### Reconstruction loss and training

The [objective](../microscientist_core/learning/objectives.py) uses forward differences padded with zero at the last row and column. Define $g(X)=\sqrt{(\Delta_x X)^2+(\Delta_y X)^2+10^{-12}}$. For masked training $w=A\odot(1-M)$. The ordinary autoencoder uses $w=A$.

$$
\begin{aligned}
Z &= \max(1,\sum_j w_j),\\
L_I &= Z^{-1}\sum_j w_j\lvert\hat X_j-X_j\rvert,\\
L_G &= Z^{-1}\sum_j w_j\lvert g(\hat X)_j-g(X)_j\rvert,\\
L &= L_I+0.5L_G .
\end{aligned}
$$

The sum spans the batch, channels and pixels. Gradients are computed before weighting. This objective rewards survey reconstruction, with no AFM term. The [seed-zero configuration](../experiments/representation_learning/microencoder/mae/config_seed0.json) records 2,846,597 trainable parameters for the full autoencoder. [Training](../microscientist_core/learning/train.py) used AdamW, learning rate $3\times10^{-4}$, weight decay $10^{-4}$, batch size 64, mixed precision, up to 40 epochs and patience eight. The [development split](DATASET.md) excludes benchmark specimens. The training driver constructs the validation dataset without passing training statistics, allowing it to estimate its own normalization. Inference uses checkpoint statistics.

### From reconstruction to measurement selection

[Embedding extraction](../microscientist_core/learning/embeddings.py) centers a 64-pixel context on a 24-pixel request. A channel whose slice lacks the full shape is marked unavailable. Thus an eligible request near a boundary can lose embedding context. Global pooling, skip-assisted reconstruction, context loss and kernel scaling are plausible explanations for weak selection. The experiment does not isolate their causal contributions. The [development diagnostics](../experiments/representation_learning/diagnostics/encoder_diagnostics.json) and [factorial results](../RESULTS.md) both favor classical descriptors.

The [exporter](../scripts/export_microencoder_onnx.py) provides separate encoder and reconstruction graphs. The [browser](../studio/web/src/demo/onnxInference.ts) feeds float32 data of shape [1, 5, 64, 64] and availability [1, 5]. Reconstruction adds a [1, 1, 64, 64] mask. The graphs produce a 64-vector and, for reconstruction, five image planes. The configured provider is single-threaded WebAssembly. This computation does not rerank recorded targets.

## 6. MicroAdaptive

### Candidates, observations and access boundaries

The factorial and residual studies use a stride-eight lattice of 24 × 24 requests, each 1.2 µm square. [Feature extraction](../microscientist_core/adaptive/features.py) computes the finite mean, standard deviation and 90th percentile of each of $S,D_s,Q$, followed by mean SE gradient magnitude at unit spacing. Missing BSD triples are zero. Nonfinite vectors are discarded. Candidate locations use index times pitch plus origin, so pairwise spatial differences are invariant to a common half-pixel shift.

The classical prior $p_i$ averages regional SE and detector magnitude means when both exist and otherwise uses mean SE. Learned-only candidates use the embedding coordinates and their arithmetic mean as initial score. [Hybrid candidates](../microscientist_core/adaptive/candidates.py) concatenate descriptors and embeddings while retaining the classical score. Spatial-only candidates use a zero initial score. Thus a representation comparison also changes initialization.

1. **Survey.** Construct candidates without AFM support masks.
2. **Propose.** Score unblocked candidates and retain a pending request.
3. **Lock.** The [observation store](../microscientist_core/adaptive/observation_store.py) binds a proposal to a window hash.
4. **Observe.** A reveal without a lock is withheld. The local routine rejects out-of-bounds requests and patches with less than 25% finite support. Otherwise it median-fills NaNs, smooths at one pixel, differentiates with physical spacing and returns the mean gradient magnitude on finite sites.
5. **Update.** [The session](../microscientist_core/adaptive/session.py) records the observation at reveal. A missing observation consumes one request and blocks the site without entering the regression as zero. The explicit update operation reports predictions.
6. **Repeat.** Stop at budget or exhaustion. The static GP fixes its remaining queue after its first request. Its adaptive counterpart recomputes the ranking. The shared start is within a representation pair.

### Exact Gaussian process and acquisition

[SurrogateConfig](../microscientist_core/adaptive/surrogate.py) supplies the benchmark parameters. For candidate features $f$, let $z=(f-\bar f)/(\operatorname{sd}(f)+10^{-8})$ componentwise over the candidate set. Let $u$ denote physical coordinates in µm. The [planner](../microscientist_core/adaptive/gp_planner.py) uses

$$
k(i,j)=\exp\left(-\frac{\lVert u_i-u_j\rVert^2}{2(1.5)^2}\right)
\exp\left(-\frac{\lVert z_i-z_j\rVert^2}{2(1.0)^2}\right).
$$

The spatial control omits the second factor. With no usable observations, the mean is $p_i$ and the variance is one. After the first usable observation the ordinary GP uses the **constant** mean $m=\operatorname{mean}_i p_i$. For observed indices $O$, define $C=K_{OO}+(0.05+\epsilon)I$ and $k_i=K_{Oi}$. The implementation uses Cholesky solves with jitter $\epsilon=10^{-8}$ and retries with $10^{-4}$ if factorization fails.

$$
\begin{aligned}
\mu_i &= m+k_i^\top C^{-1}(y_O-m\mathbf{1}),\\
v_i &= \max(10^{-12},1-k_i^\top C^{-1}k_i),\\
i^\star &= \arg\max_{i\in\mathcal E_t}\left(\mu_i+1.5\sqrt{v_i}\right).
\end{aligned}
$$

The eligible set excludes attempted centers and sites at Euclidean distance less than 1.2 µm from them. The upper confidence bound (UCB) is a ranking heuristic. Its standard deviation is model-based and lacks empirical confidence calibration.

**Studio distinction.** [FastAPI synthetic sessions](../studio/api/adaptive_session.py) instantiate [SyntheticWorld](../microscientist_core/adaptive/synthetic_benchmark.py) at 192 × 192, stride six, with the base planner defaults of 2 µm spatial scale and 1.5 µm redundancy. They exercise [interactive replay](../microscientist_core/adaptive/replay.py), separate from the frozen v2 factorial.

## 7. Physics-informed residual GP

The [residual planner](../experiments/reliability_gated_acquisition/method_v1.py) retains the candidate-specific survey prior at every step. “Physics-informed” refers to the use of detector and SE responses as a proxy for relief. The prior is neither an instrument calibration nor a solution of a forward physical model.

Let $R_\ell(a,b)=\exp(-\lVert a-b\rVert^2/(2\ell^2))$. Classical and learned features are standardized separately. For the [frozen gate](../experiments/reliability_gated_acquisition/gate_freeze_v1.json),

$$
k_R(i,j)=R_{1.5}(u_i,u_j)
\left[(1-w)R_{1.5}(z_i^C,z_j^C)+wR_3(z_i^L,z_j^L)\right].
$$

A development rank correlation of at least 0.15 between mean embedding and residual relief allows $w=0.25$. The gate is fixed across test specimens. A disabled gate or unavailable embedding matrix gives $w=0$. With $C_R$ and $k_{Ri}$ formed as above using the residual kernel,

$$
\mu_i^R=p_i+k_{Ri}^\top C_R^{-1}(y_O-p_O),\qquad
a_i^R=\mu_i^R+1.5\frac{\max(K-t,1)}{K}\sqrt{v_i^R}.
$$

Variance follows the same unit-diagonal formula. The counter $t$ includes missing attempts. The [prior-only control](../experiments/reliability_gated_acquisition/run_complete_validation.py) sorts $p_i$ with spatial suppression and never conditions on AFM. It slightly exceeds the gated mean. The small gated versus ungated difference and the strong prior-only result support attributing most of the observed advantage to the prior. The comparisons do not uniquely decompose all design changes.

## 8. Scientific agent and numerical authority

[FastAPI](../studio/api/main.py) binds the active field, run, policy and region to [server session state](../studio/api/studio_sessions.py). A client assertion of a lock or reveal cannot grant review access. Static review checks a recorded target and grants retrospective access to the bound scope. Adaptive replay uses a separate one-use reveal permission. Session labels identify context and do not authenticate a human owner.

The [Claude tool layer](../studio/api/claude_agent.py) lets a model choose supported operations, relate observations and explain uncertainty. Python reads locked targets, computes or retrieves comparisons and executes adaptive operations. Planning mode withholds reference scores and restricts comparisons. The [offline agent](../studio/api/agent.py) supplies rule-based responses without a model request. [Regression tests](../tests/test_release_regressions.py) exercise scope changes, fabricated locks and withheld scoring. Public files and retrospective endpoints remain accessible outside the prospective workflow.

## 9. Scientific scoring

Let $V$ denote finite AFM samples in the declared evaluation overlap. The [native scorer](../microscientist_core/scoring.py) median-fills missing heights for smoothing, applies a one-pixel Gaussian, and computes $g=\lVert\nabla_{p_y,p_x}G_1 H_{\rm AFM}\rVert_2$. For a selected set of windows,

$$
P=\{j\in V:g_j\geq q_{90}(g_V)\},\qquad
C_k=\frac{\left|P\cap\bigcup_{i=1}^{k} W_i\right|}{|P|}.
$$

Here each $W_i$ denotes covered reference samples. Boundary ties can enlarge the top decile. The union counts a sample once. Fewer than 16 valid gradient samples give an empty mask. Native scoring also refuses nearly constant reference gradients with standard deviation below $10^{-15}$. [Synthetic scoring](../microscientist_core/adaptive/evaluation.py) uses finite co-grid AFM support and the same percentile helper, without the extra native constant-field guard.

The online relief statistic is local and continuous. Coverage requires the global reference and is calculated after selection. Paired differences use only mutually eligible specimens. The reported intervals resample specimen differences, never pixels. See [statistical analysis](EXPERIMENTAL_PROTOCOL.md) for interpretation.

## 10. System architecture

~~~mermaid
flowchart LR
  D[Microscopy datasets] --> E[Scientific processing engine]
  E --> C[Classical descriptors]
  E --> S[Synthetic surveys]
  S --> M[MicroEncoder]
  C --> A[MicroAdaptive]
  M --> A
  C --> P[Static locked targets]
  A --> V[Scientific evaluation]
  P --> V
  D --> R[Scoring references]
  R --> V
  V --> F[FastAPI]
  A --> F
  T[Claude tools] <--> F
  F <--> U[React Studio]
  H[Render] --> F
  M --> O[ONNX Runtime Web]
  O --> U
  G[GitHub Pages] --> B[Recorded synthetic replay]
  B --> U
~~~

The diagram combines alternative execution paths. Pages uses the browser adapter and packaged assets. The connected build communicates with FastAPI. Only the latter has an optional server-side Claude path. [Setup instructions](../README.md) describe how to run each build.
