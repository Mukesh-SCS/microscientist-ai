# Scoring defect note (preserved original run)

## Defect

`eval_row_stage_band` unpacked `index_to_stage` as `(y, x)` but the function returns `(x, y)`.
Brass evaluation scoring used an incorrect stage-y band, producing `empty_proxy` for all brass policies.

## Scope

- Prospective targets and parameter freeze were not affected.
- Polymer fine and wire scores in this preserved folder were not caused by this bug (they do not use the row band).

## Handling

- This directory preserves the original defective evaluation outputs.
- Corrected scoring is under `experiments/evaluation/` (see `evaluation_manifest.json`).
- No evaluation-based retuning of policies or targets.
