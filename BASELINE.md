# Bloom-KT Baseline

## Fixed development baseline

**Model:** Bloom Dual-Branch Middle V2  
**Build:** `BLOOM_DUALBRANCH_MIDDLE_V2_20261020`

This repository uses this version as the fixed starting point for subsequent model experiments.

## Core architecture

### Stage A — Strong KT reference
- Question-level causal KT.
- 4 stacked historical-attention blocks by default.
- No QERM/GCN question-enhancement path.
- No Bloom/cognitive inputs.
- This stage is the numerical reference used to judge whether Bloom modeling adds predictive value.

### Stage B — Independent six-dimensional Bloom ability tracker
Six dynamic state trajectories:
- Remember
- Understand
- Apply
- Analyze
- Evaluate
- Create

Implementation:
- Six independent state trajectories.
- One parameter-shared GRU.
- A zero-demand Bloom level does not update.
- Prediction at position t uses only interactions before t.
- No KT hidden state is fed into the ability tracker.
- No shared/global student ability state.

### Stage C — ACA middle fusion
The six matched Bloom coordinates are:

`matched = ability × exposure_support × current_Bloom_demand`

ACA is a zero-preserving two-layer projection:

`6 -> 64 -> d_model`

with no bias. The projected condition is added to the KT intermediate representation **before the final historical-attention block**.

Training protocol:
1. Train Stage A.
2. Train Stage B independently.
3. Restore A and B, freeze both.
4. Train only ACA in Stage C.
5. Validation selects checkpoints.
6. `test_window` is evaluated only after checkpoint selection.

## Default XES3G5M configuration

- fold: 0
- seed: 42
- batch: 64
- eval_batch: 256
- max_epochs: 100
- patience: 10
- min_delta: 0.001
- d_model: 64
- d_ff: 256
- n_blocks: 4
- attention heads: 8
- dropout: 0.1
- history-focus decay: 0.9
- ability hidden size: 8
- support_tau: 16
- fusion_scale: 0.5
- expected test_window scored N: 1,099,197

## Reference result previously obtained on XES3G5M

- Stage A TEST AUC: **0.828963867**
- Stage B TEST AUC: **0.730060784**
- Stage C TEST AUC: **0.828812364**
- C - A: **-0.000151503**

These values document the baseline behavior; Stage C is not claimed as an improvement over Stage A.

## Explicitly excluded from this baseline

The baseline does **not** contain:
- shared/global proficiency
- theta_t shared ability
- difficulty-adjusted evidence e_t
- Bloom residual abilities
- Joint training from Stage A
- trainable Block4 adaptation experiments
- concat fusion variants
- B1/B2 nuisance-state model
- QERM/GCN

## Development rule

All substantial architecture experiments should start from this fixed baseline.

- If a modification is effective and survives the required validation/TEST protocol, preserve it on a separate named branch and document the change and result.
- If a modification is ineffective, do not stack further changes on top of it. Abandon that experimental branch and restart from this baseline.
- Do not silently modify the baseline branch.

## Core files

- `pykt/models/bloom_dualbranch_middle_v2.py`
- `examples/train_bloom_dualbranch_v2.py`
