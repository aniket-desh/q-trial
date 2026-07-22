# Day 3: Causal semantic edit transfer

## Question

Can an interpretability interface learned from independent reference models specify the
same contextual substitution inside a new checkpoint through a small adapter? Day 2's
sparse and dense readout deficits had rank agreement 0.783, so this experiment reverses
the map and compares sparse and dense reference displacements against one behavioral
target.

## Rejected pilots

The v1 pilot calibrated separate sparse and dense midpoint patches on the anchors and
transported their mean output log-odds effects. Its frozen cross-anchor gate required
median recovery at least 0.25 with at least 75% positive edits. It failed before any
candidate or validation score was opened:

| reference | sparse recovery / positive | dense recovery / positive |
|---|---:|---:|
| A | 0.187 / 0.668 | 0.011 / 0.508 |
| B | 0.183 / 0.645 | 0.012 / 0.504 |

This was not a coordinate slicing bug: each anchor received its own native residual
slice. The patched anchor effects themselves were not portable, especially for the raw
dense control. By contrast, the clean donor-versus-recipient next-token effect was
portable across anchors: A recovered 0.639 with 0.941 positive edits and B recovered
0.620 with 0.930 positive edits.

The clean donor target was still not reachable enough from a midpoint patch. Reference A
recovered 0.340 with the sparse midpoint edit and 0.385 with the native dense midpoint
edit; B recovered 0.324 and 0.357. Sparse-to-native midpoint recovery was 0.784 and
0.797, respectively, but the dense control failed the frozen 50% reachability gate. The
revision therefore keeps the reference midpoint sources but evaluates their transfer at
the candidate's normalized final readout state.

The first final-readout smoke used 32 fit occurrences per token, rank at most 512, and a
largest budget of `2^20`. Exact native donor replacement passed, but the dense deficits
were 0.652 and 0.660 for references A/B on the first TRAIN-only candidate. Expanding to
64 fit occurrences, rank 1024, and `2^21` exposed inverse instability rather than fixing
it: dense audit deficit was minimized near rank 32 at roughly 0.74, then rose above 1.1
while fit MSE fell monotonically to `1e-6`. A cumulative minimum of audit deficit would
both miss the unchanged 50% gate and select on the held-out behavioral endpoint.

The final revision adds the missing regularization selection experiment. It preserves
the 64-occurrence prefix, token positions, and audit pairs, but uses the first 48 points
for fitting and the last 16 for activation-only calibration. If this ridge-calibrated
revision misses the same dense gate, the edit-transfer direction stops rather than
expanding the frontier or relaxing the gate again.

## Frozen reference instrument

References A/B and their trained crosscoders are unchanged. New TRAIN rows are disjoint
from crosscoder training and Day 2 adapter/audit rows. For each of the same 32 frequent
tokens, choose one absolute position with sufficient coverage for:

- 48 occurrences for fitting a reference-to-candidate adapter;
- 16 occurrences forming eight bidirectional activation-calibration pairs;
- four row-disjoint audit pairs.

All selected sequence rows are globally unique. Pairs have the same token and absolute
position, and both directions are evaluated. For
recipient `i` and donor `j`, the sparse source displacement is the difference between
their full decoded shared-interface reconstructions. The dense control is the
corresponding difference between concatenated raw L16/L20 midpoint residuals. Both are
2304-dimensional. No SAE atoms are matched or selected.

The builder performs no patched-output calibration. It stores the scalar-RMS-normalized
fit-source SVD plus calibration and audit displacements after checking full provenance,
split integrity, finite antisymmetric deltas, nontrivial scale, and effective rank at
least 1024. Clean anchor outputs only gate whether the donor substitution has a stable
semantic effect across the two anchors.

## Candidate refactoring

Let `z_M(i)` be the candidate's normalized final readout state: the input to `lm_head`
after the final RMS normalization. Fit deterministic ridge reduced-rank regression from
the reference midpoint vector to `z_M` on the 48-point adapter split, centered by exact
`(token, position)` group. For source SVD `X = U diag(s) V^T`, use

`lambda = alpha sum(s^2) / 2304`,

`C_alpha = diag(s / sqrt(s^2 + lambda)) U^T Y`,

and the rank-`r` decoder implied by the truncated SVD of `C_alpha`. The frozen grid is
`alpha = 0` plus `2^k` for `k = -12, -10, ..., 8`. Ranks are

`1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024`.

For candidate width `d`, rank `r` costs `P = r(2304 + d - r)` effective parameters.
At each power-of-two budget from `2^12` through `2^21`, separately for each candidate,
reference, and source family, select the feasible `(r, alpha)` with lowest calibration
pair displacement MSE:

`mean ||B(u_j - u_i) - (z_M(j) - z_M(i))||^2`.

Selection never reads calibration logits, audit outputs, causal deficit, or validation.
The budget curve evaluates that selected adapter on untouched audit pairs; it does not
interpolate ranks or take a lower envelope of audit deficit. Sparse and dense receive
the same rows, grid, budgets, and parameter-count rule.

Both source families receive the same full-strength contextual operation and target:

`z'_M(i,j,r) = z_M(i) + B_r (u_R(j) - u_R(i))`,

`q*(i,j) = q_M(j)`.

Thus `EDIT_STRENGTH = 1.0`. There is no candidate-specific gain or output fitting. The
native displacement is exactly reachable because

`z_M(i) + (z_M(j) - z_M(i)) = z_M(j)`,

and the remaining unembedding is pointwise. Sparse and dense adapters are therefore
judged against the same clean donor distribution rather than family-specific patch
effects.

The causal deficit uses forward KL and a ratio of sums over edits:

`D_f(M,R,P) = sum KL(q* || q_edit) / sum KL(q* || q_M(i))`.

Audit pairs are split deterministically in half. The primary higher-is-worse scalar is

`causal_edit_excess(M) = mean_R,half AUC_logP(D_sparse - D_dense)`.

Sparse and dense AUCs, the signed A-minus-B excess, and the signed audit-half difference
are retained as diagnostics.

## Frozen gates and falsifiers

- Fit, calibration, and audit rows must be globally unique and mutually disjoint;
  calibration and audit pairing must each be a fixed-point-free involution. Sparse/dense
  displacements must be finite, antisymmetric, nontrivial, and rank at least 1024.
  References A/B must select identical TRAIN points.
- The clean donor output effect must have cross-anchor median recovery at least 0.5 with
  at least 90% positive edits.
- A zero readout-state addition and an exact native donor displacement must each have KL
  below `1e-6`. Target denominators must be finite and nontrivial in each audit half.
- Ridge and rank selection must use only finite calibration activation MSE. Causal
  deficit is not required to be monotone because model-dependent nonmonotonicity is
  itself signal.
- Every candidate/reference dense curve must recover at least 50% at the largest common
  `2^21` budget. Failure invalidates the excess interpretation for the whole protocol;
  checkpoints are never silently removed.
- At the maximum budget, aligned transfer must beat a shuffled-fit adapter selected by
  the same activation-only policy and a reversed aligned edit by at least 0.10 deficit
  on average, separately for sparse and dense.
- Before validation is opened, reference A/B candidate rankings and the two audit-half
  rankings must each have TRAIN-only Kendall tau at least 0.5.

This is a final-state semantic substitution metric, not evidence that the transferred
vector reproduces the candidate's internal midpoint mechanism. The final readout site is
deliberate: it removes unreachable downstream dynamics and RMS-norm scale variation so
the score isolates whether the reference representation can specify the candidate's
behaviorally relevant donor state.

The current 24-model zoo is exploratory because its validation ranking is already known.
A fresh zoo seed is required for confirmation even if every frozen gate passes.
