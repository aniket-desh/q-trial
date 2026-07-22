# Day 5: Functional compression frontiers

This is a pre-results design record. Day 5 asks whether a model that generalizes at a
fixed TRAIN loss is easier to refactor into another executable form across unseen TRAIN
contexts. Every candidate statistic remains blind to validation until its TRAIN-only
anchor, null, seed, fold, and cache gates pass. The eventual test is ordinary and
granulated Kendall tau against held-out loss; no Day 5 tau is reported here.

The common object is a capacity--rate--distortion surface. For student or decoder tier
`c`, let `R_c(b)` be context-specific predictive distortion after receiving `b` billed
teacher bits, and let `R0` be its zero-message value. At each budget, the checkpoint is
selected by the running-best SOURCE contextual distortion. Its unseen target ratio is
then used without taking a target-side running minimum, so target worsening remains a
generalization failure. Budgets are code bits, not epochs, samples, or parameters.

## Attempted conditional codes

### v7: one independent marginal packet -- failed

**Operation.** A canonical FP16 packet transmitted the teacher's position-wise token
marginal estimated on 512 TRAIN rows disjoint from the 64-row teaching and audit folds.
A zero-head residual student then received hard teacher samples under a reconstructible
expected REC bound. The intention was to bill broad token behavior once and score only
the bits needed to transfer context-specific prediction.

**Failure.** On the first anchor's A shard, marginal mismatch still contributed
`0.342413` of initial audit KL, above the frozen `0.10` limit. The independent marginal
was not a sufficiently accurate nuisance baseline for the finite audit fold. The run
stopped before the zoo or validation; lowering the gate would have restored the same
marginal/token-frequency confound rejected on Day 4.

### v8: fully billed fold marginals -- failed

**Operation.** V8 sent separate canonical FP16 marginals for A and B, costing exactly
`2 * 16 * T * V` bits. In A-to-B, source messages were priced and learned relative to
`u_A`, while the same residual state was audited relative to `u_B`; B-to-A reversed the
roles and reset the learner. This is an explicitly transductive code: the target-derived
aggregate is transmitted and billed, and contains no within-fold row-to-distribution
assignment. Cyclic row shifts preserved each marginal while destroying that assignment.

**Failure.** After a replay-only BF16 dtype error was fixed without changing the
protocol, no aligned path reached even the easiest frozen remaining-distortion ratio
`rho = 0.8` within 32 epochs:

| anchor | A-to-B ratios, seeds 47001/47002 | B-to-A ratios, seeds 47001/47002 |
|---|---:|---:|
| L16 | 0.81448 / 0.81538 | 0.82508 / 0.82597 |
| L20 | 0.80883 / 0.81013 | 0.82442 / 0.81938 |

The best contextual recovery was about 17.4--19.1%, missing the declared 20% threshold
by 0.9--2.6 points. Every summary was therefore undefined before the null, code-CV, or
margin gates were applied. This is a reachability failure, not a null failure, and again
no zoo or validation score was opened.

### v9: bandwidth-outage frontier -- TRAIN-only protocol passed

**Operation and hypothesis.** V9 retains the v8 contextual decomposition and fully
billed packets, but measures the entire learning curve across a fixed public catalogue
of receiver capacities. The mechanical hypothesis is that reusable predictive structure
reduces expected remaining distortion across both small and large receivers, whereas a
memorized or idiosyncratic function helps only a narrow learner/budget combination.

The frozen tiers are `(L2, d128, h4)`, `(L4, d256, h4)`, `(L8, d512, h8)`, and
`(L12, d768, h12)`, all with long attention and receiver prior `1/4`. Each direction
uses 64 rows of length 256, batch size four, at most 32 epochs, and seeds 47001/47002.
The fold packet is conditioned on by the frontier but remains fully accounted as a
separate constant code segment. Nothing in the catalogue, prior, or schedule is selected
after observing zoo behavior.

**Primary scalar.** For a source fold, define one contextual-information payload

`J = N T I_Q(row; next token | position) / log(2)` bits.

Draw a hypothetical link budget `B ~ Exponential(mean = J)` and score

`k*(B) = argmin_{k: b_k <= B} R_source,k / R0_source`,

`F_c = E_B[R_target,k*(B) / R0_target]`.

The exact statistic is the exponential-weighted sum of this source-selected, target-
evaluated step curve; its final value extends to infinite budget, so an unfinished
trajectory is represented honestly rather than dropped or assigned a hand-picked
target. Average `F_c` over the
equal receiver-tier prior, A-to-B/B-to-A folds, and public seeds. Higher is
worse. Raw per-tier curves, inverse rates at fixed recoveries, and actual bits remain
diagnostics. Scaling both `B` and `J` from bits to nats leaves the score unchanged, and
refining the checkpoint grid cannot change the step integral.

**Falsifiers.** Source/target contextual-MI ratio must lie in `[0.8, 1.25]` in each
direction before `J` normalization is allowed. Rolls `{1, 17, 31}` are compared on the
anchors, then the strongest single roll is frozen for the fleet. Every aligned point is
compared with that null at the same bit budget; the same exponential weighting produces
an integrated null-selectivity gate. Marginal drift, packet quantization, decoder replay,
seed ranking, fold ranking, and complete-cache gates carry forward. V9 removes v8's
single-threshold discontinuity without retroactively weakening the failed `rho = 0.8`
gate. Both unscored anchors passed and froze roll 1 as the strongest matched null;
the final 24-model score is Kendall `tau = 0.116` and granulated `tau = 0.083`.
Fixed-tier ordinary taus range from `0.109` to `0.145`, so the operation is stable and
non-degenerate but weakly predictive.

## Parallel functional frontiers

### Spectral free energy and epiplexity

**Operation.** Two fixed random-GPT reservoirs map public contexts to features, with a
third disjoint TRAIN fold used only to whiten each reservoir. The readout target is the
candidate's contextual Hellinger signal

`Y(x) = (sqrt(q(.|x)) - sqrt(u_fold(.|position))) / uY`,

where `uY^2` is the mean raw target energy on the two unscored anchors. A ridge readout
with fixed `lambda = 3` is fitted on one TRAIN fold and audited on the other. Every
nonzero width in `{64, 128, 256, 512, 1024}` is evaluated without audit selection. A
source-selected point including width zero and three model-index bits is retained only as
an absolute-curve diagnostic. For readout singular values `s_i`, the bounded-observer
price is

`C_spec = 0.5 sum_i log2(1 + eta s_i^2)`.

The paper-consistent residual price is `L_res = n MSE / (2 lambda log(2))`, so
`F = C_spec + L_res + index_bits` is in bits. Fold marginals are canonical FP16 packets;
the primary is conditional on them and their complete cost is reported separately.

**Hypothesis and scalar.** A generalizing candidate should expose contextual structure
that a fixed observer can learn across rows. This uses Finzi et al.'s separation of
observer-learnable structure from unpredictable entropy. The higher-is-worse primary is
the negative aligned-versus-row-shift audit margin, matched at each fixed observer width
and normalized by the empty-observer contextual code `L0`. The Zhang--Levin epiplexity
term `S = C_spec(W*)`, the residual fraction, and the source-selected absolute ratio are
reported separately as diagnostics; none is treated as having an intrinsically
higher-is-worse direction.

The paper's reference implementation minimizes unnormalized squared error with
`X = Z / sqrt(m)`. With our normalized sufficient statistics, the identical solve is
therefore `lambda_eff = lambda * m / n`; if `W_z` acts on unscaled `Z`, the matrix billed
by the spectral code is `W_paper W_paper^T = m W_z W_z^T`. These factors are part of the
protocol rather than tunable calibration constants.

**Falsifiers and status.** A cyclic row shift must be harder to transfer than aligned
structure at the same program shape; dark-room cases require nontrivial `L0`.
Causality, whitening rank and condition, direct versus sufficient-statistic replay,
Hellinger algebra, reservoir-seed stability, and fold stability are hard gates. V1
passed its software gates but used
`lambda` directly with normalized statistics and omitted the `sqrt(m)` conversion in the
spectral code. Its TRAIN-only calibration consequently chose width 1024 everywhere,
recovered only about 5% of aligned audit structure, and assigned an implausibly tiny
program fraction around `1e-6`. V1 is rejected and retained as a negative result; it will
never be scored. V2 applied the feature/readout scaling above in a new artifact namespace
and passed both
unscored anchors: free-energy gain is `0.04897/0.05323`, the learned-program fraction is
about `0.0040`, and row-shift gain is `-0.03695/-0.03647` (the null makes audit coding
worse). Every cell still source-selects width 1024, so the operation is non-degenerate
but the current catalogue does not identify an observer-capacity transition. A later
theory audit found that V2 omitted the paper temperature `1/lambda` from its residual
bits, so its ridge fit and free-energy objective were different objectives. V2 is now a
TRAIN-only heuristic record and will not be scored.

V3 makes those coefficients coincide: near zero, `C_spec` contributes
`||W||^2/(2 log(2))`, so combining it with `SSE/(2 lambda log(2))` recovers exactly the
same ridge penalty `lambda`. Unknown width-dependent MDL constants also make absolute
selection across widths unsafe. The scored primary compares aligned and row-shift
programs at each matched nonzero width, then averages over fixed widths, reservoir seeds,
and folds:

`M = -mean[(F_null,audit - F_aligned,audit) / L0_audit]`.

The minus sign makes higher worse. Any missing constant depending only on program shape
cancels within each matched comparison. The source-selected absolute free-energy curve
and selected widths remain diagnostics only. V3 has a fresh TRAIN-only protocol and
cache namespace. It passed both anchors and all 24 candidate reliability gates, then
scored Kendall `tau = 0.239` and granulated `tau = 0.229`. This is a modest positive
signal, stronger than the functional frontier but far below the best simple baseline.
The old zoo's TRAIN losses span `0.063`, above the declared `0.05` warning threshold, so
the document-disjoint equal-loss confirmation below is the cleaner test. `C_spec` remains
an MDL estimator rather than a reconstructible message.

![Day 5 ordinary and granulated Kendall correlations](figures/day5_scores.svg)

The exact score table, including every conditional hyperparameter-axis tau, is in
[`results/day5_scores.csv`](results/day5_scores.csv).

### Epiplexity extensions declared before fresh validation

**Replica-common program.** On the fresh document-disjoint zoo, fit one bounded-observer
program jointly to the two data replicas and compare it with the identical program class
after one teacher's vocabulary coordinates are frequency-matched and permuted. A margin
that survives different documents and initialization seeds estimates reproducible learned
structure; two independent programs and same-data pairs are diagnostics because unmatched
program counts or shared memorization can create automatic savings.

**Observer-capacity transition.** Preserve the full free-energy curve over reservoir
width and report where transferable residual reduction first repays program bits. The
integrated curve is primary-compatible, while a single selected width is not: the latter
can turn an arbitrary observer capacity into the claimed property of the model.

**Epiplexity-recovery distillation.** First decompose a teacher's contextual function into
bounded-observer program and residual, then vary student capacity and teaching bits and
measure the minimum budget that reproduces the program on unseen TRAIN contexts. This
asks whether a small deployable learner can recover reusable structure rather than paying
to imitate irreducible teacher residue. Matched row and vocabulary permutations, a frozen
student catalogue, and a full budget curve keep the result from becoming one favorable
student or endpoint.

**Epiplexity flow.** Repeat the cross-fitted code at successive model depths and for
canonical input edits, then bill the incremental program needed to predict the next
layer or response. A generalizing mechanism should produce reusable increments across
rows and replicas. Random rotations, row shifts, and equal-rate random features are
mandatory because an activation-basis effect is not evidence of semantic abstraction.

### Functional patch compiler

**Operation.** One public TRAIN-only `L4/d256/h4` receiver is initialized with seed
53001 and trained for one shuffled language-model epoch on every length-256 row outside
the two patch folds. For each direction, a rank-64 LoRA patch is fitted by full soft KL
on 96 source rows, while 32 held-out source rows choose among epochs
`{1,2,4,8,16,32,64}`, canonical SVD ranks `{1,2,4,8,16,32,64}`, and precisions
`{4,8,16}`. The opposite 128-row fold is audit-only. Every `nn.Linear` delta is decoded
from a deterministic byte stream; its one-byte rank/precision header, per-factor scales,
payload bytes, and separate three-bit epoch stop field are billed.

**Hypothesis and scalar.** Shared abstractions should make the candidate's difference
from a common receiver reusable across contexts. Contextual distortion is joint teacher--
receiver KL minus position-wise marginal KL, normalized by the unpatched receiver. The
source-calibration curve selects the executable payload at every exact bit budget and its
opposite-fold value is carried without an audit minimum. The exponential link mean is one
naive residual stream over the complete public TRAIN deployment horizon, so global patch
bytes are amortized over the operation they replace. Lower expected audit distortion is
better.

**Falsifiers and status.** A roll-17 target permutation is trained separately inside the
fit and calibration subsets, then audited against aligned targets. Decoded sign reversal,
a signed-permutation equal-byte codec control, the zero patch, two patch seeds, and both
fold directions test optimizer luck and patch-size confounds. Byte replay, live-versus-
decoded KL, decomposition, base-balance, nonzero-bandwidth mass, seed/fold stability, and
positive aligned-versus-null anchor margins are hard TRAIN-only gates. V1 ultimately
failed its frozen `1e-4` live-versus-decoded replay-KL gate on both anchors, reaching
`0.01515/0.01706`; its byte/factor execution error remained below `2e-6`, so this is
quantization drift rather than a broken serializer. Filtering inadmissible programs after
training is not a useful rescue: every aligned seed/fold would lose every nonzero frontier
point under the same threshold. V1 is therefore rejected, its failed artifact is retained,
and it is excluded from current and fresh-zoo scoring with validation still unopened.

A future V2 should train each rank/precision program in the decoded loop with exact fake
quantization or a straight-through estimator, keep the same `1e-4` per-program admission
threshold, and require a nonzero admissible aligned program in every anchor seed/fold before
candidate scoring. That changes the operation rather than weakening a failed gate, so it
belongs in a fresh artifact namespace.

### Predictive-state / KV handoff

**Operation.** A small receiver sees the raw prefix, then receives a billed codec plus a
per-prefix state message; the large teacher disappears and the receiver must reproduce
its future-token distributions. Codec cost is amortized explicitly, state messages are
charged per context, and distortion is future KL rather than activation MSE.

**Hypothesis and scalar.** If the candidate forms a compact predictive sufficient state,
one cross-fitted codec should transfer it across prefixes and future horizons. The score
is the bandwidth-outage integral over receiver tier and horizon, normalized by the
functional predictive information recovered above the raw-prefix/no-state baseline.

**Falsifiers and status.** Zero and random states, equal-rate random projections, and
state permutations within position/last-token bins must fail. Retraining after a random
rotation tests activation-gauge dependence; teacher-forced and rollout horizons expose
error accumulation. No teacher activation or codec weight is free. This operation is
proposed and has no result.

### Counterfactual response compiler

**Operation.** The decoder is explicitly conditioned on a cached base distribution
`q(x)`. It receives a billed program for the response to a canonical public input edit
`e`, reconstructing

`q_e = normalize(q(x) exp(delta_e(x)))`.

Edit description, compiler, and residual bits all count; rows and harder edit
compositions are cross-fitted.

**Hypothesis and scalar.** A coherent learned mechanism should have a reusable response
kernel, while memorized behavior requires row-specific deltas. Apply the v9 outage
functional to contextual effect distortion across compiler capacity and edit type.

**Falsifiers and status.** Shuffle response deltas within edit type, span length, and
position while preserving output marginals. No-op edits, edit/inverse composition, and
two-edit additivity test whether the compiled object is truly a response law. This branch
is proposed and has no result.

### Active curriculum

**Operation.** A synchronized decoder actively selects the next public TRAIN query from
its current uncertainty; the encoder returns a billed teacher sample and both update.
Any non-public query index or selector state is part of the message.

**Hypothesis and scalar.** A function built from reusable concepts should have a smaller
active teaching dimension than one requiring broad memorization. Score the resulting
capacity--communication surface with the v9 outage functional, and report teacher calls
as a separate resource.

**Falsifiers and status.** Compare with bit- and call-matched random, uncertainty-only,
and cyclic-shift curricula. Query selection is learned only inside the source fold and
cannot inspect audit distortion. This is proposed; no curriculum has been run.

### Universal broadcast and successive refinement

**Operation.** One identical progressive hard-sample stream is decoded by every receiver
tier. A fixed marginal REC proposal is executable but non-adaptive; an adaptive version
needs a small public broadcast-coder state that every receiver can simulate. Separate
tier-specific messages are only a bespoke lower-bound diagnostic.

**Hypothesis and scalar.** Reusable abstractions should admit useful prefixes across
heterogeneous capacities. Report the outage score of the common stream and its rate
regret relative to the strongest required bespoke tier, rather than hiding a failed tier
through post-hoc selection.

**Falsifiers and status.** Stream hashes must be identical across receivers, every prefix
is billed once, and the position-preserving row-shift stream is the matched null. A weak
tier dominating the result or a non-refinable curve is a finding. This is proposed as a
diagnostic, with no result.

### Replica-common code on a fresh zoo

**Operation.** Two teachers trained on genuinely disjoint documents are asked to share
one bounded-observer program. A shared random reservoir is whitened on the union of their
disjoint E folds; its target scale is frozen from four excluded pilots. For source fold
statistics `G_i`, `B_i = Z_i'Y_i/n`, and target energy `s_i`, the paper-coordinate joint
readout at fixed width `m` is

`W = (G_1 + G_2 + lambda*m/n I)^-1 (B_1 + B_2)`.

The unchanged readout is audited on the opposite TRAIN fold. Its free energy is the sum
of the Zhang--Levin spectral program price

`C_spec = 0.5 log2 det(I + eta*m*W W')`

and both audit residuals priced by `n/(2 lambda log(2))`. The matched null applies one
pilot-frozen, frequency-blocked vocabulary derangement to model 2 in both source and
audit statistics; forward and inverse permutations are averaged. The primary is

`mean[(F_null - F_true) / L0]`

uniformly over fixed nonzero widths, two reservoir seeds, and both fold directions.
True and null programs have exactly the same shape, so unknown width-only code constants
cancel. Comparing one joint code with two separate codes is retained only as a diagnostic:
different program counts introduce unmatched constants and an automatic log-determinant
sharing benefit even when output semantics are unrelated.

The confirmatory grid crosses 16 endpoint hyperparameter cells with two document-
disjoint data replicas and two initialization replicas, for 64 scored models. This 2x2
cross is necessary: two models per cell would confound training-sample identity with
optimizer randomness. The two diagonal independent pairs are averaged for the declared
primary; same-data/different-initialization and different-data/same-initialization pairs
remain diagnostics. Four additional models from one middle pilot cell freeze the codec
and null before the 64-model fleet.

**Hypothesis and scalar.** Reproducible predictive structure should fit the same program
across independent data replicas, while sample-specific structure should not survive the
semantic null. Larger true-versus-null free-energy savings predict better generalization,
so the repository-facing score negates this value to preserve its higher-is-worse
convention. The two diagonal pairs `(d0,s0)-(d1,s1)` and `(d0,s1)-(d1,s0)` are averaged
within each hyperparameter cell; Kendall is computed over 16 cells against each cell's
four-model mean held-out loss, never over 64 duplicated pair values.

**Falsifiers and status.** Same-data seed pairs are invalid: shared memorization can look
like abstraction. Whole FineWeb documents, including exact duplicate groups, are assigned
to only one training replica; a new later stream segment supplies sealed validation because
the original validation set has already been used adaptively. Every run must bracket TRAIN
CE 3.0, then interpolate the final optimizer-step segment until absolute error is at most
`2e-4`; the 64-model spread must be at most `4e-4`. A TRAIN-only lock checks data hashes,
complete 16x2x2 coverage, code replay and accounting, diagonal/reservoir/fold reliability,
and the pilot-frozen frequency-matched semantic null before the one-shot scorer may open
sealed validation.
Same-data/different-initialization and different-data/same-initialization pairings remain
named diagnostics. A TRAIN-fleet receipt alone never authorizes unsealing; the later
measure lock must also prove complete pilot and fleet caches. This is a frozen
confirmatory design, not a current-zoo result.

Before the 64-model fleet, the excluded L18 pilot must beat its matched semantic null by
at least `0.005`, keep absolute reservoir and fold deltas at
most `0.20`, and pass the paper-coordinate statistic-replay and code-accounting gates. These
thresholds are fixed before pilot outputs exist; a failed pilot rejects the paired
measure rather than relaxing a gate.

### Leave-shard / unlearning patch frontier

**Operation.** Starting from the full-data teacher, transmit the minimum executable
patch that reproduces a model freshly retrained without a declared TRAIN shard. Vary
both removed-shard size and patch capacity. The leave-shard checkpoint is an encoder-only
oracle: its weights and logits are never free to the receiver, which gets only the billed
patch decoder, messages, and residual under one fixed protocol.

**Hypothesis and scalar.** Stable, generalizing solutions should require a smaller
functional change when a small shard is removed. Apply the bandwidth-outage functional
at each shard size, then integrate against a preregistered shard-size prior.

**Falsifiers and status.** Exact fresh retraining is the target. Unrelated-shard,
bit-matched random, sign-reversed, and row-shifted patches test size and optimizer
confounds. This is a frontier extension of the Day 1 deletion operation, not a Day 5
result.

## Interpretation boundary

These are observer- and operation-relative measures. A low codelength can mean that the
declared receiver extracts a reusable mechanism; it is not automatically a PAC-Bayes
bound, universal semantic complexity, or evidence of a canonical feature basis. The
fold marginals, decoder family, capacity prior, bandwidth prior, codec, and intervention
language are part of each claim and must be frozen before the zoo. Relevant theory,
negative controls, and the distinction between adopted and rejected statistics are
tracked in [papers.md](papers.md).
