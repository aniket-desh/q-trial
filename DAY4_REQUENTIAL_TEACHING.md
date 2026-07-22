# Day 4: Conditional requential teaching code

## Question

How many teacher-specific bits are required to reconstruct a smaller learner that
matches a trained model on unseen TRAIN contexts? This turns Day 1's distillation idea
into an explicit rate--distortion operation: the receiver must reproduce every student
update from billed messages rather than receiving the teacher's soft logits for free.

## Frozen code

The decoder, public TRAIN prompts, optimizer, and seeds are shared side information. A
fixed 4-layer, width-256 student is taught with hard samples from the teacher. Before
each update, the teacher distribution `Q` is encoded relative to the synchronized
student distribution `P`. For a four-row message, let

`mu = sum KL(Q || P) / log(2)` bits.

Following Qiu et al., the conservative expected prefix-code upper bound is

`mu + 2 log2(1 + mu) + 5.21`.

The receiver decodes the hard labels and performs the same deterministic update; soft
teacher probabilities enter only the encoder-side codelength and the held-out distortion
audit. An Elias-delta stop code bills the first epoch reaching a fixed remaining-KL ratio.

Two disjoint sets of 64 public TRAIN rows are swapped as teaching and audit sets. Two
public decoder seeds give four primary paths. A cyclic row-shift null preserves position
and broad token statistics while breaking context-label alignment; unlike a post-hoc
shuffle, its shifted teacher distribution is itself REC-encoded.

The remaining-KL target was chosen once from `(0.50, 0.60, 0.70, 0.80)`, hardest first,
using only two unscored anchor models. Every aligned path had to reach the target by 32
epochs, and aligned recovery at its mean bit budget had to beat the matched-bit shifted
null by at least `0.10`. Failure stopped the experiment before any zoo checkpoint or
validation result was opened.

## Anchor result

No target passed the frozen gates.

| Anchor | Remaining KL | Mean aligned bits | Aligned recovery | Null recovery | Margin |
|---|---:|---:|---:|---:|---:|
| L16 | 0.50 | unreachable | -- | -- | -- |
| L16 | 0.60 | 685,289 | 0.404 | 0.397 | 0.006 |
| L16 | 0.70 | 400,049 | 0.358 | 0.319 | 0.039 |
| L16 | 0.80 | 289,305 | 0.283 | 0.214 | 0.070 |
| L20 | 0.50 | unreachable | -- | -- | -- |
| L20 | 0.60 | 502,438 | 0.414 | 0.395 | 0.019 |
| L20 | 0.70 | 347,181 | 0.336 | 0.297 | 0.039 |
| L20 | 0.80 | 293,042 | 0.297 | 0.224 | 0.073 |

The code itself learned efficiently, but context-shifted labels recovered nearly as much
held-out teacher KL at matched cost. Most early distillation progress therefore came from
broad token-distribution structure rather than transmission of the teacher's contextual
predictive function. Relaxing the `0.10` margin would convert that confound into the
proposed score, so the 24-model fleet was not run and no Kendall correlation exists.

## Scope

This is a reconstructible expected codelength bound, not a literal run of the potentially
expensive REC encoder. It is conditional on shared TRAIN prompts and relative to one
declared learner, so it is neither universal Kolmogorov complexity nor a standalone
generalization bound. The failed anchor gate specifically rejects this implementation's
contextual teaching interpretation; it does not reject requential coding as a model
compression method.
