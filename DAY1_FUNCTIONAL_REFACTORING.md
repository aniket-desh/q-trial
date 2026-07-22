# Day 1: Generalization as functional refactorability

The motivating question was whether generalization is visible through a real operation
on a trained model. A model that learned reusable predictive structure should transfer
that behavior to a small student or preserve it through a narrow internal channel more
readily than a model whose computation is training-specific.

## Protocol

I trained the supplied complete 24-model factorial zoo over size, learning rate, batch
size, and weight decay. Every metric was frozen and computed from `model.pt` and TRAIN
data before validation was read. `run_measures.py` writes atomic per-checkpoint caches in
fresh processes; `score.py` only accepts complete versioned caches and cannot import or
execute the measure code.

The models stopped between training CE 2.937 and 3.000, a spread of 0.063. This is just
over the README's 0.05 warning threshold, so I also report a post-reveal diagnostic
against the explicit gap `validation CE - training CE`. Training and validation CE had
only Kendall tau 0.130, and the main conclusion below survives the gap diagnostic.

## Measures

### Cross-fitted distillation gap

`distill_xgap` trains the same 2-layer, width-128 student on exact teacher distributions
from 64 TRAIN rows at context length 256. It tracks normalized teacher-student KL on the
teaching rows and 64 disjoint TRAIN audit rows for eight epochs, swaps the two shards,
and returns the area between audit and teaching curves. Higher means the teacher can be
imitated locally but that behavior transfers poorly. A minimum 10% teaching-KL reduction
rejects an under-capacity student rather than treating an unlearnable teacher as ideal.

This is a model refactoring test, but it is not an executable codelength: the soft targets
are not billed, and the result depends on the declared student and optimizer. The rows
are sequence-disjoint rather than document-disjoint because preprocessing discarded
FineWeb document IDs.

### Causal activation codec

`causal_codec` fits a rank-63 PCA code at a structurally matched midpoint block using 64
TRAIN sequences. Four-bit coefficients plus an FP16 mean, basis, and scale decoder cost
about 252 bits/token when amortized over the 30M-token TRAIN deployment. The reconstructed
activation is inserted into the running model, and the measure is downstream
`KL(original || codec)` on 64 disjoint TRAIN sequences. Higher means more predictive
behavior is destroyed by the same channel.

This is the causal distortion of one fixed linear codec, not the optimal representation
rate-distortion function and not evidence that PCA directions are semantic features.

## Results

Positive means higher measure predicts worse validation loss. Granulated tau is the
primary statistic because it averages conditional rankings along each hyperparameter
axis.

| Measure | Kendall tau | Granulated | Size | LR | Batch | WD | Mean runtime/model |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parameter count | 0.110 | 0.125 | 0.500 | 0.000 | 0.000 | 0.000 | <0.1 s |
| Weight norm | **0.754** | **0.562** | 0.500 | 0.250 | 0.500 | **1.000** | 5.3 s |
| Distillation gap | 0.232 | 0.292 | 0.333 | 0.167 | **0.667** | 0.000 | 33.9 s |
| Causal codec | -0.196 | 0.146 | 0.500 | 0.083 | 0.333 | -0.333 | 30.3 s |

![Ordinary and granulated Kendall correlations for Day 1](figures/day1_scores.svg)

The stopping-loss diagnostic separates correlation with validation loss from correlation
with the explicit gap. It was computed after validation was revealed and is therefore a
confound check, not a held-out result.

| Measure | Tau with train CE | Tau with validation CE | Validation granulated | Tau with gap | Gap granulated |
|---|---:|---:|---:|---:|---:|
| Parameter count | -0.401 | 0.110 | 0.125 | 0.221 | 0.208 |
| Weight norm | 0.130 | **0.754** | **0.562** | **0.732** | **0.625** |
| Distillation gap | 0.159 | 0.232 | 0.292 | 0.152 | 0.271 |
| Causal codec | 0.109 | -0.196 | 0.146 | -0.246 | 0.125 |

![Conditional Kendall correlations by hyperparameter axis](figures/day1_axes.svg)

There were no metric failures. Weight norm is the only measure robust to replacing
validation loss with the explicit generalization gap: ordinary tau changes from 0.754 to
0.732 and granulated tau from 0.562 to 0.625. Its correlation with training loss alone is
only 0.130, so the result is not explained by ranking how far models trained.

Weight norm is the clear winner in this zoo. Its perfect conditional weight-decay ranking
suggests that it is exposing the geometry induced by this optimizer and regularization
recipe rather than acting as a universal capacity measure, but the gap diagnostic shows
that its result is not an artifact of the 0.063 training-loss spread.

The distillation gap has real but modest signal, concentrated on batch size and absent on
weight decay. It is worth expanding into a student-capacity and teaching-budget surface,
but this single observer is not competitive with weight norm. The causal PCA codec fails:
one midpoint and one rate do not rank generalization consistently, and its negative WD
axis is direct evidence against using this codec as the proposed predictor.

## What I would do next

1. **Predictive-state cache replacement.** Replace a prompt history or KV cache with the
   shortest finite message that preserves its future-token distribution within fixed KL.
   Count codebook and assignment bits. This operationalizes causal states rather than
   compressing an arbitrary residual-stream coordinate system.

2. **Counterfactual deletion information.** Train exact leave-shard-out replicas and
   measure how much their audit predictions reveal which TRAIN shard was removed. High
   conditional JS/CMI would expose algorithmic instability and retained sample identity.

3. **Fleet conditional transplant code.** Replace a target block with a block from an
   independently trained reference model, then count alignment, adapter, and residual
   patch bits needed to restore the target function. Normalize by the standalone block
   code, and use direct activation matching plus end-to-end KL so a powerful stitch cannot
   manufacture similarity.

The full paper ledger and the role each source played are in [papers.md](papers.md).

## Limitations

This is one data distribution, one architecture family, one training seed, and 24 models.
Both new measures use fixed small TRAIN subsets and introduce an observer class of their
own. The granulated slices are correspondingly noisy. These are empirical predictors and
mechanistic probes, not bounds; the strongest result is specifically that weight geometry
beats these two functional refactorings under the supplied training recipe.
