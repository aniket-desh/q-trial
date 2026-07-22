# Day 2: Causal semantic interfaces across scale

## Question

Does a model generalize better when its midpoint representation can be cheaply exposed through a semantic feature interface learned independently across model size and training seed?

An SAE latent is not treated as a true or canonical concept. SAE width, seed, feature splitting, absorption, and multidimensional features make atom counts and one-to-one matches ill-defined. Here a feature is operational: one coordinate of a fixed sparse code that is shared by independently trained L16 and L20 models and whose decoded reconstruction remains causally useful when inserted into either model.

## Frozen reference

Four unscored TRAIN-only anchors are trained at `lr=0.2`, batch size `65536`, weight decay `0.2`:

- reference A: L16 seed 31415 and L20 seed 27182;
- reference B: L16 seed 27182 and L20 seed 31415.

At block outputs 8/10, each reference gets a width-4096, TopK-32 universal crosscoder with separate encoders and decoders. It minimizes equal-weight self and cross normalized reconstruction error plus `0.1` normalized latent agreement. Training uses 262,144 fixed TRAIN tokens, Adam at `1e-3`, token batches of 4096, and 4000 steps.

For a context, the target interface is the concatenation of the average L16 reconstruction decoded from both codes and the average L20 reconstruction decoded from both codes. Scoring decoded reconstructions rather than latent identities makes the target invariant to latent permutation, rescaling, and equivalent split/duplicate features.

## Measure

On disjoint TRAIN contexts, token-center the candidate midpoint activations and reference interface within the 32 most frequent token identities that pass fixed coverage requirements. Each token contributes 64 adapter-fit contexts and four row-disjoint causal-audit contexts. Fit deterministic reduced-rank regression from the candidate activation to the decoded interface at ranks

`1, 2, 4, 8, 16, 32, 64, 128, 256`.

For residual width `d`, rank `r` has `r(d + 2304 - r)` effective degrees of freedom. Token-conditional centering is declared free side information, so this is a rank-complexity frontier rather than a claim about the total transmitted bit count. Interpolate each causal curve onto common power-of-two effective-parameter budgets so L16 and L20 receive the same observer capacity.

For each reference anchor, patch its midpoint with the true interface reconstruction, the token-conditional mean reconstruction, or the candidate prediction. If their output distributions are `q*`, `q0`, and `q(M,P)`, define

`deficit(M, P) = KL(q* || q(M,P)) / KL(q* || q0)`.

`semantic_interface_deficit` is the mean area under this deficit curve over log parameter budget and references A/B. Higher is worse: more of the independently shared causal interface remains inaccessible at every adapter budget.

This is a real refactoring task: port one interpretability/steering interface to a new checkpoint with a small adapter. It also gives a rigorous role to Kendall: every checkpoint is compared with the same external instruments, the scalar is continuous, and changing one zoo hyperparameter does not silently change its comparison partner.

## Gates and nulls

- Identity-hook KL must be below `1e-6`.
- The shared reconstruction must close at least 70% of the output-KL gap between a token-mean patch and the native anchor in both sizes.
- A code produced by either anchor alone must close at least 50% of that gap.
- Correctly aligned contexts must beat token-shuffled reference codes by at least 2x causal distortion.
- The largest adapter budget must recover at least 20% of the null causal gap.
- Reconstruction error must improve monotonically with rank; a causal deficit increase greater than `0.05` between adjacent ranks rejects the run rather than being smoothed away.
- Reference A/B candidate rankings must have TRAIN-only Kendall agreement of at least 0.5 before averaging.

Two diagnostics are retained: the signed A-minus-B reference score (whose absolute value is disagreement and whose sign recovers both rankings), and the same frontier for raw dense anchor residuals. If dense and sparse frontiers agree, the result is ordinary representation stitching rather than evidence specific to sparse semantic structure.

## Evaluation status

All protocol choices above are frozen before computing this measure or running another validation score. Day 1 validation aggregates have already been observed, so the original zoo result is exploratory even under this one-shot protocol. A new-seed zoo is the confirmatory test.

## Results

Both references passed every frozen causal gate. The shared sparse reconstruction closed
83.4--85.6% of the output-KL gap from a token-conditional mean patch, either anchor's code
alone closed 76.9--87.5%, and aligned codes beat the within-token shuffled null by
12.36--14.48x. Identity-hook KL was zero. All 24 candidate models passed the adapter
recovery and monotonicity gates, so the negative result is not an under-capacity or
failed-instrument result.

| Measure | Kendall tau | Granulated | Size | LR | Batch | WD |
|---|---:|---:|---:|---:|---:|---:|
| Parameter count | 0.110 | 0.125 | 0.500 | 0.000 | 0.000 | 0.000 |
| Weight norm | **0.754** | **0.562** | 0.500 | 0.250 | 0.500 | 1.000 |
| Distillation gap | 0.232 | 0.292 | 0.333 | 0.167 | 0.667 | 0.000 |
| Causal codec | -0.196 | 0.146 | 0.500 | 0.083 | 0.333 | -0.333 |
| Semantic interface deficit | 0.000 | -0.042 | 0.500 | -0.167 | -0.500 | 0.000 |
| Reference A-B delta | -0.072 | 0.021 | 0.167 | 0.083 | -0.167 | 0.000 |
| Dense interface deficit | 0.072 | 0.021 | 0.500 | -0.083 | -0.500 | 0.167 |

![Day 2 semantic-interface result and dense-control comparison](figures/day2_semantic.svg)

The semantic-interface measure does not rank validation loss: overall tau is exactly zero
and granulated tau is slightly negative. Against `validation CE - training CE`, the
corresponding values are 0.080 and 0.021, so residual stopping-loss variation does not
change the conclusion. The zero overall score hides inconsistent axis behavior: size is
weakly aligned at 0.500, while batch size reverses at -0.500.

Reference A/B candidate rankings agree at tau 0.652, above the frozen 0.5 gate, but
neither reference independently predicts validation loss (both tau 0.014). Sparse and
dense interface deficits agree much more strongly with each other at tau 0.783. The
post-hoc sparse-minus-dense diagnostic also has no validation signal (tau -0.109,
granulated 0.021). The experiment therefore measures a stable form of generic
representation stitching, but that property is not a generalization predictor here.

This is a negative result for one midpoint, one width-4096 TopK-32 interface, and a linear
reduced-rank adapter. The 24-model zoo has one training seed, and its two-level
granulated slices are discrete. The causal audit contains 128 fixed points, so reference
agreement tests anchor sensitivity rather than context-sampling variance. This result
does not establish that semantic organization broadly is unrelated to generalization.
