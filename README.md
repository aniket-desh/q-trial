# Predicting Generalization

Classically, generalization is tied to training loss plus a "complexity" term. To
generalize maximally you minimize both. So given the same training loss, what
measures/properties of neural nets correlate with generalization, as in
[Fantastic Generalization Measures](https://arxiv.org/abs/1912.02178)? It doesn't have to
be a measure of complexity itself, just anything that's highly correlated with
generalization. Coming up with such measures of generalization will help us understand
how generalization mechanically works.

**You have one week.**

## The task

1. **Train ~20 models.** Vary hyperparameters to get many models: model size, batch size,
   learning rate, weight decay.
2. **Fix the training loss.** Get every model to the same training loss. The trainer does
   this for you: it stops when the loss over the full training set crosses
   `--target-train-loss` (default 3.0). If training losses differ much between models,
   that alone causes a generalization difference, trivially.

   > **TODO:** the stopping rule currently gates on a running (EMA) training loss rather
   > than the absolute one. When the running loss gets close to the target, it should
   > instead evaluate frequently on a larger subset of the training set (not necessarily
   > all of it) to get a more reliable number to stop on.
3. **No peeking.** Your predictor cannot touch the validation set. Validation loss exists
   only to score how well your predictor ranked the models.
4. **Maximize correlation** between your measure and generalization across the models,
   using both correlations from the paper: Kendall's rank correlation, and the granulated
   version that computes it per hyperparameter axis and averages, which filters out
   measures that only track a single hyperparameter.

### A few ideas

Fantastic Generalization Measures introduces a lot of measures, most of which are only
weakly correlated with generalization. Simple metrics like parameter count don't work. The
measures probably have to involve serious computation, like traditional compression /
coarse-graining ([The Complexity Dynamics of Grokking](https://arxiv.org/abs/2412.09810)).
Another speculative idea: how easily you can distill your model into a student.

Come up with unique, new, interesting ways to measure generalization. Don't come up with a
lot of hacky measures the way autoresearch would. Come up with a few creative and
principled ones.

### How we judge

- **Interestingness of ideas.** Forget the one-week constraint for a moment. If you had a
  lot more time, what would you work on?
- **What you get working quickly.** Now if you had just one week, what can you get to work?

### Deliverables

- **Code.** Keep it minimal. No need for polishing.
- **Short writeup** of what worked, what didn't, and what you would do with more time.

## Setup

Needs a CUDA GPU. Flash Attention 3 is used on H100s, with an automatic SDPA fallback
elsewhere.

```bash
pip install -r requirements.txt
python prepare_data.py     # streams FineWeb -> data/, ~70MB, a few minutes
```

That writes 30M training tokens and 5M validation tokens, GPT-2 tokenized, into `data/`.
The two splits come from disjoint documents. Hashes are checked on write, so you should
get byte-identical files.

## Training the zoo

`zoo.py` holds an example grid — a full factorial over four axes (size, learning rate,
batch size, weight decay), 24 configs. Change it however you want; `./sweep.sh` runs
whatever is in there across your GPUs.

Each config lands in `runs/<id>/`:

- `model.pt` — weights, config, hyperparameters, and the training loss it stopped at.
  Deliberately contains **no validation loss**: this is the file your measures read.
- `result.json` — the same, plus validation loss, for scoring only.

One thing worth keeping if you redesign the grid: the granulated Kendall coefficient
correlates *within* slices where only one hyperparameter varies, so a complete grid (and
configs that all actually reach the target loss) matters.

## Writing a measure

Add it to `measures.py`. A measure takes the loaded checkpoint and returns one number,
where **higher means worse generalization**:

```python
def my_measure(ckpt):
    ...
    return float(...)

MEASURES = {..., "my_measure": my_measure}
```

`load_model(ckpt)` rebuilds a runnable model and `train_batches()` gives you a loader over
the training set if your measure needs data to run on. There is deliberately no validation
equivalent.

The two measures already in the file (`n_params`, `weight_norm`) are the trivial baselines
from the paper. They are there to show the shape of the thing and are expected to be poor.

## Scoring

```bash
python run_measures.py     # TRAIN-only, cached and resumable
python score.py
```

Computes every measure over the zoo and prints Kendall's tau and the granulated version,
plus the per-axis breakdown. Positive means the measure ranks generalization correctly.
Runs that missed the target training loss are excluded, and the spread of training losses
is reported — if it is wide, part of any correlation is just "trained further".

## Files

| file | what |
|---|---|
| `prepare_data.py` | Streams and tokenizes FineWeb into `data/` |
| `train.py` | Trains one model, stops at the target training loss |
| `train_common.py` | Model, MuonAdamW optimizer, data loading, evaluation |
| `zoo.py` | The hyperparameter grid |
| `sweep.sh` | Runs the grid across your GPUs |
| `measures.py` | **Your work goes here** |
| `run_measures.py` | Computes versioned TRAIN-only measure caches |
| `score.py` | Kendall + granulated Kendall |
| `paths.py` | Where the data lives |
| `plot_results.py` | Rebuilds the writeup tables and figures from scored caches |
| `DAY1_FUNCTIONAL_REFACTORING.md` | Functional-refactoring experiments and results |
| `DAY2_SEMANTIC_INTERFACES.md` | Cross-scale semantic-interface experiment and results |
| `DAY3_CAUSAL_EDIT_TRANSFER.md` | Frozen causal semantic-edit transfer protocol |
| `DAY4_REQUENTIAL_TEACHING.md` | Reconstructible teaching-code experiment and anchor falsifier |
