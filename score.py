"""Score every measure in measures.py against the zoo's validation loss.

Reports both correlations from Fantastic Generalization Measures:
  tau         Kendall's rank correlation over all runs.
  granulated  For each hyperparameter axis, the rank correlation within slices where
              only that axis varies, averaged over slices, then over axes. This is the
              stricter number: a measure that only tracks one hyperparameter scores well
              on tau and badly here.

Positive means the measure ranks generalization correctly (higher measure -> higher val
loss). Runs that never hit the target training loss are excluded, since comparing them
would confound generalization with how far they trained.

    python score.py
    python score.py --runs runs --tolerance 0.05
"""
import argparse, glob, json, math, os
from collections import defaultdict

import torch

from measures import MEASURES

# The size axis moves n_layer, n_embd and n_head together, so n_layer stands in for it.
AXES = ["n_layer", "lr", "total_batch_size", "weight_decay"]


def kendall_tau(a, b):
    """Kendall's tau-b between two equal-length sequences."""
    concordant = discordant = tied_a = tied_b = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                tied_a += 1
            elif db == 0:
                tied_b += 1
            elif da * db > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + tied_a) * (concordant + discordant + tied_b))
    return (concordant - discordant) / denom if denom > 0 else 0.0


def granulated_tau(runs, measure, val_loss):
    """Per-axis mean tau, and their average. See Jiang et al. 2020, section 4."""
    per_axis = {}
    for axis in AXES:
        groups = defaultdict(list)
        for i, run in enumerate(runs):
            key = tuple(run["hparams"][other] for other in AXES if other != axis)
            groups[key].append(i)
        taus = [kendall_tau([measure[i] for i in g], [val_loss[i] for i in g])
                for g in groups.values() if len(g) > 1]
        per_axis[axis] = sum(taus) / len(taus) if taus else float("nan")
    finite = [t for t in per_axis.values() if not math.isnan(t)]
    return per_axis, (sum(finite) / len(finite) if finite else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="Directory of run subdirectories")
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="Warn if training losses spread wider than this.")
    args = ap.parse_args()

    runs = []
    for path in sorted(glob.glob(os.path.join(args.runs, "*", "result.json"))):
        run = json.load(open(path))
        run["dir"] = os.path.dirname(path)
        run["id"] = os.path.basename(run["dir"])
        if not run.get("reached_target", False):
            print(f"excluding {run['id']}: never reached the target training loss "
                  f"(stopped at {run['train_loss']:.3f})")
            continue
        runs.append(run)

    if len(runs) < 2:
        raise SystemExit(f"found {len(runs)} usable runs in {args.runs}/ — run ./sweep.sh first")

    train_losses = [r["train_loss"] for r in runs]
    spread = max(train_losses) - min(train_losses)
    print(f"\n{len(runs)} runs | train loss {min(train_losses):.3f}-{max(train_losses):.3f} "
          f"(spread {spread:.3f}) | val loss {min(r['val_loss'] for r in runs):.3f}-"
          f"{max(r['val_loss'] for r in runs):.3f}")
    if spread > args.tolerance:
        print(f"WARNING: training losses differ by {spread:.3f} > {args.tolerance}. Some of the "
              f"val-loss ranking is just 'trained further', not generalization.")

    val_loss = [r["val_loss"] for r in runs]
    values = {name: [] for name in MEASURES}
    for run in runs:
        ckpt = torch.load(os.path.join(run["dir"], "model.pt"), weights_only=False)
        for name, fn in MEASURES.items():
            values[name].append(float(fn(ckpt)))
        del ckpt

    print(f"\n{'measure':<24} {'tau':>8} {'granulated':>11}   " +
          "  ".join(f"{a:>9}" for a in AXES))
    print("-" * (24 + 8 + 11 + 4 + 11 * len(AXES)))
    saw_nan = False
    for name in MEASURES:
        tau = kendall_tau(values[name], val_loss)
        per_axis, granulated = granulated_tau(runs, values[name], val_loss)
        saw_nan |= any(math.isnan(t) for t in per_axis.values())
        print(f"{name:<24} {tau:>8.3f} {granulated:>11.3f}   " +
              "  ".join(f"{per_axis[a]:>9.3f}" for a in AXES))

    if saw_nan:
        print("\nnan on an axis means no slice held the other three fixed while varying that "
              "one,\nso there was nothing to correlate. Expected if you scored a subset of the "
              "grid.")


if __name__ == "__main__":
    main()
