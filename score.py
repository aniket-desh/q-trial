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

from measures import (
    FRT_DRIFT_MAX, FRT_NULL_ROLLS, FRT_PROTOCOL_PATH, FRT_TRACE_KL_MAX,
    MEASURE_CACHE_FILENAME, MEASURE_ERROR_FILENAME,
    MEASURE_VERSION, RCT_ANCHORS, RCT_LEAKAGE_MAX, RCT_PACKET_KL_MAX,
    SP3_PROTOCOL_PATH, SP_ALIGNED_GAIN_MIN, SP_FOLD_DELTA_MAX,
    SP_SEED_DELTA_MAX, SP_STAT_ERROR_MAX, SP_TARGET_ENERGY_MIN, _file_id,
    _fr_protocol, _sp3_protocol,
)

LEGACY_VERSIONS = (2, 3, 4, 5, 6)
HISTORICAL_NAMES = ["n_params", "weight_norm", "distill_xgap", "causal_codec",
                    "semantic_interface_deficit", "semantic_reference_delta",
                    "dense_interface_deficit"]
FRONTIER_NEEDED = [
    "frontier_distortion", "frontier_seed_delta", "frontier_fold_delta",
    "frontier_null_margin", "frontier_tail_ratio",
    "frontier_unavailable_fraction", "frontier_packet_kl",
    "frontier_trace_kl", "frontier_marginal_leakage",
    "frontier_source_marginal_drift", "frontier_packet_bits",
    "frontier_tier_2x128", "frontier_tier_4x256",
    "frontier_tier_8x512", "frontier_tier_12x768"]
SPECTRAL_NEEDED = [
    "spectral_v3_matched_margin", "spectral_v3_seed_delta",
    "spectral_v3_fold_delta", "spectral_v3_source_selected_ratio",
    "spectral_v3_epiplexity_ratio", "spectral_v3_residual_ratio",
    "spectral_v3_null_gain", "spectral_v3_dark_room_energy",
    "spectral_v3_stat_mse_error", "spectral_v3_packet_bits",
    "spectral_v3_width_64", "spectral_v3_width_128",
    "spectral_v3_width_256", "spectral_v3_width_512",
    "spectral_v3_width_1024"]
CURRENT_SCORE_NAMES = [
    "frontier_distortion", "frontier_tail_ratio",
    "frontier_tier_2x128", "frontier_tier_4x256",
    "frontier_tier_8x512", "frontier_tier_12x768",
    "spectral_v3_matched_margin"]
MEASURE_NAMES = HISTORICAL_NAMES + CURRENT_SCORE_NAMES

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


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def _require(condition, message):
    if not condition:
        raise SystemExit(f"{message}; validation remains unopened")


def _median(values):
    values = sorted(values)
    return (values[len(values) // 2 - 1] + values[len(values) // 2]) / 2


def _split_tau(rows, mean_name, delta_name):
    mean = [row[mean_name] for row in rows]
    delta = [row[delta_name] for row in rows]
    return kendall_tau([x + d / 2 for x, d in zip(mean, delta)],
                       [x - d / 2 for x, d in zip(mean, delta)])


def _anchor_gates(frontier, spectral):
    roll = frontier.get("strongest_roll")
    fs = [item.get("summaries", {}).get(roll, {})
          for item in frontier.get("diagnostics", [])]
    _require(roll in FRT_NULL_ROLLS and len(fs) == len(RCT_ANCHORS)
             and all(_finite(s.get("null_margin")) and s["null_margin"] > 0 for s in fs),
             "frontier anchor gate failed")
    ss = [item.get("summary", {}) for item in spectral.get("diagnostics", [])]
    _require(_finite(spectral.get("uY")) and spectral["uY"] > 0
             and len(ss) == len(RCT_ANCHORS)
             and all(_finite(s.get("matched_gain"))
                     and s["matched_gain"] >= SP_ALIGNED_GAIN_MIN
                     and abs(s.get("spectral_v3_seed_delta", math.inf)) <= SP_SEED_DELTA_MAX
                     and abs(s.get("spectral_v3_fold_delta", math.inf)) <= SP_FOLD_DELTA_MAX
                     and s.get("spectral_v3_stat_mse_error", math.inf) <= SP_STAT_ERROR_MAX
                     for s in ss), "spectral anchor gate failed")


def check_reliability(runs_dir):
    """Run every current TRAIN-only gate before this process opens result.json."""
    try:
        frontier, spectral = _fr_protocol(), _sp3_protocol()
    except RuntimeError as exc:
        raise SystemExit(f"{exc}; validation remains unopened") from exc
    _anchor_gates(frontier, spectral)
    _require(spectral["runtime"] == frontier["runtime"],
             "frontier/spectral runtime mismatch")
    context = {
        "contextual_frontier_protocol_v9": _file_id(FRT_PROTOCOL_PATH),
        "spectral_epiplexity_protocol_v3": _file_id(SP3_PROTOCOL_PATH),
    }
    model_dirs = {os.path.dirname(path) for path in
                  glob.glob(os.path.join(runs_dir, "*", "model.pt"))}
    _require(len(model_dirs) == 24, f"expected 24 model checkpoints, found {len(model_dirs)}")
    cache_paths = sorted(glob.glob(os.path.join(runs_dir, "*", MEASURE_CACHE_FILENAME)))
    _require(len(cache_paths) == 24, f"expected 24 current caches, found {len(cache_paths)}")
    caches = {}
    for path in cache_paths:
        run_dir = os.path.dirname(path)
        model = _file_id(os.path.join(run_dir, "model.pt"))
        cache = json.load(open(path))
        _require(cache.get("version") == MEASURE_VERSION and cache.get("model") == model
                 and cache.get("context") == context, f"stale current cache {path}")
        values = cache.get("values", {})
        needed = FRONTIER_NEEDED + SPECTRAL_NEEDED
        _require(all(name in values and _finite(values[name]) for name in needed),
                 f"missing or non-finite current values in {path}")
        values = {name: float(values[name]) for name in needed}
        _require(values["frontier_distortion"] >= 0
                 and values["frontier_tail_ratio"] >= 0
                 and all(values[name] >= 0 for name in FRONTIER_NEEDED[-4:])
                 and 0 <= values["frontier_unavailable_fraction"] <= 1
                 and 0 <= values["frontier_packet_kl"] <= RCT_PACKET_KL_MAX
                 and 0 <= values["frontier_trace_kl"] <= FRT_TRACE_KL_MAX
                 and 0 <= values["frontier_marginal_leakage"] <= RCT_LEAKAGE_MAX
                 and 0 <= values["frontier_source_marginal_drift"] <= FRT_DRIFT_MAX
                 and values["frontier_packet_bits"] > 0,
                 f"frontier candidate gate failed in {path}")
        _require(values["spectral_v3_source_selected_ratio"] >= 0
                 and values["spectral_v3_epiplexity_ratio"] >= 0
                 and values["spectral_v3_residual_ratio"] >= 0
                 and all(values[name] >= 0 for name in SPECTRAL_NEEDED[-5:])
                 and values["spectral_v3_dark_room_energy"] > SP_TARGET_ENERGY_MIN
                 and 0 <= values["spectral_v3_stat_mse_error"] <= SP_STAT_ERROR_MAX
                 and values["spectral_v3_packet_bits"] > 0
                 and values["spectral_v3_packet_bits"] == values["frontier_packet_bits"],
                 f"spectral candidate gate failed in {path}")
        error_path = os.path.join(run_dir, MEASURE_ERROR_FILENAME)
        _require(not os.path.exists(error_path), f"measure error marker exists {error_path}")
        caches[run_dir] = values
    _require(set(caches) == model_dirs,
             "cache set does not exactly match the 24 model checkpoints")
    rows = [caches[path] for path in sorted(caches)]
    frontier_seed = _split_tau(rows, "frontier_distortion", "frontier_seed_delta")
    frontier_fold = _split_tau(rows, "frontier_distortion", "frontier_fold_delta")
    spectral_seed = _split_tau(
        rows, "spectral_v3_matched_margin", "spectral_v3_seed_delta")
    spectral_fold = _split_tau(
        rows, "spectral_v3_matched_margin", "spectral_v3_fold_delta")
    margins = [row["frontier_null_margin"] for row in rows]
    matched = [-row["spectral_v3_matched_margin"] for row in rows]
    print(f"TRAIN-only gates | frontier seed/fold tau "
          f"{frontier_seed:.3f}/{frontier_fold:.3f}, null median {_median(margins):.3f} "
          f"({sum(x > 0 for x in margins)}/24 positive) | spectral seed/fold tau "
          f"{spectral_seed:.3f}/{spectral_fold:.3f}, matched margin median "
          f"{_median(matched):.3f} ({sum(x > 0 for x in matched)}/24 positive)")
    _require(min(frontier_seed, frontier_fold, spectral_seed, spectral_fold) >= 0.5
             and _median(margins) > 0 and sum(x > 0 for x in margins) >= 18
             and _median(matched) >= SP_ALIGNED_GAIN_MIN
             and sum(x > 0 for x in matched) >= 18,
             "fleet reliability gate failed")
    historical = {}
    for run_dir in sorted(model_dirs):
        path = os.path.join(run_dir, "measures.json")
        _require(os.path.exists(path), f"missing historical cache {path}")
        cache = json.load(open(path))
        values = cache.get("values", {})
        _require(cache.get("version") in LEGACY_VERSIONS
                 and cache.get("model") == _file_id(os.path.join(run_dir, "model.pt"))
                 and all(name in values and _finite(values[name])
                         for name in HISTORICAL_NAMES), f"stale historical cache {path}")
        historical[run_dir] = {name: float(values[name]) for name in HISTORICAL_NAMES}
    return caches, historical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="Directory of run subdirectories")
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="Warn if training losses spread wider than this.")
    args = ap.parse_args()

    current, historical = check_reliability(args.runs)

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
    # Measures are precomputed without result.json in the process. Requiring the cache
    # makes validation blindness physical rather than relying on function discipline.
    values = {name: [] for name in MEASURE_NAMES}
    for run in runs:
        for name in HISTORICAL_NAMES:
            values[name].append(historical[run["dir"]][name])
        for name in CURRENT_SCORE_NAMES:
            values[name].append(current[run["dir"]][name])

    print(f"\n{'measure':<24} {'tau':>8} {'granulated':>11}   " +
          "  ".join(f"{a:>9}" for a in AXES))
    print("-" * (24 + 8 + 11 + 4 + 11 * len(AXES)))
    saw_nan = False
    for name in MEASURE_NAMES:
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
