"""Frozen fresh-zoo grid. Prints: run_id<TAB>gpu<TAB>trainer arguments."""

import argparse
import itertools
import shlex
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "confirm_v1"
RUN_DIR = ROOT / "runs" / "confirm_v1"
INIT_SEEDS = (73101, 73102)
LOADER_SEEDS = (74101, 74102)

PREDECLARED_PRIMARY_MEASURES = (
    {"name": "confirm_v1_frontier_distortion",
     "protocol": "confirm_v1_functional_frontier_v1",
     "data_scope": "model_train_replica", "protocol_hash_required": True},
    {"name": "confirm_v1_spectral_v3_transfer_margin",
     "protocol": "confirm_v1_spectral_transfer_margin_v3",
     "data_scope": "model_train_replica", "protocol_hash_required": True,
     "direction": "higher_is_worse",
     "definition": "negative aligned-vs-row-shift audit free-energy margin, uniformly averaged at each fixed nonzero width, reservoir seed, and TRAIN fold"},
    {"name": "confirm_v1_replica_common_epiplexity_savings_v1",
     "protocol": "confirm_v1_replica_common_epiplexity_v1",
     "data_scope": "each_pair_member_own_train_replica",
     "shared_observer": "fixed_reservoir", "protocol_hash_required": True,
     "direction": "higher_is_better",
     "scorer_transform": "negate",
     "definition": "matched-width shared-program savings for the true cross-replica pair minus its frozen vocab-permutation semantic null, uniformly averaged across widths, reservoir seeds, and TRAIN folds",
     "primary_pairs": [["d0_s0", "d1_s1"], ["d0_s1", "d1_s0"]],
     "scoring_unit": "16_hyperparameter_cells",
     "predictor_reduction": "mean_of_two_diagonal_cross-replica_pairs",
     "validation_reduction": "mean_of_four_models_in_the_cell",
     "diagnostics": ["same_data", "same_init"]},
)


def main_configs():
    cells = itertools.product(
        (("L16", 16, 1024, 16), ("L20", 20, 1280, 20)),
        (0.15, 0.25), (32768, 98304), (0.1, 0.3),
    )
    for cell, ((tag, layer, embd, head), lr, batch, wd) in enumerate(cells):
        for d in range(2):
            for s in range(2):
                yield _config(tag, layer, embd, head, lr, batch, wd, d, s,
                              (cell + 2 * d + s) % 4, False)


def pilot_configs():
    for d in range(2):
        for s in range(2):
            yield _config("pilot_L18", 18, 1152, 18, 0.2, 65536, 0.2, d, s,
                          (2 * d + s) % 4, True)


def _config(tag, layer, embd, head, lr, batch, wd, d, s, gpu, excluded):
    run_id = f"{tag}_lr{lr:g}_bs{batch}_wd{wd:g}_d{d}_s{s}"
    return {
        "id": run_id, "gpu": gpu, "excluded": excluded,
        "cell": dict(n_layer=layer, n_embd=embd, n_head=head, lr=lr,
                     total_batch_size=batch, weight_decay=wd),
        "data_replica": d, "init_replica": s,
        "init_seed": INIT_SEEDS[s], "loader_seed": LOADER_SEEDS[s],
        "input_bin": str(DATA_DIR / f"train_d{d}.pt"),
        "out_dir": str(RUN_DIR / run_id),
    }


def argv(c):
    h = c["cell"]
    return [
        "--input-bin", c["input_bin"], "--out-dir", c["out_dir"],
        "--data-replica", str(c["data_replica"]),
        "--init-replica", str(c["init_replica"]),
        "--init-seed", str(c["init_seed"]),
        "--loader-seed", str(c["loader_seed"]),
        "--n-layer", str(h["n_layer"]), "--n-embd", str(h["n_embd"]),
        "--n-head", str(h["n_head"]), "--lr", f'{h["lr"]:g}',
        "--total-batch-size", str(h["total_batch_size"]),
        "--weight-decay", f'{h["weight_decay"]:g}',
        "--excluded-pilot", str(c["excluded"]).lower(),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    for c in pilot_configs() if a.pilot else main_configs():
        print(f'{c["id"]}\t{c["gpu"]}\t{shlex.join(argv(c))}')
