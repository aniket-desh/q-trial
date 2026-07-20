"""The model zoo: a full factorial over size x lr x batch size x weight decay.

24 configs. It is a complete grid on purpose — the granulated Kendall coefficient
averages rank correlations computed *within* slices where only one hyperparameter
varies, so every axis needs matched settings on the others. Learning rate gets three
levels because it is the axis with the most curvature at this token budget.

Edit the lists below to reshape the zoo. Printing this file gives one
"<id>\t<train.py args>" line per config, which is what sweep.sh consumes:

    python zoo.py
"""

# n_embd = 64 * n_layer, head_dim = n_embd / n_head = 64 throughout.
SIZES = [
    dict(tag="L16", n_layer=16, n_embd=1024, n_head=16),
    dict(tag="L20", n_layer=20, n_embd=1280, n_head=20),
]
LRS = [0.15, 0.2, 0.25]
BATCHES = [32768, 98304]
# Kept low, and the reason is the batch axis. Weight decay is applied once per optimizer
# step, so the small-batch runs take 3x as many steps per epoch and absorb 3x as much
# decay: batch size and *effective* weight decay are entangled. At 0.5 the
# small-batch runs can no longer memorize down to a training loss of 3.0 at all and drop
# out of the grid, which is exactly what the granulated coefficient cannot tolerate.
WEIGHT_DECAYS = [0.1, 0.3]
SEED = 42


def configs():
    for size in SIZES:
        for lr in LRS:
            for batch in BATCHES:
                for wd in WEIGHT_DECAYS:
                    run_id = f"{size['tag']}_lr{lr:g}_bs{batch}_wd{wd:g}"
                    yield run_id, [
                        "--n_layer", str(size["n_layer"]),
                        "--n_embd", str(size["n_embd"]),
                        "--n_head", str(size["n_head"]),
                        "--lr", f"{lr:g}",
                        "--total-batch-size", str(batch),
                        "--weight-decay", f"{wd:g}",
                        "--seed", str(SEED),
                    ]


if __name__ == "__main__":
    for run_id, argv in configs():
        print(f"{run_id}\t{' '.join(argv)}")
