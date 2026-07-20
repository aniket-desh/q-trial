"""Train one GPT on 30M tokens of FineWeb and stop at a target training loss.

The point of the exercise is a zoo of models that all sit at the SAME training loss but
generalize differently. So this trainer does not run to a fixed step count: it trains
until the cross-entropy over the full training set drops below --target-train-loss, then
saves the model and stops. If the target is never reached within --epochs, it saves
whatever it ended at and records reached_target=false.

Writes two files into --out-dir:
  model.pt     state_dict + config + hyperparams + train_loss  (no val loss inside)
  result.json  hyperparams, train loss, val loss, step/epoch it stopped at

Example:
    python train.py --n_layer 16 --n_embd 1024 --n_head 16 --lr 0.2 \
        --total-batch-size 32768 --weight-decay 0.1 --out-dir runs/example
"""
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import argparse, json, math, sys, time

import torch
import tiktoken

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from train_common import GPTConfig, GPT, DataLoader, evaluate_bpb, _fa3
import paths

SEQ_LEN = 2048
WINDOW_PATTERN = "SSSL"

# Per-parameter-group base learning rates. --lr scales all of them together, so it acts
# as the single "learning rate" hyperparameter of the run.
BASE_LRS = dict(matrix_lr=0.08, scalar_lr=0.5, embedding_lr=0.3, unembedding_lr=0.004)
ADAM_BETAS = (0.8, 0.95)
MUON_MOMENTUM = 0.95
NS_STEPS = 5

parser = argparse.ArgumentParser(description="Train one model to a target training loss")
# data
parser.add_argument("--input_bin", type=str, default=paths.TRAIN_FILE, help="Train data path")
parser.add_argument("--input_val_bin", type=str, default=paths.VAL_FILE, help="Val data path")

# the stopping rule
parser.add_argument("--target-train-loss", type=float, default=3.0,
                    help="Stop once full-train-set CE falls below this.")
parser.add_argument("--epochs", type=float, default=32.0,
                    help="Max epochs; also sets the LR schedule length. This is a ceiling, "
                         "not a target: most configs stop well before it. The slowest corner "
                         "of the zoo (small model, small batch, high lr, high weight decay) "
                         "needs about 27, so the ceiling has to clear that.")

# hyperparameters to vary across the zoo
parser.add_argument("--n_layer", type=int, default=12)
parser.add_argument("--n_head", type=int, default=12)
parser.add_argument("--n_embd", type=int, default=768)
parser.add_argument("--lr", type=float, default=0.2, help="Scales all base LRs.")
parser.add_argument("--total-batch-size", type=int, default=65536, help="Tokens per optimizer step.")
parser.add_argument("--weight-decay", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=42)

# fixed machinery
parser.add_argument("--device-batch-size", type=int, default=8,
                    help="Sequences per forward/backward; lower it if you hit OOM.")
parser.add_argument("--lr-floor", type=float, default=0.08)
parser.add_argument("--warmup-frac", type=float, default=0.02)
parser.add_argument("--check-every-frac", type=float, default=0.015625,
                    help="How often to test the stopping rule, in epochs. Smaller means "
                         "less overshoot past the target, at the cost of more probes.")
parser.add_argument("--out-dir", type=str, default="runs/example")
args = parser.parse_args()


def rewind(loader):
    """Rewind an eval loader so every evaluation sees the same batches in the same order."""
    loader.pos, loader.epoch = 0, 1
    loader._shuffle_and_shard()


def main():
    t_start = time.time()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    print("Using Flash Attention 3" if _fa3 is not None else "Using SDPA fallback")

    encoder = tiktoken.get_encoding("gpt2")
    vocab_size = encoder.n_vocab
    eot_id = encoder._special_tokens['<|endoftext|>']
    token_bytes = torch.tensor(
        [0 if i == eot_id else len(encoder.decode_single_token_bytes(i)) for i in range(vocab_size)],
        dtype=torch.int32, device=device,
    )

    train_path, val_path = args.input_bin, args.input_val_bin
    for p in (train_path, val_path):
        if not os.path.exists(p):
            sys.exit(f"missing {p} — run `python prepare_data.py` first")

    config = GPTConfig(sequence_len=SEQ_LEN, vocab_size=vocab_size,
                       n_layer=args.n_layer, n_head=args.n_head, n_kv_head=args.n_head,
                       n_embd=args.n_embd, window_pattern=WINDOW_PATTERN)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    compiled_model = torch.compile(model, dynamic=False)
    optimizer = compiled_model.setup_optimizer({
        **{k: v * args.lr for k, v in BASE_LRS.items()},
        'weight_decay': args.weight_decay, 'adam_betas': ADAM_BETAS,
        'muon_momentum': MUON_MOMENTUM, 'ns_steps': NS_STEPS,
    })

    bs = args.total_batch_size
    tokens_per_fwdbwd = args.device_batch_size * SEQ_LEN
    assert bs % tokens_per_fwdbwd == 0, \
        f"--total-batch-size ({bs}) must be a multiple of device_batch_size*seq_len ({tokens_per_fwdbwd})"
    grad_accum = bs // tokens_per_fwdbwd

    train_loader = DataLoader(train_path, args.device_batch_size, SEQ_LEN, device=device, seed=args.seed)
    x, y, _, _ = next(train_loader)

    tokens_per_epoch = train_loader.total_tokens
    steps_per_epoch = max(1, round(tokens_per_epoch / bs))
    total_steps = max(1, round(args.epochs * steps_per_epoch))
    check_interval = max(1, round(steps_per_epoch * args.check_every_frac))

    # Separate loaders for evaluation, built once and rewound before each use.
    eval_train_loader = DataLoader(train_path, args.device_batch_size, SEQ_LEN, device=device, seed=0)
    eval_val_loader = DataLoader(val_path, args.device_batch_size, SEQ_LEN, device=device, seed=0)
    train_eval_steps = eval_train_loader.num_steps
    val_eval_steps = eval_val_loader.num_steps
    # Testing the stopping rule on the full training set every time is expensive, so a
    # fixed subsample decides *when* to look; the full set produces the recorded number.
    probe_steps = min(train_eval_steps, 16)

    print(f"  bs={bs} grad_accum={grad_accum} steps/epoch={steps_per_epoch} "
          f"max_steps={total_steps} target={args.target_train_loss}")

    def lr_multiplier(step):
        warmup = int(total_steps * args.warmup_frac)
        if step < warmup:
            return args.lr_floor + (1.0 - args.lr_floor) * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr_floor + (1.0 - args.lr_floor) * (1.0 - progress)

    def full_eval():
        compiled_model.eval()
        rewind(eval_train_loader)
        rewind(eval_val_loader)
        with autocast_ctx:
            _, train_ce = evaluate_bpb(compiled_model, eval_train_loader, train_eval_steps, token_bytes)
            val_bpb, val_ce = evaluate_bpb(compiled_model, eval_val_loader, val_eval_steps, token_bytes)
        compiled_model.train()
        return train_ce, val_ce, val_bpb

    smooth = 0.0
    reached = False
    stop_step = total_steps

    compiled_model.train()
    t_train = time.time()
    for step in range(total_steps):
        for _ in range(grad_accum):
            with autocast_ctx:
                loss = compiled_model(x, y)
            (loss / grad_accum).backward()
            batch_loss = loss.detach()
            x, y, _, _ = next(train_loader)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        lrm = lr_multiplier(step)
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * lrm
        optimizer.step()
        compiled_model.zero_grad(set_to_none=True)

        smooth = 0.9 * smooth + 0.1 * batch_loss.item()
        running = smooth / (1 - 0.9 ** (step + 1))

        if step % 100 == 0:
            print(f"  step {step:5d}/{total_steps} loss={running:.4f} lrm={lrm:.3f}", flush=True)

        # Stopping rule. The running average is a cheap gate on the probe, and the probe
        # is a cheap gate on the full-training-set evaluation.
        #
        # TODO: `running` is an EMA over training batches, not the absolute training loss,
        # so the fixed +1.5 margin below is a guess at the offset between the two. Better:
        # once the running loss gets close to the target, evaluate frequently on a larger
        # (not necessarily complete) held-in subset of the training set, and drive the
        # stopping rule off that number instead of off the EMA.
        #
        # The margin is wide because `running` averages the loss on batches as they are
        # being trained on, which sits well above the loss of a finished model re-evaluated
        # over the whole training set — around 0.5 higher here. Gate too tightly and the
        # probe only opens once the true loss is already far below the target, which is
        # how you end up overshooting it.
        if (step > 5 and (step + 1) % check_interval == 0
                and running < args.target_train_loss + 1.5):
            compiled_model.eval()
            rewind(eval_train_loader)
            with autocast_ctx:
                _, probe_ce = evaluate_bpb(compiled_model, eval_train_loader, probe_steps, token_bytes)
            compiled_model.train()
            if probe_ce < args.target_train_loss:
                train_ce, val_ce, val_bpb = full_eval()
                if train_ce < args.target_train_loss:
                    reached, stop_step = True, step + 1
                    break

    if not reached:
        train_ce, val_ce, val_bpb = full_eval()
        stop_step = total_steps

    train_secs = time.time() - t_train
    epoch = stop_step / steps_per_epoch
    print(f"\n  {'reached' if reached else 'DID NOT REACH'} target {args.target_train_loss} at "
          f"step {stop_step} (epoch {epoch:.2f})")
    print(f"  train_loss={train_ce:.4f}  val_loss={val_ce:.4f}  gap={val_ce - train_ce:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    hparams = dict(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                   lr=args.lr, total_batch_size=args.total_batch_size,
                   weight_decay=args.weight_decay, seed=args.seed)

    # Deliberately no val loss in the checkpoint: measures are computed from this file,
    # and the whole exercise is that they must not see the validation set.
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": vars(config),
        "hparams": hparams,
        "n_params": n_params,
        "train_loss": train_ce,
        "step": stop_step,
        "epoch": epoch,
    }, os.path.join(args.out_dir, "model.pt"))

    with open(os.path.join(args.out_dir, "result.json"), "w") as f:
        json.dump({"hparams": hparams, "n_params": n_params,
                   "train_loss": train_ce, "val_loss": val_ce, "val_bpb": val_bpb,
                   "gap": val_ce - train_ce,
                   "target_train_loss": args.target_train_loss, "reached_target": reached,
                   "step": stop_step, "epoch": epoch, "steps_per_epoch": steps_per_epoch,
                   "train_secs": train_secs, "wall_secs": time.time() - t_start}, f, indent=2)
    print(f"  wrote {args.out_dir}/  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
