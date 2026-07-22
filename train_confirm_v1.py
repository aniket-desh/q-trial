"""TRAIN-only confirmatory trainer with exact loss matching on one update segment."""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import tiktoken

from confirm_zoo_v1 import DATA_DIR, RUN_DIR, main_configs, pilot_configs
from train_common import DataLoader, GPT, GPTConfig, _fa3


SEQ_LEN = 2048
TARGET = 3.0
TOL = 2e-4
REPLAY_TOL = 1e-5
SCHEDULE_EPOCHS = 32
HARD_EPOCHS = 64
LR_FLOOR = 0.08
WARMUP_FRAC = 0.02
DEVICE_BATCH = 8
BASE_LRS = dict(matrix_lr=0.08, scalar_lr=0.5,
                embedding_lr=0.3, unembedding_lr=0.004)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cpu_clone(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_clone(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cpu_clone(v) for v in x]
    if isinstance(x, tuple):
        return tuple(cpu_clone(v) for v in x)
    return x


def rewind(loader):
    loader.pos, loader.epoch = 0, 1
    loader._shuffle_and_shard()


@torch.no_grad()
def full_ce(model, loader):
    model.eval()
    rewind(loader)
    total, count = 0.0, 0
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(loader.num_steps):
            x, y, _, _ = next(loader)
            total += model(x, y, loss_reduction="sum").item()
            count += y.numel()
    return total / count


def lr_multiplier(step, schedule_steps):
    warmup = max(1, int(schedule_steps * WARMUP_FRAC))
    if step < warmup:
        return LR_FLOOR + (1 - LR_FLOOR) * step / warmup
    progress = min(1.0, (step - warmup) / max(1, schedule_steps - warmup))
    return LR_FLOOR + (1 - LR_FLOOR) * (1 - progress)


def binary_step_bracket(left, right, left_ce, right_ce, probe):
    if not left_ce > TARGET >= right_ce:
        raise RuntimeError("coarse endpoints do not bracket the target")
    while right - left > 1:
        mid = (left + right) // 2
        mid_ce = probe(mid)
        if mid_ce > TARGET:
            left, left_ce = mid, mid_ce
        else:
            right, right_ce = mid, mid_ce
    return left, right, left_ce, right_ce


def snapshot(model, optimizer, loader, step, ce):
    return {
        "model": cpu_clone(model.state_dict()),
        "optimizer": cpu_clone(optimizer.state_dict()),
        "loader": (loader.epoch, loader.pos), "step": step, "ce": ce,
    }


def restore(model, optimizer, loader, state):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    loader.epoch, loader.pos = state["loader"]
    loader._shuffle_and_shard()


def parse_bool(x):
    if x not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return x == "true"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-bin", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-replica", type=int, choices=(0, 1), required=True)
    p.add_argument("--init-replica", type=int, choices=(0, 1), required=True)
    p.add_argument("--init-seed", type=int, required=True)
    p.add_argument("--loader-seed", type=int, required=True)
    p.add_argument("--n-layer", type=int, required=True)
    p.add_argument("--n-embd", type=int, required=True)
    p.add_argument("--n-head", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--total-batch-size", type=int, required=True)
    p.add_argument("--weight-decay", type=float, required=True)
    p.add_argument("--excluded-pilot", type=parse_bool, required=True)
    return p.parse_args()


def check_protocol(a):
    from lock_confirm_v1 import check_predictor_protocols, check_predictor_sources
    check_predictor_sources() if a.excluded_pilot else check_predictor_protocols()
    configs = list(pilot_configs() if a.excluded_pilot else main_configs())
    run_id = Path(a.out_dir).name
    expected = next((c for c in configs if c["id"] == run_id), None)
    if expected is None or Path(a.out_dir).resolve() != Path(expected["out_dir"]).resolve():
        raise RuntimeError("output id is outside the frozen grid")
    h = expected["cell"]
    got = (a.n_layer, a.n_embd, a.n_head, a.lr, a.total_batch_size,
           a.weight_decay, a.data_replica, a.init_replica, a.init_seed,
           a.loader_seed, Path(a.input_bin).resolve())
    want = (h["n_layer"], h["n_embd"], h["n_head"], h["lr"],
            h["total_batch_size"], h["weight_decay"], expected["data_replica"],
            expected["init_replica"], expected["init_seed"],
            expected["loader_seed"], Path(expected["input_bin"]).resolve())
    if got != want:
        raise RuntimeError("arguments differ from the frozen grid")
    manifest_path = Path(DATA_DIR) / "train_data_manifest.json"
    with open(manifest_path) as f:
        data_manifest = json.load(f)
    shard = next(x for x in data_manifest["train_shards"]
                 if x["replica"] == a.data_replica)
    if sha256_file(a.input_bin) != shard["sha256"]:
        raise RuntimeError("TRAIN shard hash mismatch")

    lock_path = Path(RUN_DIR) / "train_frozen_hashes.json"
    with open(lock_path) as f:
        lock = json.load(f)
    required = ("confirm_zoo_v1.py", "train_confirm_v1.py", "train_common.py",
                "data/confirm_v1/train_data_manifest.json")
    root = Path(__file__).resolve().parent
    for rel in required:
        if lock["files"].get(rel) != sha256_file(root / rel):
            raise RuntimeError(f"frozen hash mismatch: {rel}")
    return run_id, shard, sha256_file(lock_path)


def main():
    a = parse_args()
    run_id, shard, lock_hash = check_protocol(a)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "1", "2", "3"}:
        raise RuntimeError("confirm-v1 requires one explicit physical GPU in 0..3")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model.pt").exists() and (out / "train_manifest.json").exists():
        print(f"{run_id} already complete")
        return

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    print("FA3" if _fa3 is not None else "SDPA", flush=True)
    vocab_size = tiktoken.get_encoding("gpt2").n_vocab
    config = GPTConfig(sequence_len=SEQ_LEN, vocab_size=vocab_size,
                       n_layer=a.n_layer, n_head=a.n_head, n_kv_head=a.n_head,
                       n_embd=a.n_embd, window_pattern="SSSL")
    torch.manual_seed(a.init_seed)
    torch.cuda.manual_seed_all(a.init_seed)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    compiled = torch.compile(model, dynamic=False)
    optimizer = compiled.setup_optimizer({
        **{k: v * a.lr for k, v in BASE_LRS.items()},
        "weight_decay": a.weight_decay, "adam_betas": (0.8, 0.95),
        "muon_momentum": 0.95, "ns_steps": 5,
    })

    fw_tokens = DEVICE_BATCH * SEQ_LEN
    if a.total_batch_size % fw_tokens:
        raise RuntimeError("batch size is not divisible by the device batch")
    grad_accum = a.total_batch_size // fw_tokens
    train_loader = DataLoader(a.input_bin, DEVICE_BATCH, SEQ_LEN,
                              device=device, seed=a.loader_seed)
    ce_loader = DataLoader(a.input_bin, DEVICE_BATCH, SEQ_LEN, device=device, seed=0)
    steps_per_epoch = train_loader.total_tokens // a.total_batch_size
    if steps_per_epoch * a.total_batch_size != train_loader.total_tokens:
        raise RuntimeError("TRAIN shard does not contain an integer number of updates")
    schedule_steps = SCHEDULE_EPOCHS * steps_per_epoch
    max_steps = HARD_EPOCHS * steps_per_epoch

    def train_step(step):
        compiled.train()
        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y, _, _ = next(train_loader)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = compiled(x, y)
            (loss / grad_accum).backward()
            loss_sum += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lrm = lr_multiplier(step, schedule_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        optimizer.step()
        compiled.zero_grad(set_to_none=True)
        return loss_sum / grad_accum, lrm

    started = time.time()
    ce = full_ce(compiled, ce_loader)
    if ce <= TARGET:
        raise RuntimeError("initial model is already below target")
    checkpoint = snapshot(model, optimizer, train_loader, 0, ce)
    coarse_end = coarse_ce = None
    for step in range(max_steps):
        batch_ce, lrm = train_step(step)
        done = step + 1
        if done % 100 == 0:
            print(f"step={done} batch_ce={batch_ce:.5f} lrm={lrm:.4f}", flush=True)
        if done % steps_per_epoch == 0 or done == max_steps:
            ce = full_ce(compiled, ce_loader)
            print(f"step={done} full_train_ce={ce:.6f}", flush=True)
            if ce <= TARGET:
                coarse_end, coarse_ce = done, ce
                break
            checkpoint = snapshot(model, optimizer, train_loader, done, ce)
            gc.collect()
    if coarse_end is None:
        raise RuntimeError("no full-TRAIN bracket within the 64-epoch ceiling")

    base_step = checkpoint["step"]

    def replay_to(end):
        restore(model, optimizer, train_loader, checkpoint)
        for replay_step in range(base_step, end):
            train_step(replay_step)
        return full_ce(compiled, ce_loader)

    endpoint_ce = replay_to(coarse_end)
    endpoint_error = abs(endpoint_ce - coarse_ce)
    if endpoint_error > REPLAY_TOL:
        raise RuntimeError(f"coarse endpoint did not replay: {endpoint_error}")
    left, right, left_ce, right_ce = binary_step_bracket(
        base_step, coarse_end, checkpoint["ce"], endpoint_ce, replay_to)

    replay_left_ce = replay_to(left)
    left_error = abs(replay_left_ce - left_ce)
    if left_error > REPLAY_TOL:
        raise RuntimeError(f"upper endpoint did not replay: {left_error}")
    lo_params = [p.detach().clone() for p in model.parameters()]
    train_step(left)
    replay_right_ce = full_ce(compiled, ce_loader)
    right_error = abs(replay_right_ce - right_ce)
    if right != left + 1 or right_error > REPLAY_TOL:
        raise RuntimeError(f"lower endpoint did not replay: {right_error}")
    hi_params = [p.detach().clone() for p in model.parameters()]
    stop_step, lo_ce, hi_ce = right, replay_left_ce, replay_right_ce

    @torch.no_grad()
    def set_alpha(alpha):
        for p, lo, hi in zip(model.parameters(), lo_params, hi_params):
            p.copy_(torch.lerp(lo, hi, alpha))

    best_alpha, best_ce = (0.0, lo_ce) if abs(lo_ce - TARGET) < abs(hi_ce - TARGET) else (1.0, hi_ce)
    left, right = 0.0, 1.0
    for _ in range(48):
        alpha = (left + right) / 2
        set_alpha(alpha)
        mid_ce = full_ce(compiled, ce_loader)
        if abs(mid_ce - TARGET) < abs(best_ce - TARGET):
            best_alpha, best_ce = alpha, mid_ce
        if abs(mid_ce - TARGET) <= TOL:
            break
        if mid_ce > TARGET:
            left = alpha
        else:
            right = alpha
    set_alpha(best_alpha)
    final_ce = full_ce(compiled, ce_loader)
    if not math.isfinite(final_ce) or abs(final_ce - TARGET) > TOL:
        raise RuntimeError(f"optimizer-segment interpolation missed tolerance: {final_ce}")

    n_params = sum(p.numel() for p in model.parameters())
    effective_step = stop_step - 1 + best_alpha
    hparams = dict(n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd,
                   lr=a.lr, total_batch_size=a.total_batch_size,
                   weight_decay=a.weight_decay, seed=a.init_seed,
                   loader_seed=a.loader_seed, data_replica=a.data_replica,
                   init_replica=a.init_replica)
    model_tmp = out / ".model.pt.tmp"
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": vars(config), "hparams": hparams, "n_params": n_params,
        "train_loss": final_ce, "step": effective_step,
        "epoch": effective_step / steps_per_epoch,
        "confirm_protocol": 1, "excluded_pilot": a.excluded_pilot,
    }, model_tmp)
    model_hash = sha256_file(model_tmp)
    manifest = {
        "version": 1, "id": run_id, "hparams": hparams,
        "excluded_pilot": a.excluded_pilot, "train_loss": final_ce,
        "target_train_loss": TARGET, "loss_tolerance": TOL,
        "schedule_epochs": SCHEDULE_EPOCHS, "hard_ceiling_epochs": HARD_EPOCHS,
        "lr_floor": LR_FLOOR, "steps_per_epoch": steps_per_epoch,
        "bracket": {"step": stop_step, "upper_ce": lo_ce, "lower_ce": hi_ce,
                    "alpha": best_alpha},
        "replay": {"tolerance": REPLAY_TOL, "coarse_error": endpoint_error,
                   "upper_error": left_error, "lower_error": right_error},
        "data": {"replica": a.data_replica, "sha256": shard["sha256"],
                 "rows": shard["rows"]},
        "train_frozen_hashes_sha256": lock_hash,
        "model_sha256": model_hash,
        "wall_seconds": time.time() - started,
    }
    manifest_tmp = out / ".train_manifest.json.tmp"
    with open(manifest_tmp, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(model_tmp, out / "model.pt")
    os.replace(manifest_tmp, out / "train_manifest.json")
    print(f"complete id={run_id} full_train_ce={final_ce:.7f}", flush=True)


if __name__ == "__main__":
    main()
