"""Freeze confirm-v1 and issue a non-authorizing TRAIN-fleet receipt."""

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import stat
from pathlib import Path

import torch

from confirm_zoo_v1 import (DATA_DIR, PREDECLARED_PRIMARY_MEASURES, RUN_DIR,
                            main_configs)


ROOT = Path(__file__).resolve().parent
SETUP_LOCK = Path(RUN_DIR) / "setup_frozen_hashes.json"
TRAIN_LOCK = Path(RUN_DIR) / "train_frozen_hashes.json"
PREDICTOR_SOURCE_LOCK = Path(RUN_DIR) / "predictor_source_frozen_hashes.json"
PREDICTOR_PROTOCOL_LOCK = Path(RUN_DIR) / "predictor_protocol_frozen_hashes.json"
TOL = 2e-4
REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
FROZEN = (
    "confirm_zoo_v1.py", "prepare_confirm_data_v1.py", "train_confirm_v1.py",
    "launch_confirm_v1.sh", "lock_confirm_v1.py", "train_common.py",
    "data/confirm_v1/train_data_manifest.json",
    "data/confirm_v1/data_manifest.json",
    "data/confirm_v1/train_d0.pt", "data/confirm_v1/train_d1.pt",
)
TRAIN_FROZEN = (
    "confirm_zoo_v1.py", "train_confirm_v1.py", "train_common.py",
    "data/confirm_v1/train_data_manifest.json",
    "data/confirm_v1/train_d0.pt", "data/confirm_v1/train_d1.pt",
)
PREDICTOR_SOURCES = (
    "measures.py", "confirm_measures_v1.py", "run_confirm_measures_v1.py",
    "replica_common_epiplexity_v1.py", "confirm_zoo_v1.py",
    "confirm_score_v1.py", "lock_confirm_v1.py", "score.py",
)
ORIGINAL_HASHES = {
    "fineweb_val.pt": "469643aebd5e1813cd39d7963957fe762981f295bc5fe2b971eacc51602db548",
    "fineweb_train.pt": "030b9ec00e60e304f2bb7660fa9966751206e2f7e6cb499635b1f121d08a1ac9",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _file_id(path):
    path = Path(path)
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def _canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _gate_setup_locks():
    with open(SETUP_LOCK) as f:
        setup = json.load(f)
    with open(TRAIN_LOCK) as f:
        train = json.load(f)
    expected = [c["id"] for c in main_configs()]
    if (setup.get("version") != 1 or setup.get("scope") != "data-and-training-setup"
            or train.get("version") != 1 or train.get("scope") != "TRAIN-only"
            or setup.get("grid_ids") != expected or train.get("grid_ids") != expected
            or setup.get("train_frozen_hashes_sha256") != sha256_file(TRAIN_LOCK)
            or setup.get("predeclared_primary_measures")
            != list(PREDECLARED_PRIMARY_MEASURES)):
        raise RuntimeError("confirm-v1 setup/TRAIN locks are invalid")
    for lock in (setup, train):
        for rel, expected_hash in lock.get("files", {}).items():
            if sha256_file(ROOT / rel) != expected_hash:
                raise RuntimeError(f"frozen source changed: {rel}")
    return _file_id(SETUP_LOCK), _file_id(TRAIN_LOCK)


def _predictor_source_payload():
    setup_id, train_id = _gate_setup_locks()
    files = {}
    for rel in PREDICTOR_SOURCES:
        path = ROOT / rel
        if not path.is_file():
            raise RuntimeError(f"cannot freeze missing predictor source: {rel}")
        files[rel] = sha256_file(path)
    return {
        "version": 1, "scope": "TRAIN-only-predictor-sources",
        "files": files, "setup_lock": setup_id, "train_lock": train_id,
        "predeclared_primary_measures": list(PREDECLARED_PRIMARY_MEASURES),
    }


def check_predictor_sources():
    with open(PREDICTOR_SOURCE_LOCK) as f:
        frozen = json.load(f)
    if frozen != _predictor_source_payload():
        raise RuntimeError("frozen predictor sources changed")
    return _file_id(PREDICTOR_SOURCE_LOCK)


def freeze_predictor_sources():
    payload = _predictor_source_payload()
    if PREDICTOR_SOURCE_LOCK.exists():
        with open(PREDICTOR_SOURCE_LOCK) as f:
            frozen = json.load(f)
        if frozen != payload:
            raise RuntimeError("predictor sources changed; refusing replacement")
        print("predictor source hashes unchanged")
        return
    if (any(Path(RUN_DIR).glob("*/model.pt"))
            or any((ROOT / "anchors" / "confirm_v1").rglob("*.pt"))):
        raise RuntimeError("predictor sources must freeze before pilot/main work")
    write_json(PREDICTOR_SOURCE_LOCK, payload)
    print("frozen confirm-v1 predictor sources before pilot/main")


def _protocol_payload():
    source_id = check_predictor_sources()
    confirm = importlib.import_module("confirm_measures_v1")
    pair = importlib.import_module("replica_common_epiplexity_v1")
    contexts = confirm._all_pilot_protocols_gate()
    pair_context = pair.protocol_gate()
    paths = []
    for d in (0, 1):
        own = confirm._artifact_paths(d)
        paths.extend(own[name] for name in ("frontier", "spectral_v3"))
    pair_path = Path(pair.PROTOCOL_PATH)
    if not pair_path.is_absolute():
        pair_path = ROOT / pair_path
    paths.append(pair_path)
    protocols = {}
    anchor_root = (ROOT / "anchors" / "confirm_v1").resolve()
    for path in paths:
        path = Path(path).resolve()
        if anchor_root not in path.parents or not path.is_file():
            raise RuntimeError(f"predictor protocol escaped its namespace: {path}")
        protocols[str(path.relative_to(ROOT))] = sha256_file(path)
    return {
        "version": 1, "scope": "TRAIN-only-calibrated-predictor-protocols",
        "source_lock": source_id, "protocols": protocols,
        "own_shard_calibration_sha256": _canonical_hash(contexts),
        "replica_common_calibration_sha256": _canonical_hash(pair_context),
        "predeclared_primary_measures": list(PREDECLARED_PRIMARY_MEASURES),
    }


def check_predictor_protocols():
    with open(PREDICTOR_PROTOCOL_LOCK) as f:
        frozen = json.load(f)
    if frozen != _protocol_payload():
        raise RuntimeError("frozen predictor protocols changed")
    return _file_id(PREDICTOR_PROTOCOL_LOCK)


def freeze_predictor_protocols():
    payload = _protocol_payload()
    if PREDICTOR_PROTOCOL_LOCK.exists():
        with open(PREDICTOR_PROTOCOL_LOCK) as f:
            frozen = json.load(f)
        if frozen != payload:
            raise RuntimeError("predictor protocols changed; refusing replacement")
        print("predictor protocol hashes unchanged")
        return
    main_ids = {c["id"] for c in main_configs()}
    if (any((Path(RUN_DIR) / run_id / "model.pt").exists() for run_id in main_ids)
            or (Path(RUN_DIR) / "train_fleet_receipt.json").exists()
            or any(Path(RUN_DIR).rglob("confirm_measures_v1.json"))):
        raise RuntimeError("predictor protocols must freeze before main64/caches")
    write_json(PREDICTOR_PROTOCOL_LOCK, payload)
    print("frozen calibrated confirm-v1 protocols before main64/caches")


def freeze():
    train_files = {}
    for rel in TRAIN_FROZEN:
        path = ROOT / rel
        if not path.exists():
            raise RuntimeError(f"cannot freeze missing TRAIN file: {rel}")
        train_files[rel] = sha256_file(path)
    train_payload = {
        "version": 1, "scope": "TRAIN-only", "files": train_files,
        "grid_ids": [c["id"] for c in main_configs()],
    }
    TRAIN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    if TRAIN_LOCK.exists():
        with open(TRAIN_LOCK) as f:
            if json.load(f) != train_payload:
                raise RuntimeError("frozen TRAIN protocol changed; refusing replacement")
    else:
        write_json(TRAIN_LOCK, train_payload)

    files = {}
    for rel in FROZEN:
        path = ROOT / rel
        if not path.exists():
            raise RuntimeError(f"cannot freeze missing file: {rel}")
        files[rel] = sha256_file(path)
    payload = {
        "version": 1, "scope": "data-and-training-setup", "files": files,
        "predictor_protocol_hashes_complete": False,
        "grid_ids": [c["id"] for c in main_configs()],
        "train_frozen_hashes_sha256": sha256_file(TRAIN_LOCK),
        "predeclared_primary_measures": list(PREDECLARED_PRIMARY_MEASURES),
    }
    SETUP_LOCK.parent.mkdir(parents=True, exist_ok=True)
    if SETUP_LOCK.exists():
        with open(SETUP_LOCK) as f:
            old = json.load(f)
        if old != payload:
            raise RuntimeError("frozen protocol changed; refusing to replace lock")
        print("frozen hashes unchanged")
        return
    write_json(SETUP_LOCK, payload)
    print("frozen confirm-v1 protocol")


def check():
    with open(SETUP_LOCK) as f:
        frozen = json.load(f)
    with open(TRAIN_LOCK) as f:
        train_frozen = json.load(f)
    for rel, expected_hash in frozen["files"].items():
        if sha256_file(ROOT / rel) != expected_hash:
            raise RuntimeError(f"frozen file changed: {rel}")
    for rel, expected_hash in train_frozen["files"].items():
        if sha256_file(ROOT / rel) != expected_hash:
            raise RuntimeError(f"frozen TRAIN file changed: {rel}")
    expected = {c["id"]: c for c in main_configs()}
    if len(expected) != 64 or frozen["grid_ids"] != list(expected):
        raise RuntimeError("frozen grid is not the exact 64-run design")
    if (train_frozen["grid_ids"] != list(expected)
            or frozen["train_frozen_hashes_sha256"] != sha256_file(TRAIN_LOCK)):
        raise RuntimeError("TRAIN-only lock does not match the fleet lock")
    if frozen["predeclared_primary_measures"] != list(PREDECLARED_PRIMARY_MEASURES):
        raise RuntimeError("predeclared primary measures changed")
    predictor_protocol_id = check_predictor_protocols()

    with open(Path(DATA_DIR) / "data_manifest.json") as f:
        data = json.load(f)
    with open(Path(DATA_DIR) / "train_data_manifest.json") as f:
        train_data = json.load(f)
    if data["dataset"]["revision"] != REVISION:
        raise RuntimeError("FineWeb revision changed")
    got_original = {k: v["sha256"] for k, v in data["original_content_gate"].items()}
    if got_original != ORIGINAL_HASHES:
        raise RuntimeError("original content gate is not exact")
    if data["predeclared_primary_measures"] != list(PREDECLARED_PRIMARY_MEASURES):
        raise RuntimeError("data manifest has different primary measures")
    if not all(data["disjointness"].values()):
        raise RuntimeError("data disjointness gate failed")
    if ([x["rows"] for x in data["train_shards"]] != [7200, 7200]
            or any(x["sequence_size"] != 2049 for x in data["train_shards"])):
        raise RuntimeError("TRAIN replicas do not have the frozen shape")
    for shard in data["train_shards"]:
        pools = shard.get("measure_pools", ())
        if ([pool.get("name") for pool in pools] != ["A", "B", "E"]
                or [(pool.get("row_start"), pool.get("row_stop")) for pool in pools]
                != [(0, 2400), (2400, 4800), (4800, 7200)]
                or any(pool.get("rows") != 2400
                       or len(pool.get("observer_rows", ())) != 64
                       or len(set(pool.get("observer_rows", ()))) != 64
                       or len(pool.get("patch_rows", ())) != 128
                       or len(set(pool.get("patch_rows", ()))) != 128
                       or pool.get("document_groups", 0) <= 0
                       for pool in pools)):
            raise RuntimeError("TRAIN observer-pool manifest is invalid")
        for pool in pools:
            if (any(not pool["row_start"] <= index < pool["row_stop"]
                    for index in (*pool["observer_rows"], *pool["patch_rows"]))):
                raise RuntimeError("TRAIN measure row escaped its document pool")

    sealed_info = data["sealed_validation"]
    sealed = Path(DATA_DIR) / sealed_info["file"]
    sealed_stat = sealed.stat()  # Metadata only: never open this file here.
    if (sealed_stat.st_size != sealed_info["bytes"]
            or stat.S_IMODE(sealed_stat.st_mode) != 0
            or sealed_stat.st_atime_ns != sealed_info["sealed_atime_ns"]):
        raise RuntimeError("sealed holdout was opened or altered")

    actual_ids = {
        p.parent.name for p in Path(RUN_DIR).glob("*/model.pt")
        if p.parent.name.startswith(("L16_", "L20_"))
    }
    if actual_ids != set(expected):
        missing = sorted(set(expected) - actual_ids)
        extra = sorted(actual_ids - set(expected))
        raise RuntimeError(f"coverage is not exactly 64; missing={missing} extra={extra}")
    unexpected_results = list(Path(RUN_DIR).rglob("result.json"))
    if unexpected_results:
        raise RuntimeError("forbidden result file exists in confirm-v1 runs")

    setup_lock_hash = sha256_file(SETUP_LOCK)
    train_lock_hash = sha256_file(TRAIN_LOCK)
    if (set(train_data) != {"version", "dataset", "train_shards"}
            or train_data["dataset"] != data["dataset"]
            or train_data["train_shards"] != data["train_shards"]):
        raise RuntimeError("TRAIN-only data sidecar mismatch")
    shard_by_d = {x["replica"]: x for x in train_data["train_shards"]}
    bad_log = re.compile(r"result\.json|(^|[^a-z])val(?:idation)?([^a-z]|$)", re.I)
    losses = []
    model_hashes = {}
    manifest_hashes = {}
    manifest_keys = {
        "version", "id", "hparams", "excluded_pilot", "train_loss",
        "target_train_loss", "loss_tolerance", "schedule_epochs",
        "hard_ceiling_epochs", "lr_floor", "steps_per_epoch", "bracket",
        "replay", "data", "train_frozen_hashes_sha256", "model_sha256",
        "wall_seconds",
    }
    for run_id, c in expected.items():
        run = Path(RUN_DIR) / run_id
        with open(run / "train_manifest.json") as f:
            manifest = json.load(f)
        h, got = c["cell"], manifest["hparams"]
        wanted_hparams = {
            "n_layer": h["n_layer"], "n_head": h["n_head"], "n_embd": h["n_embd"],
            "lr": h["lr"], "total_batch_size": h["total_batch_size"],
            "weight_decay": h["weight_decay"], "seed": c["init_seed"],
            "loader_seed": c["loader_seed"], "data_replica": c["data_replica"],
            "init_replica": c["init_replica"],
        }
        shard = shard_by_d[c["data_replica"]]
        bracket, replay = manifest.get("bracket", {}), manifest.get("replay", {})
        horizon = shard["rows"] * (shard["sequence_size"] - 1)
        if horizon % h["total_batch_size"]:
            raise RuntimeError(f"non-integral TRAIN horizon: {run_id}")
        steps = horizon // h["total_batch_size"]
        loss, wall = manifest.get("train_loss"), manifest.get("wall_seconds")
        fixed = (
            set(manifest) == manifest_keys
            and manifest.get("version") == 1 and manifest.get("id") == run_id
            and manifest.get("excluded_pilot") is False
            and got == wanted_hparams and manifest.get("target_train_loss") == 3.0
            and manifest.get("loss_tolerance") == TOL
            and manifest.get("schedule_epochs") == 32
            and manifest.get("hard_ceiling_epochs") == 64
            and manifest.get("lr_floor") == 0.08
            and manifest.get("steps_per_epoch") == steps
            and set(bracket) == {"step", "upper_ce", "lower_ce", "alpha"}
            and type(bracket.get("step")) is int
            and 1 <= bracket["step"] <= 64 * steps
            and _finite_number(bracket.get("upper_ce"))
            and _finite_number(bracket.get("lower_ce"))
            and bracket["upper_ce"] > 3.0 >= bracket["lower_ce"]
            and _finite_number(bracket.get("alpha"))
            and 0 <= bracket["alpha"] <= 1
            and set(replay) == {"tolerance", "coarse_error", "upper_error",
                                "lower_error"}
            and replay.get("tolerance") == 1e-5
            and all(_finite_number(replay.get(key)) and 0 <= replay[key] <= 1e-5
                    for key in ("coarse_error", "upper_error", "lower_error"))
            and manifest.get("data") == {
                "replica": c["data_replica"], "sha256": shard["sha256"],
                "rows": shard["rows"]}
            and manifest.get("train_frozen_hashes_sha256") == train_lock_hash
            and _finite_number(loss) and abs(loss - 3.0) <= TOL
            and _finite_number(wall) and wall >= 0)
        if not fixed:
            raise RuntimeError(f"manifest mismatch: {run_id}")
        model_hash = sha256_file(run / "model.pt")
        if model_hash != manifest["model_sha256"]:
            raise RuntimeError(f"model hash mismatch: {run_id}")
        ckpt = torch.load(run / "model.pt", map_location="cpu",
                          weights_only=False, mmap=True)
        config = ckpt.get("config", {})
        if (ckpt.get("confirm_protocol") != 1
                or ckpt.get("excluded_pilot") is not False
                or ckpt.get("hparams") != wanted_hparams
                or ckpt.get("train_loss") != loss
                or config.get("n_layer") != h["n_layer"]
                or config.get("n_head") != h["n_head"]
                or config.get("n_embd") != h["n_embd"]
                or config.get("sequence_len") != 2048
                or config.get("vocab_size") != 50257
                or type(ckpt.get("n_params")) is not int or ckpt["n_params"] <= 0
                or not _finite_number(ckpt.get("step"))
                or not _finite_number(ckpt.get("epoch"))):
            raise RuntimeError(f"checkpoint metadata mismatch: {run_id}")
        del ckpt
        log = Path(RUN_DIR) / "logs" / f"{run_id}.log"
        if not log.exists():
            raise RuntimeError(f"missing named log: {run_id}")
        with open(log, errors="replace") as f:
            if any(bad_log.search(line) for line in f):
                raise RuntimeError(f"forbidden holdout/result reference in log: {run_id}")
        losses.append(loss)
        model_hashes[run_id] = model_hash
        manifest_hashes[run_id] = sha256_file(run / "train_manifest.json")
    spread = max(losses) - min(losses)
    if spread > 2 * TOL + 1e-12:
        raise RuntimeError(f"TRAIN loss spread too wide: {spread}")

    receipt = {
        "version": 1, "status": "train_fleet_passed", "runs": len(losses),
        "validation_authorized": False,
        "train_loss_tolerance": TOL, "train_loss_spread": spread,
        "setup_frozen_hashes_sha256": setup_lock_hash,
        "train_frozen_hashes_sha256": train_lock_hash,
        "predictor_protocol_frozen_hashes_sha256":
            predictor_protocol_id["sha256"],
        "model_set_sha256": hashlib.sha256(
            "".join(model_hashes[k] for k in sorted(model_hashes)).encode()).hexdigest(),
        "model_hashes": {key: model_hashes[key] for key in sorted(model_hashes)},
        "manifest_hashes": {
            key: manifest_hashes[key] for key in sorted(manifest_hashes)},
        "sealed_atime_ns": sealed_stat.st_atime_ns,
        "predeclared_primary_measures": list(PREDECLARED_PRIMARY_MEASURES),
        "remaining_gates": [
            "confirm-v1 predictor implementations and protocol artifacts frozen before caches",
            "all 64 predeclared measure caches",
            "replay, accounting, null, and reliability gates",
        ],
    }
    receipt_path = Path(RUN_DIR) / "train_fleet_receipt.json"
    if receipt_path.exists():
        with open(receipt_path) as f:
            if json.load(f) != receipt:
                raise RuntimeError("TRAIN fleet changed; refusing receipt replacement")
    else:
        write_json(receipt_path, receipt)
    print(f"PASS TRAIN fleet only: 64/64, max deviation <= {TOL:g}, "
          f"spread={spread:.8g}; holdout remains sealed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--freeze-predictor-sources", action="store_true")
    actions.add_argument("--freeze-predictor-protocols", action="store_true")
    actions.add_argument("--check-predictor-sources", action="store_true")
    actions.add_argument("--check-predictors", action="store_true")
    args = p.parse_args()
    if args.freeze:
        freeze()
    elif args.freeze_predictor_sources:
        freeze_predictor_sources()
    elif args.freeze_predictor_protocols:
        freeze_predictor_protocols()
    elif args.check_predictor_sources:
        check_predictor_sources()
        print("predictor source lock passes")
    elif args.check_predictors:
        check_predictor_protocols()
        print("predictor source/protocol locks pass")
    else:
        check()
