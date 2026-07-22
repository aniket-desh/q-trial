"""One-shot sealed scorer for the frozen confirm-v1 zoo."""

import argparse
import gc
import hashlib
import io
import json
import math
import os
import stat
from collections import defaultdict
from pathlib import Path

import torch

import confirm_measures_v1 as confirm
import lock_confirm_v1 as lock
import measures
import replica_common_epiplexity_v1 as replica
from confirm_zoo_v1 import (DATA_DIR, PREDECLARED_PRIMARY_MEASURES, RUN_DIR,
                            main_configs)


ROOT = Path(__file__).resolve().parent
OPEN_RECEIPT = Path(RUN_DIR) / "sealed_open_once_receipt.json"
SCORE_PATH = Path(RUN_DIR) / "sealed_scores_v1.json"
CACHE_NAME = "confirm_measures_v1.json"
ERROR_NAME = "confirm_measure_errors_v1.json"
PER_MODEL = (
    "confirm_v1_frontier_distortion",
    "confirm_v1_spectral_v3_transfer_margin",
)
AXES = ("n_layer", "lr", "total_batch_size", "weight_decay")
DEVICE_BATCH = 8


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mean(values):
    values = tuple(values)
    if not values:
        raise RuntimeError("cannot average an empty scoring unit")
    return sum(values) / len(values)


def _file_id(path):
    path = Path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def _write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


def kendall_tau(a, b):
    """Kendall tau-b, with ties handled independently on each side."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Kendall tau requires equal sequences of length >= 2")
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
    denominator = math.sqrt((concordant + discordant + tied_a)
                            * (concordant + discordant + tied_b))
    return (concordant - discordant) / denominator if denominator else 0.0


def granulated_tau(cells, predictor, loss):
    """Axis-conditional tau on the 16 independent hyperparameter cells."""
    if set(predictor) != set(loss) or set(predictor) != set(cells):
        raise RuntimeError("granulated inputs have different cell coverage")
    per_axis = {}
    for axis in AXES:
        groups = defaultdict(list)
        for cell_id, hparams in cells.items():
            key = tuple(hparams[other] for other in AXES if other != axis)
            groups[key].append(cell_id)
        taus = [kendall_tau([predictor[cell] for cell in group],
                            [loss[cell] for cell in group])
                for group in groups.values() if len(group) > 1]
        if len(taus) != 8 or any(len(group) != 2 for group in groups.values()):
            raise RuntimeError(f"{axis} is not the frozen 2x2x2x2 factorial")
        per_axis[axis] = _mean(taus)
    return per_axis, _mean(per_axis.values())


def _cell_id(config):
    return config["id"].rsplit("_d", 1)[0]


def _grid():
    configs = tuple(main_configs())
    if len(configs) != 64 or len({c["id"] for c in configs}) != 64:
        raise RuntimeError("confirm scorer requires exactly 64 frozen models")
    cells = {}
    for config in configs:
        cell_id = _cell_id(config)
        cells.setdefault(cell_id, {"hparams": config["cell"], "runs": []})
        if cells[cell_id]["hparams"] != config["cell"]:
            raise RuntimeError("a cell contains different hyperparameters")
        cells[cell_id]["runs"].append(config["id"])
    if (len(cells) != 16 or any(len(cell["runs"]) != 4 for cell in cells.values())):
        raise RuntimeError("confirm scorer requires 16 cells with four replicas each")
    return configs, cells


def _per_model_cache_gate(configs):
    if tuple(confirm.PRIMARY_MEASURES) != PER_MODEL:
        raise RuntimeError("confirm-v1 per-model primary declaration changed")
    declared = {item["name"] for item in PREDECLARED_PRIMARY_MEASURES}
    if declared != {*PER_MODEL, replica.MEASURE_NAME}:
        raise RuntimeError("confirm-v1 primary declaration is not exactly 2+1")
    expected = {config["id"] for config in configs}
    paths = tuple(Path(RUN_DIR).glob(f"*/{CACHE_NAME}"))
    got = {path.parent.name for path in paths}
    errors = tuple(Path(RUN_DIR).rglob(ERROR_NAME))
    if got != expected or len(paths) != 64 or errors:
        raise RuntimeError(
            f"per-model cache coverage failed: missing={sorted(expected-got)} "
            f"extra={sorted(got-expected)} errors={[str(x) for x in errors]}")
    diagnostic_names = {name for measure_name in PER_MODEL
                        for name in confirm._DIAGNOSTIC_NAMES[measure_name]}
    values = {}
    cache_ids = {}
    for config in configs:
        run_id = config["id"]
        model_path = Path(config["out_dir"]) / "model.pt"
        confirm.candidate_fleet_gate(model_path)
        path = model_path.parent / CACHE_NAME
        with open(path) as handle:
            cached = json.load(handle)
        context = confirm.measure_context_id(config["data_replica"])
        if (set(cached) != {"version", "model", "context", "values", "seconds",
                            "diagnostics"}
                or cached.get("version") != 1
                or cached.get("model") != confirm.model_content_id(model_path)
                or cached.get("context") != context
                or set(cached.get("values", {})) != set(PER_MODEL)
                or set(cached.get("seconds", {})) != set(PER_MODEL)
                or set(cached.get("diagnostics", {})) != diagnostic_names
                or not all(_finite(value) for value in cached["values"].values())
                or not all(_finite(value) and value >= 0
                           for value in cached["seconds"].values())
                or not all(_finite(value)
                           for value in cached["diagnostics"].values())):
            raise RuntimeError(f"stale or incomplete per-model cache: {run_id}")
        values[run_id] = cached["values"]
        cache_ids[run_id] = _file_id(path)
    return values, cache_ids


def _sealed_metadata():
    manifest_path = Path(DATA_DIR) / "data_manifest.json"
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    info = manifest.get("sealed_validation", {})
    path = Path(DATA_DIR) / info.get("file", "")
    expected_keys = {
        "file", "sha256_at_seal", "bytes", "raw_tokens", "rows",
        "sequence_size", "document_groups", "document_group_set_sha256",
        "mode", "sealed_atime_ns",
    }
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise RuntimeError("sealed holdout metadata is unavailable") from exc
    if (set(info) != expected_keys or path.name != "sealed_holdout.pt"
            or path.parent.resolve() != Path(DATA_DIR).resolve()
            or stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1 or metadata.st_uid != os.geteuid()
            or info.get("mode") != "000" or stat.S_IMODE(metadata.st_mode) != 0
            or metadata.st_size != info.get("bytes")
            or metadata.st_atime_ns != info.get("sealed_atime_ns")
            or info.get("raw_tokens") != 5_000_000
            or info.get("sequence_size") != 2049
            or type(info.get("rows")) is not int or info["rows"] <= 0
            or type(info.get("sha256_at_seal")) is not str
            or len(info["sha256_at_seal"]) != 64):
        raise RuntimeError("sealed holdout metadata, ownership, or atime changed")
    return manifest_path, path, info, metadata


def preflight():
    """Run every immutable TRAIN-side gate without opening the sealed file."""
    if OPEN_RECEIPT.exists() or SCORE_PATH.exists():
        raise RuntimeError("the one-shot sealed scorer was already started")
    if tuple(Path(RUN_DIR).rglob("result.json")):
        raise RuntimeError("forbidden result.json exists in confirm-v1")
    receipt = Path(RUN_DIR) / "train_fleet_receipt.json"
    if not receipt.is_file():
        raise RuntimeError("missing pre-existing 64-model TRAIN fleet receipt")
    lock.check_predictor_sources()
    lock.check_predictor_protocols()
    lock.check()
    configs, cells = _grid()
    values, cache_ids = _per_model_cache_gate(configs)
    pair = replica.cache_gate()
    if (pair.get("version") != replica.VERSION
            or pair.get("measure") != replica.MEASURE_NAME
            or set(pair.get("cells", {})) != set(cells)):
        raise RuntimeError("replica-common cache is not the exact 16-cell design")
    manifest_path, sealed_path, sealed_info, sealed_stat = _sealed_metadata()
    context = {
        "version": 1, "scope": "confirm-v1-sealed-score-preflight",
        "setup_lock": _file_id(lock.SETUP_LOCK),
        "train_lock": _file_id(lock.TRAIN_LOCK),
        "predictor_source_lock": _file_id(lock.PREDICTOR_SOURCE_LOCK),
        "predictor_protocol_lock": _file_id(lock.PREDICTOR_PROTOCOL_LOCK),
        "train_fleet_receipt": _file_id(receipt),
        "data_manifest": _file_id(manifest_path),
        "per_model_caches": cache_ids,
        "pair_cache_gate_sha256": hashlib.sha256(json.dumps(
            pair, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "sealed_before_open": {
            "path": str(sealed_path), "device": sealed_stat.st_dev,
            "inode": sealed_stat.st_ino, "size": sealed_stat.st_size,
            "mode": stat.S_IMODE(sealed_stat.st_mode),
            "atime_ns": sealed_stat.st_atime_ns,
        },
        "predeclared_primary_measures": list(PREDECLARED_PRIMARY_MEASURES),
    }
    return configs, cells, values, pair, sealed_path, sealed_info, context


def postflight(context, configs, values, pair, sealed_path):
    """Recheck immutable inputs after evaluation; authorized atime change is omitted."""
    if tuple(Path(RUN_DIR).rglob("result.json")):
        raise RuntimeError("forbidden result.json appeared during sealed scoring")
    lock.check_predictor_sources()
    lock.check_predictor_protocols()
    current_values, cache_ids = _per_model_cache_gate(configs)
    current_pair = replica.cache_gate()
    current = {
        "setup_lock": _file_id(lock.SETUP_LOCK),
        "train_lock": _file_id(lock.TRAIN_LOCK),
        "predictor_source_lock": _file_id(lock.PREDICTOR_SOURCE_LOCK),
        "predictor_protocol_lock": _file_id(lock.PREDICTOR_PROTOCOL_LOCK),
        "train_fleet_receipt": _file_id(
            Path(RUN_DIR) / "train_fleet_receipt.json"),
        "data_manifest": _file_id(Path(DATA_DIR) / "data_manifest.json"),
        "per_model_caches": cache_ids,
        "pair_cache_gate_sha256": hashlib.sha256(json.dumps(
            current_pair, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    before = context["sealed_before_open"]
    sealed = Path(sealed_path).lstat()
    if (current != {key: context[key] for key in current}
            or current_values != values or current_pair != pair
            or (sealed.st_dev, sealed.st_ino, sealed.st_size,
                stat.S_IMODE(sealed.st_mode))
            != (before["device"], before["inode"], before["size"], 0)):
        raise RuntimeError("immutable confirm-v1 context changed during scoring")
    return {"version": 1, "immutable_context_unchanged": True,
            "sealed_atime_excluded_after_authorized_open": True}


def _decode_sealed(blob, info):
    payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if (set(payload) != {"chunks", "valid_counts", "batch_size", "sequence_size"}
            or payload["batch_size"] != 16
            or payload["sequence_size"] != info["sequence_size"]
            or not isinstance(payload["chunks"], list)
            or not isinstance(payload["valid_counts"], list)
            or len(payload["chunks"]) != len(payload["valid_counts"])):
        raise RuntimeError("sealed holdout serialization is malformed")
    rows = []
    for chunk, count in zip(payload["chunks"], payload["valid_counts"]):
        if (not isinstance(chunk, torch.Tensor) or chunk.dtype != torch.uint16
                or tuple(chunk.shape) != (16 * info["sequence_size"],)
                or type(count) is not int or not 1 <= count <= 16):
            raise RuntimeError("sealed holdout chunk is malformed")
        rows.append(chunk.view(16, info["sequence_size"])[:count])
    rows = torch.cat(rows).long()
    if tuple(rows.shape) != (info["rows"], info["sequence_size"]):
        raise RuntimeError("sealed holdout row accounting changed")
    return rows


def _open_sealed_once(path, info, before):
    """Read one validated inode through one file descriptor, then reseal it."""
    current = Path(path).lstat()
    if ((current.st_dev, current.st_ino, current.st_size,
         stat.S_IMODE(current.st_mode), current.st_atime_ns)
            != (before["device"], before["inode"], before["size"], 0,
                before["atime_ns"])):
        raise RuntimeError("sealed metadata changed immediately before open")
    os.chmod(path, stat.S_IRUSR)
    fd = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(
            os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        opened = os.fstat(fd)
        if ((opened.st_dev, opened.st_ino, opened.st_size)
                != (before["device"], before["inode"], before["size"])):
            raise RuntimeError("sealed inode changed at open")
        with os.fdopen(fd, "rb") as handle:
            fd = None
            blob = handle.read()
    finally:
        if fd is not None:
            os.close(fd)
        os.chmod(path, 0)
    if len(blob) != info["bytes"]:
        raise RuntimeError("sealed byte count changed")
    digest = hashlib.sha256(blob).hexdigest()
    if digest != info["sha256_at_seal"]:
        raise RuntimeError("sealed content hash changed")
    return _decode_sealed(blob, info), digest


@torch.no_grad()
def _validation_loss(model_path, rows, expected_model):
    if confirm.model_content_id(model_path) != expected_model:
        raise RuntimeError(f"model changed after preflight: {model_path}")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False,
                      mmap=True)
    model = torch.compile(measures.load_model(ckpt), dynamic=False)
    total, count = 0.0, 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(rows), DEVICE_BATCH):
            batch = rows[start:start + DEVICE_BATCH].cuda(non_blocking=True)
            total += model(batch[:, :-1], batch[:, 1:],
                           loss_reduction="sum").item()
            count += batch[:, 1:].numel()
    value = total / count
    if not math.isfinite(value) or count != rows.shape[0] * (rows.shape[1] - 1):
        raise RuntimeError(f"non-finite or incomplete sealed loss: {model_path}")
    del model, ckpt
    gc.collect()
    torch.cuda.empty_cache()
    return value


def _score(configs, cells, measures_by_run, pair, losses):
    if set(losses) != {config["id"] for config in configs}:
        raise RuntimeError("sealed losses do not cover the exact 64-model fleet")
    cell_loss = {cell_id: _mean(losses[run_id] for run_id in cell["runs"])
                 for cell_id, cell in cells.items()}
    cell_hparams = {cell_id: {axis: cell["hparams"][axis] for axis in AXES}
                    for cell_id, cell in cells.items()}
    results = {}
    for name in PER_MODEL:
        predictor = {config["id"]: measures_by_run[config["id"]][name]
                     for config in configs}
        cell_predictor = {
            cell_id: _mean(predictor[run_id] for run_id in cell["runs"])
            for cell_id, cell in cells.items()}
        per_axis, granulated = granulated_tau(
            cell_hparams, cell_predictor, cell_loss)
        results[name] = {
            "direction": "higher_predicts_higher_loss", "kendall_units": 64,
            "kendall_tau": kendall_tau(
                [predictor[config["id"]] for config in configs],
                [losses[config["id"]] for config in configs]),
            "cell_mean_kendall_tau": kendall_tau(
                [cell_predictor[cell_id] for cell_id in sorted(cells)],
                [cell_loss[cell_id] for cell_id in sorted(cells)]),
            "granulated_units": 16, "granulated_tau": granulated,
            "granulated_per_axis": per_axis,
        }
    pair_predictor = {cell_id: -pair["cells"][cell_id]["value"]
                      for cell_id in cells}
    per_axis, granulated = granulated_tau(cell_hparams, pair_predictor, cell_loss)
    results[replica.MEASURE_NAME] = {
        "direction": "negated_higher_savings_predicts_lower_loss",
        "kendall_units": 16,
        "kendall_tau": kendall_tau(
            [pair_predictor[cell_id] for cell_id in sorted(cells)],
            [cell_loss[cell_id] for cell_id in sorted(cells)]),
        "granulated_units": 16, "granulated_tau": granulated,
        "granulated_per_axis": per_axis,
    }
    if not all(_finite(value) for result in results.values()
               for key, value in result.items()
               if key.endswith("tau") and not isinstance(value, dict)):
        raise RuntimeError("non-finite confirm-v1 score")
    return results, cell_loss


def score_once():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "1", "2", "3"}:
        raise RuntimeError("sealed scoring requires one explicit physical GPU 0..3")
    (configs, cells, measures_by_run, pair, sealed_path, sealed_info,
     context) = preflight()
    _write_json(OPEN_RECEIPT, {
        "version": 1, "status": "sealed_open_authorized_once",
        "preflight": context,
    }, exclusive=True)
    rows, sealed_hash = _open_sealed_once(
        sealed_path, sealed_info, context["sealed_before_open"])
    losses = {}
    model_ids = {config["id"]: confirm.model_content_id(
        Path(config["out_dir"]) / "model.pt") for config in configs}
    for index, config in enumerate(configs, 1):
        model_path = Path(config["out_dir"]) / "model.pt"
        losses[config["id"]] = _validation_loss(
            model_path, rows, model_ids[config["id"]])
        print(f"sealed evaluation {index}/64 {config['id']}", flush=True)
    results, cell_loss = _score(configs, cells, measures_by_run, pair, losses)
    post = postflight(context, configs, measures_by_run, pair, sealed_path)
    output = {
        "version": 1, "status": "complete", "preflight": context,
        "postflight": post,
        "open_receipt": _file_id(OPEN_RECEIPT), "sealed_sha256": sealed_hash,
        "validation": {
            "models": losses, "cell_means": cell_loss,
            "tokens_per_model": rows.shape[0] * (rows.shape[1] - 1),
        },
        "measures": results,
    }
    _write_json(SCORE_PATH, output, exclusive=True)
    print("\nmeasure\tunits\ttau\tgranulated")
    for name, result in results.items():
        print(f"{name}\t{result['kendall_units']}\t"
              f"{result['kendall_tau']:.4f}\t{result['granulated_tau']:.4f}")
    print(f"saved {SCORE_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check-ready", action="store_true")
    actions.add_argument("--open-sealed-once", action="store_true")
    args = parser.parse_args()
    if args.check_ready:
        preflight()
        print("PASS: confirm-v1 is ready; sealed holdout remains unopened")
    else:
        score_once()
