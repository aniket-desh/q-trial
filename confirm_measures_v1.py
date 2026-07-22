"""Own-shard TRAIN-only wrappers for the frozen confirm-v1 measures."""

import argparse
import hashlib
import json
import math
import os
import sys
import threading

import torch

import measures as m
from confirm_zoo_v1 import (DATA_DIR, PREDECLARED_PRIMARY_MEASURES, main_configs,
                            pilot_configs)


ROOT = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_ROOT = os.path.join(ROOT, "anchors", "confirm_v1")
PRIMARY_MEASURES = (
    "confirm_v1_frontier_distortion",
    "confirm_v1_spectral_v3_transfer_margin",
)

_ACTIVE = False
_SCOPE_LOCK = threading.Lock()
_FRONTIER_CACHE = {}
_SPECTRAL_CACHE = {}
_PATCH_CACHE = {}
_MODEL_ID_CACHE = {}
_PILOT_GATE_CACHE = {}
_PILOT_CONTEXT_CACHE = None
_PILOT_CONTEXT_SIGNATURE = None
_TRAIN_RECEIPT_CACHE = None
_PREDICTOR_LOCK_CACHE = None


def _file_id(path):
    stat = os.stat(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return {"size": stat.st_size, "sha256": h.hexdigest()}


def model_content_id(path):
    path = os.path.abspath(path)
    signature = _path_signature(path)
    cached = _MODEL_ID_CACHE.get(path)
    if cached is None or cached[0] != signature:
        cached = (signature, _file_id(path))
        _MODEL_ID_CACHE[path] = cached
    return cached[1]


def train_path(data_replica):
    if data_replica not in (0, 1):
        raise ValueError("confirm-v1 data replica must be 0 or 1")
    return os.path.abspath(os.path.join(DATA_DIR, f"train_d{data_replica}.pt"))


def pilot_paths(data_replica):
    paths = tuple(os.path.abspath(os.path.join(c["out_dir"], "model.pt"))
                  for c in pilot_configs() if c["data_replica"] == data_replica)
    if len(paths) != 2 or any(f"_d{data_replica}_s{s}" not in path
                              for s, path in enumerate(paths)):
        raise RuntimeError("confirm-v1 pilot anchor grid changed")
    return paths


def _path_signature(path):
    stat = os.stat(path)
    return (os.path.realpath(path), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _sha256_text(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _pilot_gate(data_replica):
    """Validate both excluded calibration anchors against their TRAIN manifests."""
    if data_replica not in (0, 1):
        raise ValueError("confirm-v1 data replica must be 0 or 1")
    configs = tuple(c for c in pilot_configs()
                    if c["data_replica"] == data_replica)
    if (len(configs) != 2 or tuple(c["init_replica"] for c in configs) != (0, 1)
            or any(c["excluded"] is not True
                   or os.path.realpath(c["input_bin"]) != os.path.realpath(
                       train_path(data_replica)) for c in configs)):
        raise RuntimeError("confirm-v1 pilot grid is not the frozen 2x2 design")

    root = os.path.realpath(ROOT)
    train = train_path(data_replica)
    data_manifest_path = os.path.join(root, "data", "confirm_v1",
                                      "train_data_manifest.json")
    train_lock_path = os.path.join(root, "runs", "confirm_v1",
                                   "train_frozen_hashes.json")
    files = [train, data_manifest_path, train_lock_path,
             *(os.path.join(root, name) for name in
               ("confirm_zoo_v1.py", "train_confirm_v1.py", "train_common.py"))]
    for c in configs:
        files.extend((os.path.join(c["out_dir"], "train_manifest.json"),
                      os.path.join(c["out_dir"], "model.pt")))
    signature = tuple(_path_signature(path) for path in files)
    cached = _PILOT_GATE_CACHE.get(data_replica)
    if cached is not None and cached[0] == signature:
        return cached[1]

    with open(data_manifest_path) as f:
        data_manifest = json.load(f)
    train_id = _file_id(train)
    data_manifest_id = _file_id(data_manifest_path)
    shard = next((item for item in data_manifest.get("train_shards", ())
                  if item.get("replica") == data_replica), None)
    if (shard is None or shard.get("rows") != 7200
            or shard.get("sequence_size") != 2049
            or train_id["sha256"] != shard.get("sha256")):
        raise RuntimeError("confirm-v1 pilot TRAIN shard is stale or invalid")

    with open(train_lock_path) as f:
        train_lock = json.load(f)
    frozen_files = {
        "confirm_zoo_v1.py", "train_confirm_v1.py", "train_common.py",
        "data/confirm_v1/train_data_manifest.json",
        "data/confirm_v1/train_d0.pt", "data/confirm_v1/train_d1.pt",
    }
    if (train_lock.get("version") != 1
            or train_lock.get("scope") != "TRAIN-only"
            or set(train_lock.get("files", ())) != frozen_files
            or train_lock.get("grid_ids") != [c["id"] for c in main_configs()]):
        raise RuntimeError("confirm-v1 pilot TRAIN lock is invalid")
    for rel in ("confirm_zoo_v1.py", "train_confirm_v1.py", "train_common.py",
                "data/confirm_v1/train_data_manifest.json",
                f"data/confirm_v1/train_d{data_replica}.pt"):
        actual = (train_id if rel.endswith(f"train_d{data_replica}.pt")
                  else data_manifest_id if rel.endswith("train_data_manifest.json")
                  else _file_id(os.path.join(root, rel)))
        if train_lock["files"].get(rel) != actual["sha256"]:
            raise RuntimeError(f"confirm-v1 pilot TRAIN lock is stale: {rel}")
    train_lock_id = _file_id(train_lock_path)
    train_lock_hash = train_lock_id["sha256"]

    manifest_keys = {
        "version", "id", "hparams", "excluded_pilot", "train_loss",
        "target_train_loss", "loss_tolerance", "schedule_epochs",
        "hard_ceiling_epochs", "lr_floor", "steps_per_epoch", "bracket",
        "replay", "data", "train_frozen_hashes_sha256", "model_sha256",
        "wall_seconds",
    }
    pilot_ids = []
    for c in configs:
        run_dir = os.path.realpath(c["out_dir"])
        expected_dir = os.path.realpath(os.path.join(
            root, "runs", "confirm_v1", c["id"]))
        if run_dir != expected_dir:
            raise RuntimeError("confirm-v1 pilot escaped its frozen run directory")
        manifest_path = os.path.join(run_dir, "train_manifest.json")
        model_path = os.path.join(run_dir, "model.pt")
        with open(manifest_path) as f:
            manifest = json.load(f)
        h = c["cell"]
        wanted_hparams = {
            "n_layer": h["n_layer"], "n_head": h["n_head"],
            "n_embd": h["n_embd"], "lr": h["lr"],
            "total_batch_size": h["total_batch_size"],
            "weight_decay": h["weight_decay"], "seed": c["init_seed"],
            "loader_seed": c["loader_seed"], "data_replica": data_replica,
            "init_replica": c["init_replica"],
        }
        expected_steps = shard["rows"] * (shard["sequence_size"] - 1)
        if expected_steps % h["total_batch_size"]:
            raise RuntimeError("confirm-v1 pilot TRAIN horizon is not integral")
        expected_steps //= h["total_batch_size"]
        bracket, replay = manifest.get("bracket", {}), manifest.get("replay", {})
        loss, wall = manifest.get("train_loss"), manifest.get("wall_seconds")
        fixed = (
            set(manifest) == manifest_keys
            and manifest.get("version") == 1 and manifest.get("id") == c["id"]
            and manifest.get("excluded_pilot") is True
            and manifest.get("hparams") == wanted_hparams
            and manifest.get("target_train_loss") == 3.0
            and manifest.get("loss_tolerance") == 2e-4
            and manifest.get("schedule_epochs") == 32
            and manifest.get("hard_ceiling_epochs") == 64
            and manifest.get("lr_floor") == 0.08
            and manifest.get("steps_per_epoch") == expected_steps
            and set(bracket) == {"step", "upper_ce", "lower_ce", "alpha"}
            and type(bracket.get("step")) is int
            and 1 <= bracket["step"] <= 64 * expected_steps
            and _finite_number(bracket.get("upper_ce"))
            and bracket.get("upper_ce", -math.inf) > 3.0
            and _finite_number(bracket.get("lower_ce"))
            and bracket.get("lower_ce", math.inf) <= 3.0
            and _finite_number(bracket.get("alpha"))
            and 0.0 <= bracket["alpha"] <= 1.0
            and set(replay) == {"tolerance", "coarse_error", "upper_error",
                                "lower_error"}
            and replay.get("tolerance") == 1e-5
            and all(_finite_number(replay.get(key)) and replay[key] >= 0
                    and replay[key] <= replay["tolerance"]
                    for key in ("coarse_error", "upper_error", "lower_error"))
            and manifest.get("data") == {
                "replica": data_replica, "sha256": shard["sha256"],
                "rows": shard["rows"]}
            and manifest.get("train_frozen_hashes_sha256") == train_lock_hash
            and _finite_number(loss)
            and abs(loss - 3.0) <= 2e-4
            and _finite_number(wall) and wall >= 0
        )
        model_id = _file_id(model_path)
        if not fixed or manifest.get("model_sha256") != model_id["sha256"]:
            raise RuntimeError(f"confirm-v1 pilot manifest mismatch: {c['id']}")
        pilot_ids.append({
            "id": c["id"], "data_replica": data_replica,
            "init_replica": c["init_replica"], "train_loss": loss,
            "manifest": _file_id(manifest_path), "model": model_id,
        })

    identity = {
        "version": 1, "data_replica": data_replica,
        "train": train_id, "train_lock": train_lock_id,
        "train_manifest": data_manifest_id,
        "excluded_pilots": pilot_ids,
    }
    _PILOT_GATE_CACHE[data_replica] = (signature, identity)
    return identity


def _artifact_paths(data_replica):
    root = os.path.join(ARTIFACT_ROOT, f"d{data_replica}")
    return {
        "root": root,
        "frontier": os.path.join(root, "functional_frontier_v1.pt"),
        "spectral_v1": os.path.join(root, "spectral_epiplexity_v1_rejected.pt"),
        "spectral_v2": os.path.join(root, "spectral_epiplexity_v2_heuristic.pt"),
        "spectral_v3": os.path.join(root, "spectral_transfer_margin_v3.pt"),
        "receiver": os.path.join(root, "functional_patch_receiver_v1.pt"),
        "patch": os.path.join(root, "functional_patch_v1.pt"),
    }


def _observer_pool_indices(data_replica):
    path = os.path.join(ROOT, "data", "confirm_v1", "train_data_manifest.json")
    with open(path) as f:
        manifest = json.load(f)
    shard = next((item for item in manifest.get("train_shards", ())
                  if item.get("replica") == data_replica), None)
    pools = shard.get("measure_pools", ()) if shard else ()
    if [pool.get("name") for pool in pools] != ["A", "B", "E"]:
        raise RuntimeError("confirm-v1 observer pools are missing or out of order")
    indices, covered = {}, set()
    for pool in pools:
        start, stop = pool.get("row_start"), pool.get("row_stop")
        observer, patch = pool.get("observer_rows"), pool.get("patch_rows")
        if (not isinstance(start, int) or not isinstance(stop, int)
                or stop - start != pool.get("rows") or pool.get("rows") != 2400
                or not isinstance(observer, list) or len(observer) != m.RCT_ROWS
                or len(set(observer)) != len(observer)
                or any(not start <= index < stop for index in observer)
                or not isinstance(patch, list) or len(patch) != m.PC_FOLD_ROWS
                or len(set(patch)) != len(patch)
                or any(not start <= index < stop for index in patch)
                or pool.get("document_groups", 0) <= 0
                or len(pool.get("document_group_set_sha256", "")) != 64):
            raise RuntimeError(f"invalid confirm-v1 observer pool: {pool.get('name')}")
        if covered.intersection(range(start, stop)):
            raise RuntimeError("confirm-v1 observer pool ranges overlap")
        covered.update(range(start, stop))
        indices[pool["name"]] = {
            "observer": torch.tensor(observer, dtype=torch.long),
            "patch": torch.tensor(patch, dtype=torch.long),
            "range": (start, stop),
        }
    if covered != set(range(7200)):
        raise RuntimeError("confirm-v1 observer pools do not partition TRAIN")
    return indices


def _static_path_gate(data_replica):
    train = train_path(data_replica)
    anchors = pilot_paths(data_replica)
    artifacts = _artifact_paths(data_replica)
    expected_data = os.path.realpath(os.path.join(
        ROOT, "data", "confirm_v1", f"train_d{data_replica}.pt"))
    if os.path.realpath(train) != expected_data:
        raise RuntimeError("confirm-v1 TRAIN path escaped its frozen data directory")
    run_root = os.path.realpath(os.path.join(ROOT, "runs", "confirm_v1")) + os.sep
    if any(not os.path.realpath(path).startswith(run_root) for path in anchors):
        raise RuntimeError("confirm-v1 pilot anchor escaped its frozen run directory")
    artifact_root = os.path.realpath(ARTIFACT_ROOT) + os.sep
    if any(key != "root" and not os.path.realpath(path).startswith(artifact_root)
           for key, path in artifacts.items()):
        raise RuntimeError("confirm-v1 artifact escaped its private namespace")
    pool_manifest = os.path.join(ROOT, "data", "confirm_v1",
                                 "train_data_manifest.json")
    declared = (train, pool_manifest, *anchors, *artifacts.values(),
                "confirm_frontier_trace_v1.pt", "confirm_frontier_paths_v1",
                "confirm_spectral_stats_v1", "confirm_spectral_stats_v3",
                "confirm_patch_paths_v1", "confirm_patch_summary_v1.pt")
    forbidden = ("fineweb_train.pt", "sealed_holdout", "result.json")
    if any(token in str(value) for token in forbidden for value in declared):
        raise RuntimeError("confirm-v1 path gate found a forbidden legacy/holdout path")
    return {"train": train, "pool_manifest": pool_manifest,
            "anchors": anchors, **artifacts}


def checkpoint_data_replica(ckpt):
    if ckpt.get("confirm_protocol") != 1:
        raise RuntimeError("checkpoint is not from confirm-v1")
    replica = ckpt.get("hparams", {}).get("data_replica")
    if replica not in (0, 1):
        raise RuntimeError("confirm-v1 checkpoint has no valid data replica")
    model_path = os.path.abspath(ckpt.get("_model_path", ""))
    run_root = os.path.realpath(os.path.join(ROOT, "runs", "confirm_v1")) + os.sep
    if not model_path or not os.path.realpath(model_path).startswith(run_root):
        raise RuntimeError("confirm-v1 checkpoint escaped its frozen run directory")
    configs = pilot_configs() if ckpt.get("excluded_pilot") else main_configs()
    expected = next((c for c in configs
                     if c["id"] == os.path.basename(os.path.dirname(model_path))), None)
    if (expected is None or expected["data_replica"] != replica
            or model_path != os.path.abspath(os.path.join(expected["out_dir"], "model.pt"))):
        raise RuntimeError("checkpoint path disagrees with the frozen confirm grid")
    return replica


def _guard_train_path(path, expected):
    if os.path.realpath(os.fspath(path)) != os.path.realpath(expected):
        raise RuntimeError(f"confirm-v1 blocked non-own TRAIN read: {path}")


class _Scope:
    """Single-process, non-reentrant override of frozen data/artifact globals."""

    _CONSTANTS = (
        "RCT_ANCHORS", "FRT_PROTOCOL_PATH", "FRT_TRACE_FILENAME",
        "FRT_FRAGMENT_DIR", "SP_PROTOCOL_PATH", "SP2_PROTOCOL_PATH",
        "SP3_PROTOCOL_PATH",
        "PC_RECEIVER_PATH", "PC_PROTOCOL_PATH", "PC_FRAGMENT_DIR",
        "PC_SUMMARY_FILENAME",
    )
    _FUNCTIONS = ("load_all_seqs", "DataLoader", "_fr_rows", "_sp_rows",
                  "_pc_rows", "_sp_reservoir_path", "_sp2_reservoir_path",
                  "_sp_stats_path", "_sp2_stats_path")
    _DICT_CACHES = ("_FRT_CACHE", "_SP_CACHE", "_SP2_CACHE", "_SP3_CACHE",
                    "_PC_CACHE")

    def __init__(self, data_replica):
        self.data_replica = data_replica
        self.paths = _static_path_gate(data_replica)
        self.saved = {}
        self.saved_caches = {}
        self.acquired = False

    def __enter__(self):
        global _ACTIVE
        if not _SCOPE_LOCK.acquire(blocking=False):
            raise RuntimeError("confirm-v1 scope is non-reentrant and single-process")
        self.acquired = True
        if _ACTIVE:
            _SCOPE_LOCK.release()
            self.acquired = False
            raise RuntimeError("confirm-v1 scope state is inconsistent")
        _ACTIVE = True
        try:
            self.saved["TRAIN_FILE"] = m.paths.TRAIN_FILE
            for name in self._CONSTANTS + self._FUNCTIONS:
                self.saved[name] = getattr(m, name)
            for name in self._DICT_CACHES:
                cache = getattr(m, name)
                self.saved_caches[name] = dict(cache)
                cache.clear()
            self.saved["_PC_ROWS_CACHE"] = m._PC_ROWS_CACHE
            self.saved["_PC_TRAIN_TOKENS"] = m._PC_TRAIN_TOKENS
            m._PC_ROWS_CACHE = None
            m._PC_TRAIN_TOKENS = None

            expected = self.paths["train"]
            original_load = self.saved["load_all_seqs"]
            original_loader = self.saved["DataLoader"]

            def guarded_load(path, *args, **kwargs):
                _guard_train_path(path, expected)
                return original_load(path, *args, **kwargs)

            def guarded_loader(path, *args, **kwargs):
                _guard_train_path(path, expected)
                return original_loader(path, *args, **kwargs)

            d = self.data_replica
            root = self.paths["root"]
            selected = None
            patch_selected = None

            def observer_rows():
                nonlocal selected
                if selected is None:
                    rows = guarded_load(expected, m.SEQ_LEN)
                    if tuple(rows.shape) != (7200, m.SEQ_LEN + 1):
                        raise RuntimeError("confirm-v1 TRAIN shard has the wrong shape")
                    indices = _observer_pool_indices(d)
                    selected = tuple(
                        rows[indices[name]["observer"], :m.RCT_LEN].contiguous()
                        for name in ("A", "B", "E"))
                return selected

            def frontier_rows():
                a, b, _ = observer_rows()
                return a, b

            def spectral_rows():
                return observer_rows()

            def patch_rows():
                nonlocal patch_selected
                if patch_selected is None:
                    rows = guarded_load(expected, m.PC_LEN)
                    factor = m.SEQ_LEN // m.PC_LEN
                    if tuple(rows.shape) != (7200 * factor, m.PC_LEN + 1):
                        raise RuntimeError("confirm-v1 split TRAIN shard has wrong shape")
                    indices = _observer_pool_indices(d)
                    a = rows[indices["A"]["patch"]].contiguous()
                    b = rows[indices["B"]["patch"]].contiguous()
                    start, stop = indices["E"]["range"]
                    base = torch.arange(start, stop)
                    e_ids = torch.cat([offset * 7200 + base for offset in range(factor)])
                    e = rows[e_ids]
                    receiver_count = len(rows) - len(a) - len(b)
                    repeats = (receiver_count + len(e) - 1) // len(e)
                    receiver = e.repeat((repeats, 1))[:receiver_count].contiguous()
                    patch_selected = (a, b, receiver)
                    m._PC_ROWS_CACHE = patch_selected
                    m._PC_TRAIN_TOKENS = rows.numel()
                return patch_selected

            def reservoir_v1(ckpt, seed):
                vocab = ckpt["config"]["vocab_size"]
                return os.path.join(root, f"spectral_reservoir_v1_s{seed}_v{vocab}.pt")

            def reservoir_v2(ckpt, seed):
                vocab = ckpt["config"]["vocab_size"]
                return os.path.join(root, f"spectral_reservoir_v3_s{seed}_v{vocab}.pt")

            def stats_v1(ckpt, seed):
                return os.path.join(m._fr_run_dir(ckpt),
                                    f"confirm_spectral_stats_v1_d{d}_s{seed}.pt")

            def stats_v2(ckpt, seed):
                return os.path.join(m._fr_run_dir(ckpt),
                                    f"confirm_spectral_stats_v3_d{d}_s{seed}.pt")

            m.paths.TRAIN_FILE = expected
            m.RCT_ANCHORS = self.paths["anchors"]
            m.FRT_PROTOCOL_PATH = self.paths["frontier"]
            m.FRT_TRACE_FILENAME = f"confirm_frontier_trace_v1_d{d}.pt"
            m.FRT_FRAGMENT_DIR = f"confirm_frontier_paths_v1_d{d}"
            m.SP_PROTOCOL_PATH = self.paths["spectral_v1"]
            m.SP2_PROTOCOL_PATH = self.paths["spectral_v2"]
            m.SP3_PROTOCOL_PATH = self.paths["spectral_v3"]
            m.PC_RECEIVER_PATH = self.paths["receiver"]
            m.PC_PROTOCOL_PATH = self.paths["patch"]
            m.PC_FRAGMENT_DIR = f"confirm_patch_paths_v1_d{d}"
            m.PC_SUMMARY_FILENAME = f"confirm_patch_summary_v1_d{d}.pt"
            m.load_all_seqs = guarded_load
            m.DataLoader = guarded_loader
            m._fr_rows = frontier_rows
            m._sp_rows = spectral_rows
            m._pc_rows = patch_rows
            m._sp_reservoir_path = reservoir_v1
            m._sp2_reservoir_path = reservoir_v2
            m._sp_stats_path = stats_v1
            m._sp2_stats_path = stats_v2
            _guard_train_path(m.paths.TRAIN_FILE, expected)
            return self
        except Exception:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc, traceback):
        global _ACTIVE
        try:
            if "TRAIN_FILE" in self.saved:
                m.paths.TRAIN_FILE = self.saved["TRAIN_FILE"]
                for name in self._CONSTANTS + self._FUNCTIONS:
                    setattr(m, name, self.saved[name])
                for name in self._DICT_CACHES:
                    cache = getattr(m, name)
                    cache.clear()
                    cache.update(self.saved_caches[name])
                m._PC_ROWS_CACHE = self.saved["_PC_ROWS_CACHE"]
                m._PC_TRAIN_TOKENS = self.saved["_PC_TRAIN_TOKENS"]
        finally:
            _ACTIVE = False
            if self.acquired:
                _SCOPE_LOCK.release()
                self.acquired = False
        return False


def _scope(data_replica):
    return _Scope(data_replica)


def _stamp(path, operation, data_replica):
    pilot_gate = _pilot_gate(data_replica)
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    paths = _static_path_gate(data_replica)
    identity = {
        "version": 1, "operation": operation, "data_replica": data_replica,
        "train_id": m._file_id(paths["train"]),
        "pilot_anchor_ids": tuple(m._file_id(p) for p in paths["anchors"]),
        "pilot_gate": pilot_gate,
        "pool_manifest": _file_id(paths["pool_manifest"]),
        "base_measures": _file_id(m.__file__), "wrapper": _file_id(__file__),
        "own_shard_only": True,
    }
    old = artifact.get("confirm_v1")
    if old is not None and old != identity:
        raise RuntimeError(f"refusing to replace mismatched confirm stamp in {path}")
    artifact["confirm_v1"] = identity
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, path)


def _gate_stamp(path, operation, data_replica):
    pilot_gate = _pilot_gate(data_replica)
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    paths = _static_path_gate(data_replica)
    expected = {
        "version": 1, "operation": operation, "data_replica": data_replica,
        "train_id": m._file_id(paths["train"]),
        "pilot_anchor_ids": tuple(m._file_id(p) for p in paths["anchors"]),
        "pilot_gate": pilot_gate,
        "pool_manifest": _file_id(paths["pool_manifest"]),
        "base_measures": _file_id(m.__file__), "wrapper": _file_id(__file__),
        "own_shard_only": True,
    }
    if artifact.get("confirm_v1") != expected:
        raise RuntimeError(f"missing/stale confirm-v1 stamp in {path}")
    return artifact


def build_frontier_protocol(data_replica, worker=0, workers=1,
                            traces_only=False, finalize=False):
    _pilot_gate(data_replica)
    with _scope(data_replica) as scope:
        m.build_frontier_protocol(worker, workers, traces_only, finalize)
        if (finalize or workers == 1) and not traces_only:
            _stamp(scope.paths["frontier"], "confirm_v1_functional_frontier_v1",
                   data_replica)


def _spectral_v3_config():
    return m._sp3_config()


@torch.no_grad()
def _spectral_v3_candidate(stats, reservoir, source, mode, width):
    answer = m._sp3_candidate(stats, reservoir, source, mode, width)
    return {**answer, "L0_audit": answer["empty_audit_bits"]}


def _spectral_v3_select(candidates):
    return m._sp3_select(candidates)


def _spectral_v3_cell(stats, reservoir, source, mode):
    candidates = [_spectral_v3_candidate(stats, reservoir, source, mode, width)
                  for width in (0, *m.SP_WIDTHS)]
    return _spectral_v3_select(candidates)


def _spectral_v3_summary(ckpt, uY):
    return _spectral_v3_map(m._sp3_model_summary(ckpt, uY))


def _spectral_v3_map(summary):
    answer = {
        "spectral_v3_negative_transfer_margin":
            summary["spectral_v3_matched_margin"],
        "spectral_v3_transfer_margin": summary["matched_gain"],
        "spectral_v3_seed_delta": summary["spectral_v3_seed_delta"],
        "spectral_v3_fold_delta": summary["spectral_v3_fold_delta"],
        "spectral_v3_selected_free_energy_ratio":
            summary["spectral_v3_source_selected_ratio"],
        "spectral_v3_selected_epiplexity_ratio":
            summary["spectral_v3_epiplexity_ratio"],
        "spectral_v3_selected_residual_ratio":
            summary["spectral_v3_residual_ratio"],
        "spectral_v3_selected_null_gain": summary["spectral_v3_null_gain"],
        "spectral_v3_dark_room_energy": summary["spectral_v3_dark_room_energy"],
        "spectral_v3_stat_mse_error": summary["spectral_v3_stat_mse_error"],
        "spectral_v3_packet_bits": summary["spectral_v3_packet_bits"],
        "selected_widths": summary["selected_widths_diagnostic"],
    }
    answer.update({f"spectral_v3_margin_w{width}": value for width, value in
                   summary["matched_gain_by_width"].items()})
    return answer


def _spectral_v3_unit_gates():
    return m._sp3_unit_gates()


def _spectral_v3_protocol(path):
    if os.path.realpath(path) != os.path.realpath(m.SP3_PROTOCOL_PATH):
        raise RuntimeError("confirm spectral v3 protocol path escaped its scope")
    return m._sp3_protocol()


def _spectral_v3_accept(summary):
    if summary["spectral_v3_transfer_margin"] < m.SP_ALIGNED_GAIN_MIN:
        raise RuntimeError("confirm spectral v3 transfer margin failed")
    if abs(summary["spectral_v3_seed_delta"]) > m.SP_SEED_DELTA_MAX:
        raise RuntimeError("confirm spectral v3 seed instability")
    if abs(summary["spectral_v3_fold_delta"]) > m.SP_FOLD_DELTA_MAX:
        raise RuntimeError("confirm spectral v3 fold instability")
    if summary["spectral_v3_stat_mse_error"] > m.SP_STAT_ERROR_MAX:
        raise RuntimeError("confirm spectral v3 stat replay failed")


def build_spectral_v3_protocol(data_replica):
    _pilot_gate(data_replica)
    with _scope(data_replica) as scope:
        m.build_spectral_v3_protocol()
        protocol = _spectral_v3_protocol(scope.paths["spectral_v3"])
        for item in protocol["diagnostics"]:
            _spectral_v3_accept(_spectral_v3_map(item["summary"]))
        _stamp(scope.paths["spectral_v3"],
               "confirm_v1_spectral_transfer_margin_v3", data_replica)


def build_patch_receiver(data_replica):
    _pilot_gate(data_replica)
    with _scope(data_replica) as scope:
        m.build_patch_receiver()
        _stamp(scope.paths["receiver"], "confirm_v1_functional_patch_receiver_v1",
               data_replica)


def build_patch_protocol(data_replica, worker=0, workers=1, finalize=False):
    _pilot_gate(data_replica)
    with _scope(data_replica) as scope:
        m.build_patch_protocol(worker, workers, finalize)
        if finalize or workers == 1:
            _stamp(scope.paths["patch"], "confirm_v1_functional_patch_v1",
                   data_replica)


def _all_pilot_protocols_gate():
    global _PILOT_CONTEXT_CACHE, _PILOT_CONTEXT_SIGNATURE
    pilot_gates = {d: _pilot_gate(d) for d in (0, 1)}
    all_paths = {d: _static_path_gate(d) for d in (0, 1)}
    names = ("frontier", "spectral_v3")
    signature = (pilot_gates, tuple(
        _path_signature(all_paths[d][name]) for d in (0, 1) for name in names))
    if (_PILOT_CONTEXT_CACHE is not None
            and _PILOT_CONTEXT_SIGNATURE == signature):
        return _PILOT_CONTEXT_CACHE
    contexts = {}
    for d in (0, 1):
        paths = all_paths[d]
        operations = {
            "frontier": "confirm_v1_functional_frontier_v1",
            "spectral_v3": "confirm_v1_spectral_transfer_margin_v3",
        }
        ids = {}
        for name, operation in operations.items():
            path = paths[name]
            if not os.path.exists(path):
                raise RuntimeError(f"pilot 2x2 calibration incomplete: {path}")
            _gate_stamp(path, operation, d)
            ids[name] = _file_id(path)
        with _scope(d):
            frontier = m._fr_protocol()
            roll = frontier["strongest_roll"]
            if (len(frontier.get("diagnostics", ())) != 2
                    or any(item.get("summaries", {}).get(roll, {}).get(
                        "null_margin", -math.inf) <= 0
                           for item in frontier["diagnostics"])):
                raise RuntimeError("confirm frontier pilot diagnostics failed")
            m._rct_unit_gates()
            spectral = _spectral_v3_protocol(paths["spectral_v3"])
            if len(spectral.get("diagnostics", ())) != 2:
                raise RuntimeError("confirm spectral v3 pilot diagnostics are incomplete")
            for item in spectral["diagnostics"]:
                _spectral_v3_accept(_spectral_v3_map(item["summary"]))
        contexts[f"d{d}"] = {
            "train": m._file_id(paths["train"]),
            "pool_manifest": _file_id(paths["pool_manifest"]),
            "pilot_gate": pilot_gates[d], **ids}
    _PILOT_CONTEXT_CACHE = contexts
    _PILOT_CONTEXT_SIGNATURE = signature
    return contexts


def _train_fleet_gate(model_path=None):
    global _TRAIN_RECEIPT_CACHE
    path = os.path.join(ROOT, "runs", "confirm_v1", "train_fleet_receipt.json")
    setup = os.path.join(ROOT, "runs", "confirm_v1", "setup_frozen_hashes.json")
    train = os.path.join(ROOT, "runs", "confirm_v1", "train_frozen_hashes.json")
    predictor = os.path.join(
        ROOT, "runs", "confirm_v1", "predictor_protocol_frozen_hashes.json")
    signature = tuple(_path_signature(item)
                      for item in (path, setup, train, predictor))
    if (_TRAIN_RECEIPT_CACHE is None
            or _TRAIN_RECEIPT_CACHE["signature"] != signature):
        with open(path) as f:
            receipt = json.load(f)
        model_hashes = receipt.get("model_hashes", {})
        manifest_hashes = receipt.get("manifest_hashes", {})
        expected_ids = {c["id"] for c in main_configs()}
        aggregate = hashlib.sha256("".join(
            model_hashes[key] for key in sorted(model_hashes)).encode()).hexdigest()
        if (receipt.get("status") != "train_fleet_passed"
                or receipt.get("runs") != 64
                or receipt.get("validation_authorized") is not False
                or receipt.get("train_loss_tolerance") != 2e-4
                or not _finite_number(receipt.get("train_loss_spread"))
                or not 0 <= receipt["train_loss_spread"] <= 4e-4 + 1e-12
                or receipt.get("setup_frozen_hashes_sha256")
                != _file_id(setup)["sha256"]
                or receipt.get("train_frozen_hashes_sha256")
                != _file_id(train)["sha256"]
                or receipt.get("predictor_protocol_frozen_hashes_sha256")
                != _file_id(predictor)["sha256"]
                or receipt.get("predeclared_primary_measures")
                != list(PREDECLARED_PRIMARY_MEASURES)
                or set(model_hashes) != expected_ids
                or set(manifest_hashes) != expected_ids
                or not all(_sha256_text(value) for value in
                           (*model_hashes.values(), *manifest_hashes.values()))
                or receipt.get("model_set_sha256") != aggregate):
            raise RuntimeError("confirm-v1 TRAIN fleet receipt is missing or invalid")
        _TRAIN_RECEIPT_CACHE = {
            "signature": signature, "id": _file_id(path), "receipt": receipt}
    receipt = _TRAIN_RECEIPT_CACHE["receipt"]
    if model_path is not None:
        model_path = os.path.abspath(model_path)
        run_id = os.path.basename(os.path.dirname(model_path))
        manifest_path = os.path.join(os.path.dirname(model_path),
                                     "train_manifest.json")
        if (receipt["model_hashes"].get(run_id)
                != model_content_id(model_path)["sha256"]
                or receipt["manifest_hashes"].get(run_id)
                != _file_id(manifest_path)["sha256"]):
            raise RuntimeError("candidate is not a member of the frozen TRAIN fleet")
    return _TRAIN_RECEIPT_CACHE["id"]


def candidate_fleet_gate(model_path):
    return _train_fleet_gate(model_path)


def _predictor_protocol_gate():
    global _PREDICTOR_LOCK_CACHE
    if _PREDICTOR_LOCK_CACHE is None:
        from lock_confirm_v1 import check_predictor_protocols
        _PREDICTOR_LOCK_CACHE = check_predictor_protocols()
    return _PREDICTOR_LOCK_CACHE


def measure_context_id(data_replica):
    train_path(data_replica)
    contexts = _all_pilot_protocols_gate()
    return {
        "version": 1, "scope": "confirm_v1_own_train_replica",
        "data_replica": data_replica, "replica": contexts[f"d{data_replica}"],
        "pilot_2x2": contexts, "implementation": _file_id(__file__),
        "base_measures": _file_id(m.__file__), "train_fleet": _train_fleet_gate(),
        "predictor_protocol_lock": _predictor_protocol_gate(),
    }


def _model_key(ckpt):
    data_replica = checkpoint_data_replica(ckpt)
    _all_pilot_protocols_gate()
    _train_fleet_gate(ckpt["_model_path"])
    _predictor_protocol_gate()
    identity = model_content_id(ckpt["_model_path"])
    return (data_replica, identity["sha256"])


def frontier_summary(ckpt):
    key = _model_key(ckpt)
    if key not in _FRONTIER_CACHE:
        d = key[0]
        with _scope(d) as scope:
            _gate_stamp(scope.paths["frontier"],
                        "confirm_v1_functional_frontier_v1", d)
            m._fr_protocol()
            _FRONTIER_CACHE[key] = dict(m._frontier_stats(ckpt))
    return _FRONTIER_CACHE[key]


def spectral_summary(ckpt):
    key = _model_key(ckpt)
    if key not in _SPECTRAL_CACHE:
        d = key[0]
        with _scope(d) as scope:
            _gate_stamp(scope.paths["spectral_v3"],
                        "confirm_v1_spectral_transfer_margin_v3", d)
            protocol = _spectral_v3_protocol(scope.paths["spectral_v3"])
            _SPECTRAL_CACHE[key] = _spectral_v3_summary(ckpt, protocol["uY"])
    return _SPECTRAL_CACHE[key]


def spectral_raw_observer(ckpt, seed):
    """Unwhitened fixed-reservoir A/B/E features from this model's own shard."""
    d = checkpoint_data_replica(ckpt)
    _pilot_gate(d)
    if seed not in m.SP_RESERVOIR_SEEDS:
        raise ValueError("unknown frozen spectral reservoir seed")
    with _scope(d) as scope:
        vocab = ckpt["config"]["vocab_size"]
        path = os.path.join(scope.paths["root"],
                            f"spectral_raw_observer_v1_s{seed}_v{vocab}.pt")
        identity = {
            "version": 1, "seed": seed, "vocab": vocab,
            "train": m._file_id(scope.paths["train"]), "runtime": m._rct_runtime(),
            "pool_manifest": _file_id(scope.paths["pool_manifest"]),
            "config_hash": m._sp_config_hash(),
            "observer": (4, 1024, 16, "LLLL", "final_normalized_hidden_no_head"),
        }
        if os.path.exists(path):
            artifact = torch.load(path, map_location="cpu", weights_only=False,
                                  mmap=True)
            features = artifact.get("features")
            if (all(artifact.get(k) == v for k, v in identity.items())
                    and isinstance(features, torch.Tensor)
                    and features.dtype == torch.float16
                    and tuple(features.shape) == (3, m.RCT_ROWS, m.RCT_LEN, 1024)
                    and artifact.get("causal_error", math.inf)
                    <= m.SP_CAUSAL_ERROR_MAX):
                return artifact
        a, b, e = m._sp_rows()
        model = m._sp_reservoir_model(vocab, seed)
        changed = e[:1].clone()
        changed[:, m.RCT_LEN // 2:] = torch.randint(
            vocab, changed[:, m.RCT_LEN // 2:].shape,
            generator=torch.Generator().manual_seed(seed + 99))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            before = model(e[:1].cuda())[:, :m.RCT_LEN // 2]
            after = model(changed.cuda())[:, :m.RCT_LEN // 2]
        causal_error = (before - after).abs().max().item()
        if causal_error > m.SP_CAUSAL_ERROR_MAX:
            raise RuntimeError(f"non-causal fixed reservoir: {causal_error:g}")
        features = torch.stack(tuple(m._sp_raw_features(model, rows)
                                     for rows in (a, b, e)))
        if not torch.isfinite(features).all():
            raise RuntimeError("non-finite raw fixed-reservoir features")
        artifact = {**identity, "features": features,
                    "causal_error": causal_error}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        torch.save(artifact, tmp)
        os.replace(tmp, path)
        del model, features, artifact
        torch.cuda.empty_cache()
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def spectral_target_energy(ckpt):
    """Raw contextual Hellinger energy on this model's own TRAIN folds."""
    d = checkpoint_data_replica(ckpt)
    _pilot_gate(d)
    with _scope(d):
        return m._sp_target_energy(ckpt)


def spectral_stats_in_basis(ckpt, z, uY, observer_id):
    """Own-shard stats plus oriented B=Z'Y/n in a caller-frozen shared basis."""
    d = checkpoint_data_replica(ckpt)
    _pilot_gate(d)
    if (not isinstance(z, torch.Tensor)
            or tuple(z.shape) != (2, m.RCT_ROWS, m.RCT_LEN, 1024)
            or not torch.isfinite(z).all()):
        raise ValueError("shared-basis features have the wrong shape or are non-finite")
    if not isinstance(uY, float) or not math.isfinite(uY) or uY <= 0:
        raise ValueError("shared-basis target scale must be a positive float")
    z = z.detach().cpu().half().contiguous()
    with _scope(d) as scope:
        trace = m._fr_trace(ckpt)
        grams, b, null_b, energy, roll_errors, packets = [], [], [], [], [], []
        marginals = []
        for fold in range(2):
            flat = z[fold].flatten(0, 1).cuda().float()
            grams.append((flat.T @ flat / len(flat)).cpu())
            logu, packet = m._fr_packet(trace["logq"][fold])
            marginals.append(logu.exp().mean(0).cpu())
            bf, nf, sf, roll_error = m._sp_fold_B(
                trace["logq"][fold], z[fold], logu, uY)
            b.append(bf)
            null_b.append(nf)
            energy.append(sf)
            roll_errors.append(roll_error)
            packets.append(packet)
            del flat, logu
        if max(roll_errors) > 1e-12:
            raise RuntimeError("shared-basis row-roll energy gate failed")
        aligned_h = m._sp_aligned_H(b[0], b[1])
        null_h = m._sp_null_H(b[0], b[1], null_b[0], null_b[1])
        del null_b
        oriented_b = torch.empty((2, *b[0].shape), dtype=b[0].dtype)
        for fold, value in enumerate(b):
            oriented_b[fold].copy_(value)
        answer = {
            "version": 1, "data_replica": d,
            "model": m._file_id(ckpt["_model_path"]),
            "train": m._file_id(scope.paths["train"]),
            "pool_manifest": _file_id(scope.paths["pool_manifest"]),
            "trace": m._file_id(m._fr_trace_path(ckpt)),
            "observer_id": observer_id, "uY": uY,
            "n": m.RCT_ROWS * m.RCT_LEN, "G": torch.stack(grams),
            "s": energy, "raw_s": [value * uY * uY for value in energy],
            "B": oriented_b,
            "token_marginal": torch.stack(marginals),
            "H_aligned": aligned_h, "H_null": null_h,
            "packet_bits": sum(packet["bits"] for packet in packets),
            "packet_kl": max(packet["packet_kl"] for packet in packets),
            "roll_energy_error": max(roll_errors),
        }
        del trace, grams, b
        torch.cuda.empty_cache()
        return answer


def spectral_fixed_cells_from_stats(stats):
    """Matched aligned/row-shift v3 cells at every frozen nonzero width."""
    _pilot_gate(stats.get("data_replica"))
    reservoir = {"G": stats["G"]}
    return [{"source": source, "width": width,
             "aligned": _spectral_v3_candidate(
                 stats, reservoir, source, "aligned", width),
             "null": _spectral_v3_candidate(
                 stats, reservoir, source, "null", width)}
            for source in range(2) for width in m.SP_WIDTHS]


def spectral_selected_cells_from_stats(stats):
    """Source-selected absolute v3 cells; diagnostic only, never the primary."""
    _pilot_gate(stats.get("data_replica"))
    reservoir = {"G": stats["G"]}
    return [{"source": source,
             "aligned": _spectral_v3_cell(stats, reservoir, source, "aligned"),
             "null": _spectral_v3_cell(stats, reservoir, source, "null")}
            for source in range(2)]


def patch_summary(ckpt):
    key = _model_key(ckpt)
    if key not in _PATCH_CACHE:
        d = key[0]
        with _scope(d) as scope:
            _gate_stamp(scope.paths["receiver"],
                        "confirm_v1_functional_patch_receiver_v1", d)
            _gate_stamp(scope.paths["patch"], "confirm_v1_functional_patch_v1", d)
            m._pc_protocol()
            _PATCH_CACHE[key] = dict(m._patch_stats(ckpt))
    return _PATCH_CACHE[key]


def confirm_v1_frontier_distortion(ckpt):
    return frontier_summary(ckpt)["frontier_distortion"]


def confirm_v1_spectral_v3_transfer_margin(ckpt):
    """Negative matched fixed-width margin, so higher remains worse."""
    return spectral_summary(ckpt)["spectral_v3_negative_transfer_margin"]


def confirm_v1_patch_outage_distortion(ckpt):
    return patch_summary(ckpt)["patch_outage_distortion"]


MEASURES = {
    "confirm_v1_frontier_distortion": confirm_v1_frontier_distortion,
    "confirm_v1_spectral_v3_transfer_margin":
        confirm_v1_spectral_v3_transfer_margin,
}


_DIAGNOSTIC_NAMES = {
    "confirm_v1_frontier_distortion": (
        "frontier_seed_delta", "frontier_fold_delta", "frontier_null_margin",
        "frontier_tail_ratio", "frontier_unavailable_fraction", "frontier_packet_kl",
        "frontier_trace_kl", "frontier_marginal_leakage",
        "frontier_source_marginal_drift", "frontier_packet_bits",
    ),
    "confirm_v1_spectral_v3_transfer_margin": (
        "spectral_v3_transfer_margin", "spectral_v3_seed_delta",
        "spectral_v3_fold_delta", "spectral_v3_selected_free_energy_ratio",
        "spectral_v3_selected_epiplexity_ratio", "spectral_v3_selected_residual_ratio",
        "spectral_v3_selected_null_gain",
        "spectral_v3_dark_room_energy", "spectral_v3_stat_mse_error",
        "spectral_v3_packet_bits", "spectral_v3_margin_w64",
        "spectral_v3_margin_w128", "spectral_v3_margin_w256",
        "spectral_v3_margin_w512", "spectral_v3_margin_w1024",
    ),
}


def family_diagnostics(ckpt, name):
    summary = {
        "confirm_v1_frontier_distortion": frontier_summary,
        "confirm_v1_spectral_v3_transfer_margin": spectral_summary,
    }[name](ckpt)
    answer = {key: float(summary[key]) for key in _DIAGNOSTIC_NAMES[name]}
    if not all(math.isfinite(value) for value in answer.values()):
        raise RuntimeError("non-finite confirm-v1 diagnostic")
    return answer


def diagnostics(ckpt):
    return {key: value for name in PRIMARY_MEASURES
            for key, value in family_diagnostics(ckpt, name).items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-replica", type=int, choices=(0, 1), required=True)
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check-paths", action="store_true")
    actions.add_argument("--build-frontier-protocol", action="store_true")
    actions.add_argument("--build-spectral-v3-protocol", action="store_true")
    actions.add_argument("--build-patch-receiver", action="store_true")
    actions.add_argument("--build-patch-protocol", action="store_true")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--traces-only", action="store_true")
    p.add_argument("--finalize", action="store_true")
    a = p.parse_args()
    if a.check_paths:
        print(_static_path_gate(a.data_replica))
    elif a.build_frontier_protocol:
        build_frontier_protocol(a.data_replica, a.worker, a.workers,
                                a.traces_only, a.finalize)
    elif a.build_spectral_v3_protocol:
        build_spectral_v3_protocol(a.data_replica)
    elif a.build_patch_receiver:
        build_patch_receiver(a.data_replica)
    else:
        build_patch_protocol(a.data_replica, a.worker, a.workers, a.finalize)
