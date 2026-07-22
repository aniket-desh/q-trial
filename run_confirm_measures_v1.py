"""Resumable confirm-v1 TRAIN-only measures; never opens a validation result."""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
import traceback

import torch

from confirm_measures_v1 import (MEASURES, PRIMARY_MEASURES,
                                 candidate_fleet_gate, checkpoint_data_replica,
                                 family_diagnostics, measure_context_id,
                                 model_content_id)


CACHE = "confirm_measures_v1.json"
ERRORS = "confirm_measure_errors_v1.json"


def _write(path, value):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def run_one(model_path):
    run_dir = os.path.dirname(os.path.abspath(model_path))
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if ckpt.get("excluded_pilot"):
        raise RuntimeError("pilot anchors are excluded from confirm-v1 scoring")
    ckpt["_model_path"], ckpt["_run_dir"] = os.path.abspath(model_path), run_dir
    d = checkpoint_data_replica(ckpt)
    identity = model_content_id(model_path)
    with open(os.path.join(run_dir, "train_manifest.json")) as f:
        manifest = json.load(f)
    if manifest.get("model_sha256") != identity["sha256"]:
        raise RuntimeError("confirm-v1 model disagrees with its TRAIN manifest")
    candidate_fleet_gate(model_path)
    context = measure_context_id(d)
    cache_path, error_path = os.path.join(run_dir, CACHE), os.path.join(run_dir, ERRORS)
    cache = {"version": 1, "model": identity, "context": context,
             "values": {}, "seconds": {}}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            old = json.load(f)
        if (old.get("version") == 1 and old.get("model") == identity
                and old.get("context") == context):
            cache = old
    errors = {}
    for name in PRIMARY_MEASURES:
        if name in cache["values"]:
            continue
        started = time.time()
        try:
            value = float(MEASURES[name](ckpt))
            if not math.isfinite(value):
                raise RuntimeError(f"{name} returned {value}")
            cache["values"][name] = value
            cache["seconds"][name] = time.time() - started
            cache.setdefault("diagnostics", {}).update(family_diagnostics(ckpt, name))
            _write(cache_path, cache)
            print(f"{os.path.basename(run_dir)} {name}={value:.8g}", flush=True)
        except Exception:
            errors[name] = traceback.format_exc()
            print(errors[name], flush=True)
            break
        torch.cuda.empty_cache()
    if not errors and len(cache["values"]) == len(PRIMARY_MEASURES):
        _write(cache_path, cache)
        if os.path.exists(error_path):
            os.unlink(error_path)
    elif errors:
        _write(error_path, {"version": 1, "model": identity, "errors": errors})
    return int(bool(errors))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/confirm_v1")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--one", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        raise SystemExit(run_one(a.one))
    if not 0 <= a.worker < a.workers:
        raise SystemExit("require 0 <= worker < workers")
    paths = sorted(glob.glob(os.path.join(a.runs, "L*_d*_s*", "model.pt")))
    paths = paths[a.worker::a.workers]
    failed = []
    for path in paths:
        cmd = [sys.executable, os.path.abspath(__file__), "--one", path]
        if subprocess.run(cmd).returncode:
            failed.append(path)
    if failed:
        raise SystemExit(f"{len(failed)} confirm-v1 checkpoint(s) failed")


if __name__ == "__main__":
    main()
