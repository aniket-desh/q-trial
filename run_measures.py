"""Compute TRAIN-only measures, resumably, without opening result.json."""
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

from measures import (DEFAULT_MEASURES, MEASURES, MEASURE_CACHE_FILENAME,
                      MEASURE_ERROR_FILENAME, MEASURE_VERSION, measure_context_id)


def write_json(path, value):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2)
    os.replace(tmp, path)


def checkpoint_id(path):
    stat = os.stat(path)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_one(model_path, names):
    run_dir = os.path.dirname(model_path)
    run_id = os.path.basename(run_dir)
    cache_path = os.path.join(run_dir, MEASURE_CACHE_FILENAME)
    error_path = os.path.join(run_dir, MEASURE_ERROR_FILENAME)
    identity = checkpoint_id(model_path)
    context = measure_context_id()
    cache = {"version": MEASURE_VERSION, "model": identity, "context": context,
             "values": {}, "seconds": {}}
    if os.path.exists(cache_path):
        old = json.load(open(cache_path))
        if (old.get("version") == MEASURE_VERSION
                and old.get("model") == identity
                and old.get("context") == context):
            cache = old

    missing = [name for name in names if name not in cache["values"]]
    if not missing:
        print(f"skip {run_id}", flush=True)
        return 0

    print(f"load {run_id}", flush=True)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    ckpt["_model_path"] = model_path
    ckpt["_run_dir"] = run_dir
    errors = {}
    for name in missing:
        t0 = time.time()
        print(f"  {name}...", flush=True)
        try:
            value = float(MEASURES[name](ckpt))
            if not math.isfinite(value):
                raise RuntimeError(f"returned {value}")
            cache["values"][name] = value
            cache["seconds"][name] = time.time() - t0
            write_json(cache_path, cache)
            print(f"  {name}={value:.8g} ({cache['seconds'][name]:.0f}s)", flush=True)
        except Exception:
            errors[name] = traceback.format_exc()
            print(errors[name], flush=True)
            if name.startswith(("causal_edit_", "teaching_", "contextual_",
                                "frontier_", "spectral_", "patch_")):
                break
        torch.cuda.empty_cache()
    if errors:
        write_json(error_path, {"version": MEASURE_VERSION, "model": identity,
                                "errors": errors})
    elif os.path.exists(error_path):
        os.unlink(error_path)
    return int(bool(errors))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--measure", action="append", choices=MEASURES)
    ap.add_argument("--match", default="")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args()

    names = args.measure or list(DEFAULT_MEASURES)
    if args.one:
        raise SystemExit(run_one(args.one, names))
    if not 0 <= args.worker < args.workers:
        raise SystemExit("require 0 <= --worker < --workers")

    paths = sorted(glob.glob(os.path.join(args.runs, "*", "model.pt")))
    paths = [p for p in paths if args.match in os.path.basename(os.path.dirname(p))]
    paths = paths[args.worker::args.workers]
    print(f"worker {args.worker}/{args.workers}: {len(paths)} checkpoints, {names}", flush=True)

    failed = []
    for i, model_path in enumerate(paths, 1):
        print(f"[{i}/{len(paths)}] {os.path.basename(os.path.dirname(model_path))}", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", model_path]
        for name in names:
            cmd += ["--measure", name]
        if subprocess.run(cmd).returncode:
            failed.append(model_path)
    if failed:
        raise SystemExit(f"{len(failed)} checkpoint(s) had measure errors")


if __name__ == "__main__":
    main()
