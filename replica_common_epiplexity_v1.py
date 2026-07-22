"""TRAIN-only shared-program epiplexity across confirm-v1 data replicas."""

import argparse
import gc
import glob
import hashlib
import json
import math
import os
import sys
import time

import torch

import measures as m
import confirm_measures_v1 as confirm
from confirm_zoo_v1 import main_configs, pilot_configs


ROOT = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_PATH = os.path.join(
    ROOT, "anchors", "confirm_v1", "replica_common_epiplexity_v1.pt")
CACHE_ROOT = os.path.join(ROOT, "runs", "confirm_v1", "replica_common_v1")
CACHE_NAME = "confirm_replica_common_epiplexity_v1.json"
MEASURE_NAME = "confirm_v1_replica_common_epiplexity_savings_v1"
VERSION = 1
NULL_SEED = 83001
NULL_BLOCK = 16
WHITEN_CHUNK = 2048
PILOT_MARGIN_MIN = 0.005


def _file_id(path):
    stat = os.stat(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return {"size": stat.st_size, "sha256": h.hexdigest()}


def _canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _config():
    return {
        "version": VERSION,
        "seeds": m.SP_RESERVOIR_SEEDS,
        "widths": m.SP_WIDTHS,
        "folds": 2,
        "ridge": (m.SP_LAMBDA, "lambda_times_width_over_n"),
        "free_energy": ("half_logdet_I_plus_width_WWT",
                        "n_MSE_over_2lambda_ln2"),
        "observer": ("raw_fixed_reservoir", "union_E_shared_whitener",
                     m.SP_WHITEN_EPS),
        "null": ("pilot_frequency_rank_blocks", NULL_BLOCK, NULL_SEED,
                 "fixed_derangement_of_model2_output_coordinates"),
        "primary": "mean_true_minus_frequency_matched_null_shared_savings_over_L0",
        "pilot_margin_min": PILOT_MARGIN_MIN,
    }


def _tensor_hash(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def _frequency_permutation(frequency):
    """Frozen derangement inside small adjacent-frequency rank blocks."""
    if (not isinstance(frequency, torch.Tensor) or frequency.ndim != 1
            or len(frequency) != 50257 or not torch.isfinite(frequency).all()
            or (frequency < 0).any()):
        raise ValueError("invalid pilot token frequency vector")
    order = torch.argsort(frequency, descending=True, stable=True)
    groups = list(order.split(NULL_BLOCK))
    if len(groups[-1]) == 1:
        last = groups.pop()
        groups[-1] = torch.cat((groups[-1], last))
    generator = torch.Generator().manual_seed(NULL_SEED)
    permutation = torch.empty_like(order)
    block_id = torch.empty_like(order)
    for index, group in enumerate(groups):
        shuffled = group[torch.randperm(len(group), generator=generator)]
        # Pair swaps make almost all of P an involution; the only odd block uses
        # one 3-cycle, and protocol scoring averages P with P^-1.
        if len(shuffled) % 2:
            cycle = shuffled[:3]
            permutation[cycle] = cycle.roll(1)
            start = 3
        else:
            start = 0
        pairs = shuffled[start:].reshape(-1, 2)
        permutation[pairs[:, 0]] = pairs[:, 1]
        permutation[pairs[:, 1]] = pairs[:, 0]
        block_id[group] = index
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(len(permutation))
    if (not torch.equal(torch.sort(permutation).values,
                        torch.arange(len(permutation)))
            or (permutation == torch.arange(len(permutation))).any()
            or not torch.equal(block_id, block_id[permutation])):
        raise RuntimeError("frequency-matched null is not a block derangement")
    logf = frequency.clamp_min(1e-30).log()
    gap = (logf - logf[permutation]).abs()
    diagnostics = {
        "fixed_points": int((permutation == torch.arange(len(permutation))).sum()),
        "block_escapes": int((block_id != block_id[permutation]).sum()),
        "mean_log_frequency_gap": gap.mean().item(),
        "max_log_frequency_gap": gap.max().item(),
        "blocks": len(groups),
    }
    return permutation, inverse, diagnostics


def _joint_cell(g_source, g_audit, hss, hfs, source_energy, audit_energy,
                n, width, device=None):
    """Free energy of one shared paper-coordinate program from sufficient stats."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gs = g_source[:width, :width].to(device=device, dtype=torch.float64)
    ga = g_audit[:width, :width].to(device=device, dtype=torch.float64)
    hss = hss[:width, :width].to(device=device, dtype=torch.float64)
    hfs = hfs[:width, :width].to(device=device, dtype=torch.float64)
    ridge = m.SP_LAMBDA * width / n
    a = gs + ridge * torch.eye(width, device=device, dtype=torch.float64)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(a))
    q = inverse @ hss @ inverse
    source_residual = (source_energy
                       - 2 * (inverse.T * hss).sum().item()
                       + (gs.T * q).sum().item())
    audit_residual = (audit_energy
                      - 2 * (inverse.T * hfs).sum().item()
                      + (ga.T * q).sum().item())
    floor = -1e-6 * max(source_energy, audit_energy, 1e-12)
    if min(source_residual, audit_residual) < floor:
        raise RuntimeError("negative replica-common residual")
    source_residual, audit_residual = (max(source_residual, 0.0),
                                       max(audit_residual, 0.0))
    eigenvalues = torch.linalg.eigvalsh((q + q.T) / 2)
    if eigenvalues.min().item() < floor:
        raise RuntimeError("negative replica-common program covariance")
    cspec = 0.5 * torch.log2(
        1 + m.SP_ETA * width * eigenvalues.clamp_min(0)).sum().item()
    scale = n / (2 * m.SP_LAMBDA * math.log(2))
    answer = {
        "width": width, "ridge": ridge, "Cspec": cspec,
        "source_residual": source_residual,
        "audit_residual": audit_residual,
        "source_total": cspec + scale * source_residual + m.SP_INDEX_BITS,
        "audit_total": cspec + scale * audit_residual + m.SP_INDEX_BITS,
        "empty_audit_bits": scale * audit_energy,
    }
    del gs, ga, hss, hfs, a, inverse, q, eigenvalues
    return answer


def _unit_gates():
    """Small CPU controls for scaling, orientation, replay, and the semantic null."""
    generator = torch.Generator().manual_seed(83002)
    n, width, outputs = 96, 8, 13
    x1 = torch.randn(n, width, generator=generator, dtype=torch.float64)
    x2 = torch.randn(n, width, generator=generator, dtype=torch.float64)
    shared = torch.randn(width, outputs, generator=generator, dtype=torch.float64)
    y1 = x1 @ shared + .02 * torch.randn(
        n, outputs, generator=generator, dtype=torch.float64)
    y2 = x2 @ shared + .02 * torch.randn(
        n, outputs, generator=generator, dtype=torch.float64)
    g = x1.T @ x1 / n + x2.T @ x2 / n
    b = x1.T @ y1 / n + x2.T @ y2 / n
    s = y1.square().sum().item() / n + y2.square().sum().item() / n
    h = b @ b.T
    cell = _joint_cell(g, g, h, h, s, s, n, width, device="cpu")
    ridge = m.SP_LAMBDA * width / n
    w = torch.linalg.solve(g + ridge * torch.eye(width, dtype=torch.float64), b)
    direct = ((y1 - x1 @ w).square().sum().item()
              + (y2 - x2 @ w).square().sum().item()) / n
    replay_error = abs(direct - cell["audit_residual"])
    direct_cspec = 0.5 * torch.log2(
        1 + width * torch.linalg.eigvalsh(w @ w.T).clamp_min(0)).sum().item()
    cspec_error = abs(direct_cspec - cell["Cspec"])
    residual_bits_error = abs(
        cell["audit_total"] - cell["Cspec"] - m.SP_INDEX_BITS
        - n * direct / (2 * m.SP_LAMBDA * math.log(2)))
    stationarity = ((g + ridge * torch.eye(width, dtype=torch.float64)) @ w
                    - b).abs().max().item()

    order = torch.arange(outputs).roll(1)
    bp = x1.T @ y1 / n + (x2.T @ y2 / n)[:, order]
    null = _joint_cell(g, g, bp @ bp.T, bp @ bp.T, s, s, n, width,
                       device="cpu")
    semantic_margin = null["audit_total"] - cell["audit_total"]

    frequency = torch.linspace(1, 0, 50257, dtype=torch.float64)
    permutation, inverse, perm_diag = _frequency_permutation(frequency)
    inverse_error = int((inverse[permutation] != torch.arange(50257)).sum())
    if (stationarity > 1e-10 or replay_error > 1e-8 or cspec_error > 1e-8
            or residual_bits_error > 1e-8 or semantic_margin <= 0
            or inverse_error or perm_diag["fixed_points"]
            or perm_diag["block_escapes"]):
        raise RuntimeError("replica-common unit gates failed")
    return {
        "ridge_stationarity_error": stationarity,
        "direct_stat_replay_error": replay_error,
        "direct_stat_cspec_error": cspec_error,
        "residual_bits_scaling_error": residual_bits_error,
        "synthetic_semantic_margin_bits": semantic_margin,
        "permutation_inverse_error": inverse_error,
        "permutation_fixed_points": perm_diag["fixed_points"],
        "permutation_block_escapes": perm_diag["block_escapes"],
    }


_Z_CACHE = {}


def _raw_path(data_replica, seed):
    return os.path.join(ROOT, "anchors", "confirm_v1", f"d{data_replica}",
                        f"spectral_raw_observer_v1_s{seed}_v50257.pt")


def _load_ckpt(config):
    path = os.path.abspath(os.path.join(config["out_dir"], "model.pt"))
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    ckpt["_model_path"] = path
    ckpt["_run_dir"] = os.path.dirname(path)
    if confirm.checkpoint_data_replica(ckpt) != config["data_replica"]:
        raise RuntimeError("replica-common checkpoint disagrees with frozen grid")
    return ckpt


def _pilot_map():
    configs = {(c["data_replica"], c["init_replica"]): c
               for c in pilot_configs()}
    if set(configs) != {(d, s) for d in range(2) for s in range(2)}:
        raise RuntimeError("replica-common pilot grid is not 2x2")
    for d in range(2):
        confirm._pilot_gate(d)
    return {key: _load_ckpt(value) for key, value in configs.items()}


def _raw_chunks(feature):
    flat = feature.flatten(0, 1)
    for start in range(0, len(flat), WHITEN_CHUNK):
        yield flat[start:start + WHITEN_CHUNK].cuda().float()


@torch.no_grad()
def _build_shared_observer(seed, pilots):
    raw = {}
    for d in range(2):
        raw[d] = confirm.spectral_raw_observer(pilots[(d, 0)], seed)
    count = sum(raw[d]["features"][2].shape[0]
                * raw[d]["features"][2].shape[1] for d in range(2))
    total = torch.zeros(1024, device="cuda", dtype=torch.float64)
    for d in range(2):
        for x in _raw_chunks(raw[d]["features"][2]):
            total += x.double().sum(0)
    mean = (total / count).float()
    covariance = torch.zeros(1024, 1024, device="cuda", dtype=torch.float64)
    for d in range(2):
        for x in _raw_chunks(raw[d]["features"][2]):
            centered = x - mean
            covariance += (centered.T @ centered).double()
    covariance /= count
    covariance = (covariance + covariance.T) / 2
    values, vectors = torch.linalg.eigh(covariance)
    whitener = ((vectors * values.clamp_min(0).add(
        m.SP_WHITEN_EPS).rsqrt()) @ vectors.T).float()
    gram = torch.zeros(1024, 1024, device="cuda", dtype=torch.float64)
    for d in range(2):
        for x in _raw_chunks(raw[d]["features"][2]):
            z = ((x - mean) @ whitener).half().float()
            gram += (z.T @ z).double()
    gram /= count
    whiten_error = (gram - torch.eye(
        1024, device="cuda", dtype=torch.float64)).square().mean().sqrt().item()
    positive = values.clamp_min(0)
    eigen_min, eigen_max = values.min().item(), values.max().item()
    rank = int((values >= m.SP_WHITEN_EIGEN_MIN).sum().item())
    condition = (positive.max() / positive.min().clamp_min(1e-30)).item()
    raw_ids = {str(d): _file_id(_raw_path(d, seed)) for d in range(2)}
    mean_cpu, whitener_cpu = mean.cpu(), whitener.cpu()
    observer_id = _canonical_hash({
        "seed": seed, "raw_ids": raw_ids,
        "mean": _tensor_hash(mean_cpu), "whitener": _tensor_hash(whitener_cpu),
    })
    answer = {
        "seed": seed, "raw_ids": raw_ids, "mean": mean_cpu,
        "whitener": whitener_cpu, "observer_id": observer_id,
        "samples": count, "whiten_error": whiten_error,
        "whiten_eigen_min": eigen_min, "whiten_eigen_max": eigen_max,
        "whiten_rank": rank, "whiten_condition": condition,
        "causal_error": max(raw[d]["causal_error"] for d in range(2)),
    }
    _observer_gate(answer)
    del raw, total, covariance, values, vectors, whitener, gram, mean
    torch.cuda.empty_cache()
    return answer


def _observer_gate(observer):
    values = tuple(observer.get(name) for name in
                   ("whiten_error", "whiten_eigen_min", "whiten_eigen_max",
                    "whiten_condition", "causal_error"))
    mean, whitener = observer.get("mean"), observer.get("whitener")
    if (not all(_finite(value) for value in values)
            or not isinstance(mean, torch.Tensor) or mean.dtype != torch.float32
            or tuple(mean.shape) != (1024,) or not torch.isfinite(mean).all()
            or not isinstance(whitener, torch.Tensor)
            or whitener.dtype != torch.float32
            or tuple(whitener.shape) != (1024, 1024)
            or not torch.isfinite(whitener).all()
            or observer.get("whiten_rank") != 1024
            or observer["whiten_error"] > m.SP_WHITEN_ERROR_MAX
            or observer["whiten_eigen_min"] < m.SP_WHITEN_EIGEN_MIN
            or observer["whiten_condition"] > m.SP_WHITEN_CONDITION_MAX
            or observer["causal_error"] > m.SP_CAUSAL_ERROR_MAX):
        raise RuntimeError("replica-common shared observer failed gates")
    raw_ids = observer.get("raw_ids", {})
    if (set(raw_ids) != {"0", "1"}
            or any(raw_ids[str(d)] != _file_id(_raw_path(d, observer["seed"]))
                   for d in range(2))):
        raise RuntimeError("replica-common raw observer identity changed")
    expected = _canonical_hash({
        "seed": observer["seed"], "raw_ids": raw_ids,
        "mean": _tensor_hash(mean), "whitener": _tensor_hash(whitener),
    })
    if observer.get("observer_id") != expected:
        raise RuntimeError("replica-common observer digest mismatch")


@torch.no_grad()
def _whiten_ab(raw, observer):
    mean = observer["mean"].cuda()
    whitener = observer["whitener"].cuda()
    output = torch.empty((2, m.RCT_ROWS, m.RCT_LEN, 1024), dtype=torch.float16)
    for fold in range(2):
        flat = raw["features"][fold].flatten(0, 1)
        stored = output[fold].flatten(0, 1)
        for start in range(0, len(flat), WHITEN_CHUNK):
            x = flat[start:start + WHITEN_CHUNK].cuda().float()
            stored[start:start + len(x)] = ((x - mean) @ whitener).half().cpu()
    del mean, whitener
    torch.cuda.empty_cache()
    return output


def _z_for(data_replica, seed, ckpt, protocol):
    protocol_id = _file_id(PROTOCOL_PATH)["sha256"]
    key = (protocol_id, data_replica, seed)
    if key not in _Z_CACHE:
        observer = protocol["observers"][str(seed)]
        _observer_gate(observer)
        raw = confirm.spectral_raw_observer(ckpt, seed)
        if observer["raw_ids"][str(data_replica)] != _file_id(
                _raw_path(data_replica, seed)):
            raise RuntimeError("candidate raw observer differs from pilot protocol")
        _Z_CACHE[key] = _whiten_ab(raw, observer)
    return _Z_CACHE[key]


@torch.no_grad()
def _pair_moments(stats1, stats2, source, permutation, inverse_permutation):
    """True and bidirectional-null H matrices with one shared output program."""
    audit = 1 - source
    b1s = stats1["B"][source].cuda().float()
    b1a = stats1["B"][audit].cuda().float()
    b2s = stats2["B"][source].cuda().float()
    b2a = stats2["B"][audit].cuda().float()
    permutation = permutation.cuda()
    inverse_permutation = inverse_permutation.cuda()

    def moments(order=None):
        if order is None:
            source_sum, audit_sum = b1s + b2s, b1a + b2a
        else:
            source_sum = b1s + b2s[:, order]
            audit_sum = b1a + b2a[:, order]
        hss = (source_sum @ source_sum.T).cpu()
        hfs = (audit_sum @ source_sum.T).cpu()
        del source_sum, audit_sum
        return hss, hfs

    answer = {
        "true": moments(),
        "null_forward": moments(permutation),
        "null_inverse": moments(inverse_permutation),
    }
    del b1s, b1a, b2s, b2a, permutation, inverse_permutation
    torch.cuda.empty_cache()
    return answer


def _stats_gate(stats, ckpt, observer_id, uY):
    if (stats.get("version") != 1
            or stats.get("observer_id") != observer_id
            or stats.get("uY") != uY
            or stats.get("n") != m.RCT_ROWS * m.RCT_LEN
            or stats.get("model") != m._file_id(ckpt["_model_path"])
            or not _finite(stats.get("packet_kl"))
            or stats["packet_kl"] > m.RCT_PACKET_KL_MAX
            or not _finite(stats.get("roll_energy_error"))
            or stats["roll_energy_error"] > 1e-12
            or not all(_finite(value) and value > m.SP_TARGET_ENERGY_MIN
                       for value in stats.get("raw_s", ()))):
        raise RuntimeError("replica-common sufficient stats failed provenance gates")
    tensors = (("G", (2, 1024, 1024)), ("B", (2, 1024, 50257)),
               ("token_marginal", (2, 50257)))
    if any(not isinstance(stats.get(name), torch.Tensor)
           or tuple(stats[name].shape) != shape
           or not torch.isfinite(stats[name]).all() for name, shape in tensors):
        raise RuntimeError("replica-common sufficient stats are malformed")


def _pair_cells(stats1, stats2, permutation, inverse_permutation,
                separate1=None, separate2=None):
    if stats1["n"] != stats2["n"]:
        raise RuntimeError("replica-common pair has different sample counts")
    n = stats1["n"]
    if separate1 is None:
        separate1 = {(item["source"], item["width"]): item["aligned"]
                     for item in confirm.spectral_fixed_cells_from_stats(stats1)}
    if separate2 is None:
        separate2 = {(item["source"], item["width"]): item["aligned"]
                     for item in confirm.spectral_fixed_cells_from_stats(stats2)}
    rows = []
    for source in range(2):
        audit = 1 - source
        moments = _pair_moments(
            stats1, stats2, source, permutation, inverse_permutation)
        gs = stats1["G"][source] + stats2["G"][source]
        ga = stats1["G"][audit] + stats2["G"][audit]
        source_energy = stats1["s"][source] + stats2["s"][source]
        audit_energy = stats1["s"][audit] + stats2["s"][audit]
        for width in m.SP_WIDTHS:
            separate = (separate1[(source, width)]["audit_total"]
                        + separate2[(source, width)]["audit_total"])
            joint = {}
            for name, (hss, hfs) in moments.items():
                joint[name] = _joint_cell(
                    gs, ga, hss, hfs, source_energy, audit_energy, n, width)
            null_total = (joint["null_forward"]["audit_total"]
                          + joint["null_inverse"]["audit_total"]) / 2
            true_savings = separate - joint["true"]["audit_total"]
            null_savings = separate - null_total
            l0 = max(joint["true"]["empty_audit_bits"], 1e-12)
            rows.append({
                "fold": source, "width": width,
                "value": (true_savings - null_savings) / l0,
                "true_savings_ratio": true_savings / l0,
                "null_savings_ratio": null_savings / l0,
                "true_joint_ratio": joint["true"]["audit_total"] / l0,
                "null_joint_ratio": null_total / l0,
            })
        del moments, gs, ga
        torch.cuda.empty_cache()
    if not all(_finite(value) for row in rows for value in row.values()):
        raise RuntimeError("non-finite replica-common pair cells")
    return rows


def _mean(values):
    values = tuple(values)
    if not values:
        raise RuntimeError("cannot reduce an empty replica-common slice")
    return sum(values) / len(values)


def _reduce_records(records):
    """Deterministic reduction frozen before the 16 candidate cells exist."""
    primary = [row for row in records if row["category"] == "primary"]
    if not primary:
        raise RuntimeError("replica-common primary records are missing")
    answer = {
        MEASURE_NAME: _mean(row["value"] for row in primary),
        "replica_common_true_savings_ratio": _mean(
            row["true_savings_ratio"] for row in primary),
        "replica_common_null_savings_ratio": _mean(
            row["null_savings_ratio"] for row in primary),
        "replica_common_same_data": _mean(
            row["value"] for row in records if row["category"] == "same_data"),
        "replica_common_same_init": _mean(
            row["value"] for row in records if row["category"] == "same_init"),
    }
    seeds = tuple(m.SP_RESERVOIR_SEEDS)
    answer["replica_common_seed_delta"] = (
        _mean(row["value"] for row in primary if row["seed"] == seeds[0])
        - _mean(row["value"] for row in primary if row["seed"] == seeds[1]))
    answer["replica_common_fold_delta"] = (
        _mean(row["value"] for row in primary if row["fold"] == 0)
        - _mean(row["value"] for row in primary if row["fold"] == 1))
    for width in m.SP_WIDTHS:
        answer[f"replica_common_margin_w{width}"] = _mean(
            row["value"] for row in primary if row["width"] == width)
    if not all(_finite(value) for value in answer.values()):
        raise RuntimeError("non-finite replica-common reduction")
    return answer


_PAIR_GROUPS = {
    "primary": (((0, 0), (1, 1)), ((0, 1), (1, 0))),
    "same_data": (((0, 0), (0, 1)), ((1, 0), (1, 1))),
    "same_init": (((0, 0), (1, 0)), ((0, 1), (1, 1))),
}


def _score_seed(stats, seed, permutation, inverse_permutation):
    records = []
    separate = {
        key: {(item["source"], item["width"]): item["aligned"]
              for item in confirm.spectral_fixed_cells_from_stats(value)}
        for key, value in stats.items()
    }
    for category, pairs in _PAIR_GROUPS.items():
        for left, right in pairs:
            for row in _pair_cells(
                    stats[left], stats[right], permutation, inverse_permutation,
                    separate[left], separate[right]):
                records.append({**row, "seed": seed, "category": category,
                                "pair": f"d{left[0]}s{left[1]}-d{right[0]}s{right[1]}"})
    return records


def _pilot_ids():
    answer = {}
    for d in range(2):
        gate = confirm._pilot_gate(d)
        for item in gate["excluded_pilots"]:
            answer[item["id"]] = {
                "model": item["model"], "manifest": item["manifest"],
                "data_replica": d, "init_replica": item["init_replica"],
            }
    return {key: answer[key] for key in sorted(answer)}


def _summary_gate(summary):
    required = {
        MEASURE_NAME, "replica_common_true_savings_ratio",
        "replica_common_null_savings_ratio", "replica_common_same_data",
        "replica_common_same_init", "replica_common_seed_delta",
        "replica_common_fold_delta",
        *(f"replica_common_margin_w{width}" for width in m.SP_WIDTHS),
    }
    if (set(summary) != required
            or not all(_finite(value) for value in summary.values())
            or summary[MEASURE_NAME] < PILOT_MARGIN_MIN
            or abs(summary["replica_common_seed_delta"]) > m.SP_SEED_DELTA_MAX
            or abs(summary["replica_common_fold_delta"]) > m.SP_FOLD_DELTA_MAX):
        raise RuntimeError("replica-common pilot calibration failed")


def _candidate_summary_gate(summary):
    required = {
        MEASURE_NAME, "replica_common_true_savings_ratio",
        "replica_common_null_savings_ratio", "replica_common_same_data",
        "replica_common_same_init", "replica_common_seed_delta",
        "replica_common_fold_delta",
        *(f"replica_common_margin_w{width}" for width in m.SP_WIDTHS),
    }
    if set(summary) != required or not all(_finite(value) for value in summary.values()):
        raise RuntimeError("replica-common candidate summary is incomplete")


def _records_gate(records):
    keys = {"fold", "width", "value", "true_savings_ratio",
            "null_savings_ratio", "true_joint_ratio", "null_joint_ratio",
            "seed", "category", "pair"}
    expected_pairs = {
        category: {f"d{left[0]}s{left[1]}-d{right[0]}s{right[1]}"
                   for left, right in pairs}
        for category, pairs in _PAIR_GROUPS.items()
    }
    seen = set()
    for row in records:
        identity = (row.get("seed"), row.get("category"), row.get("pair"),
                    row.get("fold"), row.get("width"))
        numeric = tuple(row.get(name) for name in
                        ("fold", "width", "value", "true_savings_ratio",
                         "null_savings_ratio", "true_joint_ratio",
                         "null_joint_ratio", "seed"))
        if (set(row) != keys or not all(_finite(value) for value in numeric)
                or row["seed"] not in m.SP_RESERVOIR_SEEDS
                or row["fold"] not in (0, 1) or row["width"] not in m.SP_WIDTHS
                or row["category"] not in _PAIR_GROUPS
                or row["pair"] not in expected_pairs[row["category"]]
                or identity in seen
                or abs(row["value"] - (row["true_savings_ratio"]
                                        - row["null_savings_ratio"])) > 1e-12
                or abs(row["value"] - (row["null_joint_ratio"]
                                        - row["true_joint_ratio"])) > 1e-12):
            raise RuntimeError("replica-common pilot record failed accounting")
        seen.add(identity)
    expected = 2 * sum(len(pairs) for pairs in _PAIR_GROUPS.values()) * 2 * len(
        m.SP_WIDTHS)
    if len(records) != expected or len(seen) != expected:
        raise RuntimeError("replica-common pilot record coverage is incomplete")


def _stats_for_seed(models, seed, observer, uY, protocol=None):
    z = {}
    for d in range(2):
        ckpt = models[(d, 0)]
        if protocol is None:
            raw = confirm.spectral_raw_observer(ckpt, seed)
            z[d] = _whiten_ab(raw, observer)
        else:
            z[d] = _z_for(d, seed, ckpt, protocol)
    stats = {}
    for key, ckpt in models.items():
        value = confirm.spectral_stats_in_basis(
            ckpt, z[key[0]], uY, observer["observer_id"])
        _stats_gate(value, ckpt, observer["observer_id"], uY)
        stats[key] = value
    if protocol is None:
        del z
    torch.cuda.empty_cache()
    return stats


def _pilot_frequency(stats):
    frequency = torch.stack(tuple(
        value["token_marginal"].float() for value in stats.values())).mean((0, 1))
    if (tuple(frequency.shape) != (50257,) or not torch.isfinite(frequency).all()
            or (frequency < 0).any() or abs(frequency.sum().item() - 1) > 1e-5):
        raise RuntimeError("invalid pilot token marginal for semantic null")
    return frequency


def build_protocol():
    """Freeze shared basis, target scale, and semantic null from four pilots only."""
    from lock_confirm_v1 import check_predictor_sources
    check_predictor_sources()
    if any(os.path.exists(os.path.join(c["out_dir"], "model.pt"))
           for c in main_configs()):
        raise RuntimeError("replica-common protocol must freeze before main64")
    if os.path.exists(PROTOCOL_PATH):
        protocol_gate()
        print("replica-common protocol already frozen", flush=True)
        return
    own_context = confirm._all_pilot_protocols_gate()
    pilots = _pilot_map()
    energy = []
    for key, ckpt in pilots.items():
        item = confirm.spectral_target_energy(ckpt)
        if (len(item.get("energy", ())) != 2
                or min(item["energy"]) <= m.SP_TARGET_ENERGY_MIN
                or item.get("identity_error", math.inf) > 1e-6):
            raise RuntimeError("replica-common pilot target-energy gate failed")
        energy.append({"model": f"d{key[0]}s{key[1]}", **item})
    uY = math.sqrt(_mean(value for item in energy for value in item["energy"]))
    observers = {str(seed): _build_shared_observer(seed, pilots)
                 for seed in m.SP_RESERVOIR_SEEDS}
    records, permutation = [], None
    inverse_permutation = frequency = null_diagnostics = None
    for seed in m.SP_RESERVOIR_SEEDS:
        stats = _stats_for_seed(pilots, seed, observers[str(seed)], uY)
        if permutation is None:
            frequency = _pilot_frequency(stats)
            permutation, inverse_permutation, null_diagnostics = (
                _frequency_permutation(frequency))
        records.extend(_score_seed(
            stats, seed, permutation, inverse_permutation))
        del stats
        gc.collect()
        torch.cuda.empty_cache()
    summary = _reduce_records(records)
    _records_gate(records)
    _summary_gate(summary)
    unit = _unit_gates()
    artifact = {
        "version": VERSION, "config": _config(), "runtime": m._rct_runtime(),
        "own_pilot_context_sha256": _canonical_hash(own_context),
        "pilot_ids": _pilot_ids(), "uY": uY,
        "energy_diagnostics": energy, "observers": observers,
        "pilot_frequency": frequency.float(), "permutation": permutation,
        "inverse_permutation": inverse_permutation,
        "null_diagnostics": null_diagnostics, "unit_gates": unit,
        "pilot_records": records, "pilot_summary": summary,
    }
    os.makedirs(os.path.dirname(PROTOCOL_PATH), exist_ok=True)
    tmp = f"{PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, PROTOCOL_PATH)
    protocol_gate()
    print(f"saved {PROTOCOL_PATH} uY={uY:.8g} value={summary[MEASURE_NAME]:.8g}",
          flush=True)


def protocol_gate():
    """Fully validate the pilot-only protocol without touching validation data."""
    from lock_confirm_v1 import check_predictor_sources
    source_lock = check_predictor_sources()
    if not os.path.exists(PROTOCOL_PATH):
        raise RuntimeError("missing confirm-v1 replica-common protocol")
    artifact = torch.load(PROTOCOL_PATH, map_location="cpu", weights_only=False,
                          mmap=True)
    own_context = confirm._all_pilot_protocols_gate()
    if (artifact.get("version") != VERSION or artifact.get("config") != _config()
            or artifact.get("runtime") != m._rct_runtime()
            or artifact.get("own_pilot_context_sha256")
            != _canonical_hash(own_context)
            or artifact.get("pilot_ids") != _pilot_ids()
            or not isinstance(artifact.get("uY"), float)
            or not math.isfinite(artifact["uY"]) or artifact["uY"] <= 0
            or artifact.get("unit_gates") != _unit_gates()):
        raise RuntimeError("stale confirm-v1 replica-common protocol")
    observers = artifact.get("observers", {})
    if set(observers) != {str(seed) for seed in m.SP_RESERVOIR_SEEDS}:
        raise RuntimeError("replica-common protocol observers are incomplete")
    for seed in m.SP_RESERVOIR_SEEDS:
        observer = observers[str(seed)]
        if observer.get("seed") != seed:
            raise RuntimeError("replica-common observer seed mismatch")
        _observer_gate(observer)
    energy = artifact.get("energy_diagnostics", ())
    labels = {item.get("model") for item in energy}
    energies = [value for item in energy for value in item.get("energy", ())]
    if (labels != {f"d{d}s{s}" for d in range(2) for s in range(2)}
            or len(energies) != 8
            or not all(_finite(value) and value > m.SP_TARGET_ENERGY_MIN
                       for value in energies)
            or any(not _finite(item.get("identity_error"))
                   or item["identity_error"] > 1e-6 for item in energy)
            or artifact["uY"] != math.sqrt(_mean(energies))):
        raise RuntimeError("replica-common target scale failed replay")
    frequency = artifact.get("pilot_frequency")
    permutation, inverse, diagnostics = _frequency_permutation(frequency)
    if (not torch.equal(artifact.get("permutation"), permutation)
            or not torch.equal(artifact.get("inverse_permutation"), inverse)
            or artifact.get("null_diagnostics") != diagnostics):
        raise RuntimeError("replica-common semantic null changed")
    records = artifact.get("pilot_records", ())
    _records_gate(records)
    replay_summary = _reduce_records(records)
    if artifact.get("pilot_summary") != replay_summary:
        raise RuntimeError("replica-common pilot reduction changed")
    _summary_gate(replay_summary)
    return {
        "version": VERSION, "protocol": _file_id(PROTOCOL_PATH),
        "source_lock": source_lock,
        "own_pilot_context_sha256": artifact["own_pilot_context_sha256"],
        "pilot_ids": artifact["pilot_ids"], "uY": artifact["uY"],
        "observer_ids": {key: value["observer_id"]
                         for key, value in observers.items()},
        "permutation_sha256": _tensor_hash(permutation),
        "pilot_summary": artifact["pilot_summary"],
    }


def cell_groups():
    """The frozen 16 scoring units, each containing d0/d1 x s0/s1."""
    groups = {}
    for config in main_configs():
        cell_id = config["id"].rsplit("_d", 1)[0]
        groups.setdefault(cell_id, {})[
            (config["data_replica"], config["init_replica"])] = config
    wanted = {(d, s) for d in range(2) for s in range(2)}
    if len(groups) != 16 or any(set(group) != wanted for group in groups.values()):
        raise RuntimeError("replica-common candidate grid is not 16 complete cells")
    return tuple((cell_id, groups[cell_id]) for cell_id in sorted(groups))


def _candidate_models(group):
    # The predictor lock and all four receipt memberships must pass before any B
    # statistic or shared-program operation is allowed.
    confirm._predictor_protocol_gate()
    for config in group.values():
        confirm.candidate_fleet_gate(os.path.join(config["out_dir"], "model.pt"))
    models = {key: _load_ckpt(config) for key, config in group.items()}
    if any(ckpt.get("excluded_pilot") is not False for ckpt in models.values()):
        raise RuntimeError("replica-common candidate cell contains a pilot")
    return models


def _cell_context(cell_id, group, protocol_context):
    models, manifests = {}, {}
    fleet_id = None
    for key, config in sorted(group.items()):
        label = f"d{key[0]}s{key[1]}"
        model_path = os.path.join(config["out_dir"], "model.pt")
        manifest_path = os.path.join(config["out_dir"], "train_manifest.json")
        current_fleet_id = confirm.candidate_fleet_gate(model_path)
        if fleet_id is None:
            fleet_id = current_fleet_id
        elif current_fleet_id != fleet_id:
            raise RuntimeError("TRAIN fleet receipt changed inside a candidate cell")
        models[label], manifests[label] = (confirm.model_content_id(model_path),
                                           _file_id(manifest_path))
    return {
        "version": VERSION, "cell_id": cell_id,
        "measure": MEASURE_NAME, "protocol": protocol_context,
        "predictor_protocol_lock": confirm._predictor_protocol_gate(),
        "train_fleet": fleet_id,
        "implementation": _file_id(__file__),
        "models": models, "train_manifests": manifests,
    }


def _compute_cell(models, protocol):
    permutation = protocol["permutation"]
    inverse = protocol["inverse_permutation"]
    uY = protocol["uY"]
    records = []
    for seed in m.SP_RESERVOIR_SEEDS:
        stats = _stats_for_seed(
            models, seed, protocol["observers"][str(seed)], uY,
            protocol=protocol)
        records.extend(_score_seed(stats, seed, permutation, inverse))
        del stats
        gc.collect()
        torch.cuda.empty_cache()
    _records_gate(records)
    summary = _reduce_records(records)
    _candidate_summary_gate(summary)
    return summary


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def run_cell(cell_id, group, protocol_context=None, protocol=None):
    protocol_context = protocol_context or protocol_gate()
    models = _candidate_models(group)
    context = _cell_context(cell_id, group, protocol_context)
    cell_root = os.path.join(CACHE_ROOT, cell_id)
    path = os.path.join(cell_root, CACHE_NAME)
    if os.path.exists(path):
        with open(path) as f:
            cached = json.load(f)
        if (cached.get("version") == VERSION
                and cached.get("context") == context
                and set(cached.get("values", {})) == {MEASURE_NAME}
                and _finite(cached["values"][MEASURE_NAME])
                and _finite(cached.get("seconds"))):
            _candidate_summary_gate({MEASURE_NAME: cached["values"][MEASURE_NAME],
                                     **cached.get("diagnostics", {})})
            failed = os.path.join(cell_root, "failed.txt")
            if os.path.exists(failed):
                os.unlink(failed)
            print(f"{cell_id} already complete", flush=True)
            return cached
    started = time.time()
    if protocol is None:
        protocol = torch.load(PROTOCOL_PATH, map_location="cpu", weights_only=False,
                              mmap=True)
    summary = _compute_cell(models, protocol)
    value = summary.pop(MEASURE_NAME)
    answer = {
        "version": VERSION, "cell_id": cell_id, "context": context,
        "values": {MEASURE_NAME: value}, "diagnostics": summary,
        "seconds": time.time() - started,
    }
    _write_json(path, answer)
    failed = os.path.join(cell_root, "failed.txt")
    if os.path.exists(failed):
        os.unlink(failed)
    print(f"{cell_id} {MEASURE_NAME}={value:.8g}", flush=True)
    return answer


def run_cells(worker=0, workers=1):
    if not 0 <= worker < workers:
        raise RuntimeError("require 0 <= replica-common worker < workers")
    protocol_context = protocol_gate()
    protocol = torch.load(PROTOCOL_PATH, map_location="cpu", weights_only=False,
                          mmap=True)
    failed = []
    for index, (cell_id, group) in enumerate(cell_groups()):
        if index % workers != worker:
            continue
        try:
            run_cell(cell_id, group, protocol_context, protocol)
        except Exception as exc:
            failed.append(cell_id)
            os.makedirs(os.path.join(CACHE_ROOT, cell_id), exist_ok=True)
            with open(os.path.join(CACHE_ROOT, cell_id, "failed.txt"), "w") as f:
                f.write(repr(exc) + "\n")
            print(f"FAILED {cell_id}: {exc!r}", file=sys.stderr, flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"{len(failed)} replica-common cells failed: {failed}")


def cache_gate():
    """Return the exact 16 TRAIN-only cell summaries for a later sealed scorer."""
    protocol_context = protocol_gate()
    groups = dict(cell_groups())
    expected = set(groups)
    cache_paths = glob.glob(os.path.join(CACHE_ROOT, "*", CACHE_NAME))
    got = {os.path.basename(os.path.dirname(path)) for path in cache_paths}
    failed = glob.glob(os.path.join(CACHE_ROOT, "*", "failed.txt"))
    if got != expected or len(cache_paths) != 16 or failed:
        raise RuntimeError(
            f"replica-common cache coverage failed: missing={sorted(expected-got)} "
            f"extra={sorted(got-expected)} failed={failed}")
    cells = {}
    for cell_id in sorted(expected):
        path = os.path.join(CACHE_ROOT, cell_id, CACHE_NAME)
        with open(path) as f:
            cached = json.load(f)
        context = _cell_context(cell_id, groups[cell_id], protocol_context)
        if (set(cached) != {"version", "cell_id", "context", "values",
                            "diagnostics", "seconds"}
                or cached.get("version") != VERSION
                or cached.get("cell_id") != cell_id
                or cached.get("context") != context
                or set(cached.get("values", {})) != {MEASURE_NAME}
                or not _finite(cached["values"][MEASURE_NAME])
                or not _finite(cached.get("seconds")) or cached["seconds"] < 0):
            raise RuntimeError(f"stale replica-common cache: {cell_id}")
        summary = {MEASURE_NAME: cached["values"][MEASURE_NAME],
                   **cached.get("diagnostics", {})}
        _candidate_summary_gate(summary)
        cells[cell_id] = {
            "value": summary.pop(MEASURE_NAME), "diagnostics": summary}
    return {"version": VERSION, "measure": MEASURE_NAME, "cells": cells}


def _gpu_gate():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "1", "2", "3"}:
        raise RuntimeError("replica-common work requires one explicit physical GPU 0..3")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build-protocol", action="store_true")
    actions.add_argument("--check-protocol", action="store_true")
    actions.add_argument("--run-cells", action="store_true")
    actions.add_argument("--check-caches", action="store_true")
    actions.add_argument("--unit-gates", action="store_true")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.build_protocol:
        _gpu_gate()
        build_protocol()
    elif a.check_protocol:
        print(protocol_gate())
    elif a.run_cells:
        _gpu_gate()
        run_cells(a.worker, a.workers)
    elif a.check_caches:
        print(json.dumps(cache_gate(), sort_keys=True))
    else:
        print(_unit_gates())
