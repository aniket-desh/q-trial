"""Your generalization measures go here.

A measure is a function of a trained model that returns one number, where a HIGHER
number should mean WORSE generalization. It may look at the weights, at the training
data, at the model's own outputs — anything except the validation set.

    def my_measure(ckpt):
        ...
        return float(...)

    MEASURES = {..., "my_measure": my_measure}

`ckpt` is the dict saved by train.py: state_dict, config, hparams, n_params, train_loss.
Call load_model(ckpt) if you need a runnable model, and train_batches() if you need
training data to run it on.

The two below are the trivial baselines from the paper. They are here to show the shape
of the thing and to give score.py something to print; both are expected to be poor.
"""
import math
import os
import argparse
import hashlib
import struct
import sys

import torch
import torch.nn.functional as F

from train_common import GPTConfig, GPT, DataLoader, load_all_seqs, norm
import paths

SEQ_LEN = 2048
MEASURE_VERSION = 11
MEASURE_CACHE_FILENAME = "measures_v11.json"
MEASURE_ERROR_FILENAME = "measure_errors_v11.json"
DEFAULT_MEASURES = (
    "frontier_distortion", "frontier_seed_delta", "frontier_fold_delta",
    "frontier_null_margin", "frontier_tail_ratio",
    "frontier_unavailable_fraction", "frontier_packet_kl",
    "frontier_trace_kl", "frontier_marginal_leakage",
    "frontier_source_marginal_drift", "frontier_packet_bits",
    "frontier_tier_2x128", "frontier_tier_4x256",
    "frontier_tier_8x512", "frontier_tier_12x768",
    "spectral_v3_matched_margin", "spectral_v3_seed_delta",
    "spectral_v3_fold_delta", "spectral_v3_source_selected_ratio",
    "spectral_v3_epiplexity_ratio", "spectral_v3_residual_ratio",
    "spectral_v3_null_gain", "spectral_v3_dark_room_energy",
    "spectral_v3_stat_mse_error", "spectral_v3_packet_bits",
    "spectral_v3_width_64", "spectral_v3_width_128",
    "spectral_v3_width_256", "spectral_v3_width_512",
    "spectral_v3_width_1024",
)
DISTILL_LEN = 256
DISTILL_ROWS = 64
DISTILL_BATCH = 4
DISTILL_EPOCHS = 8

# Day 4: conditional requential teaching code (Qiu et al., 2026).
TDL_LEN = 256
TDL_ROWS = 64
TDL_BATCH = 4
TDL_EPOCHS = 32
TDL_RHOS = (0.50, 0.60, 0.70, 0.80)
TDL_STUDENT_LAYERS = 4
TDL_STUDENT_WIDTH = 256
TDL_STUDENT_HEADS = 4
TDL_SEEDS = (47001, 47002)
TDL_SELECTION_SEED = 45678
TDL_ANCHORS = ("anchors/L16_seed31415/model.pt",
               "anchors/L20_seed27182/model.pt")
TDL_PROTOCOL_PATH = "anchors/teaching_protocol.pt"
TDL_ARTIFACT_VERSION = 6
TDL_SHUFFLE_MARGIN = 0.10
_TDL_CACHE = {}

# Day 5: a reconstructible conditional teaching code. A fixed-size packet sends the
# teacher's position marginal; only the subsequent context-dependent segment is scored.
RCT_LEN = 256
RCT_ROWS = 64
RCT_BASE_ROWS = 512
RCT_BATCH = 4
RCT_EPOCHS = 32
RCT_RHOS = (0.50, 0.60, 0.70, 0.80)
RCT_STUDENT_LAYERS = 4
RCT_STUDENT_WIDTH = 256
RCT_STUDENT_HEADS = 4
RCT_SEEDS = (47001, 47002)
RCT_SELECTION_SEED = 45678
RCT_NULL_ROLLS = (1, 17, 31)
RCT_ANCHORS = TDL_ANCHORS
RCT_PROTOCOL_PATH = "anchors/contextual_teaching_protocol.pt"
RCT_ARTIFACT_VERSION = 7
RCT_PACKET_KL_MAX = 1e-4
RCT_PACKET_REL_MAX = 0.01
RCT_R0_MIN = 1e-4
RCT_DECOMP_TOL = 1e-6
RCT_LEAKAGE_MAX = 0.10
RCT_NULL_RECOVERY_MAX = 0.10
RCT_SHUFFLE_MARGIN = 0.10
RCT_CODE_CV_MAX = 0.20
_RCT_CACHE = {}

# Day 5b: fully billed fold-specific marginals. This is explicitly transductive:
# each direction trains a fresh residual learner under its source marginal and audits
# it under the target marginal, while both packets are sent before any hard messages.
FCT_PROTOCOL_PATH = "anchors/contextual_teaching_protocol_v8.pt"
FCT_ARTIFACT_VERSION = 8
_FCT_CACHE = {}

# Day 5c: expected contextual distortion under a random residual-bit budget.
FRT_TIERS = ((2, 128, 4), (4, 256, 4), (8, 512, 8), (12, 768, 12))
FRT_SEEDS = (47001, 47002)
FRT_NULL_ROLLS = (1, 17, 31)
FRT_PROTOCOL_PATH = "anchors/contextual_frontier_protocol_v9.pt"
FRT_TRACE_FILENAME = "frontier_trace_v9.pt"
FRT_FRAGMENT_DIR = "frontier_paths_v9"
FRT_ARTIFACT_VERSION = 9
FRT_DRIFT_MAX = 0.10
FRT_TRACE_KL_MAX = 1e-4
_FRT_CACHE = {}

# Day 5d: observer-relative spectral free energy (an estimator, not a code).
SP_RESERVOIR_SEEDS = (61001, 61002)
SP_E_SEED = 62001
SP_WIDTHS = (64, 128, 256, 512, 1024)
SP_NULL_ROLL = 17
SP_LAMBDA = 3.0
SP_ETA = 1.0
SP_WHITEN_EPS = 1e-4
SP_INDEX_BITS = 3.0
SP_PROTOCOL_PATH = "anchors/spectral_epiplexity_protocol_v1.pt"
SP_ARTIFACT_VERSION = 1
SP_TARGET_ENERGY_MIN = 1e-4
SP_ALIGNED_GAIN_MIN = 0.01
SP_NULL_GAIN_MAX = 0.05
SP_SEED_DELTA_MAX = 0.20
SP_FOLD_DELTA_MAX = 0.20
SP_STAT_ERROR_MAX = 1e-4
SP_CAUSAL_ERROR_MAX = 1e-6
SP_WHITEN_ERROR_MAX = 0.05
SP_WHITEN_EIGEN_MIN = 1e-3
SP_WHITEN_CONDITION_MAX = 1e4
_SP_CACHE = {}

# Spectral v2 fixes the paper feature/objective scaling; v1 remains a rejected record.
SP2_PROTOCOL_PATH = "anchors/spectral_epiplexity_protocol_v2.pt"
SP2_ARTIFACT_VERSION = 2
_SP2_CACHE = {}

# Spectral v3 uses the paper's free-energy temperature. Its scored primary compares
# aligned and row-shift programs at matched widths; v2 remains a heuristic record.
SP3_PROTOCOL_PATH = "anchors/spectral_epiplexity_protocol_v3.pt"
SP3_ARTIFACT_VERSION = 3
_SP3_CACHE = {}

# Day 5e: executable low-rank patches into one public TRAIN-only receiver.
PC_RECEIVER_PATH = "anchors/patch_receiver_v1.pt"
PC_PROTOCOL_PATH = "anchors/functional_patch_protocol_v1.pt"
PC_FRAGMENT_DIR = "functional_patch_paths_v1"
PC_SUMMARY_FILENAME = "functional_patch_summary_v1.pt"
PC_ARTIFACT_VERSION = 1
PC_LEN = 256
PC_FOLD_ROWS = 128
PC_FIT_ROWS = 96
PC_CAL_ROWS = 32
PC_RECEIVER_BATCH = 32
PC_BATCH = 4
PC_RECEIVER_SEED = 53001
PC_ROW_SEED = 53011
PC_PATCH_SEEDS = (57001, 57002)
PC_EPOCHS = (1, 2, 4, 8, 16, 32, 64)
PC_RANKS = (1, 2, 4, 8, 16, 32, 64)
PC_QBITS = (4, 8, 16)
PC_NULL_ROLL = 17
PC_STOP_BITS = 3
PC_CONTROL_SEED = 61003
PC_CODEC_ERROR_MAX = 1e-4
PC_CODEC_NUMERIC_MAX = 1e-5
PC_DECOMP_ERROR_MAX = 1e-6
PC_NONZERO_MASS_MIN = 0.10
PC_NULL_MARGIN_MIN = 0.05
PC_CONTROL_GAIN_MAX = 0.05
PC_SEED_DELTA_MAX = 0.20
PC_FOLD_DELTA_MAX = 0.20
PC_BASE_RATIO_MIN = 0.8
PC_BASE_RATIO_MAX = 1.25
_PC_CACHE = {}
_PC_ROWS_CACHE = None
_PC_TRAIN_TOKENS = None

# Day 2: a fixed sparse interface learned across two sizes and two fresh seeds.
SEM_LEN = 256
SEM_REF_ROWS = 1024                 # 262,144 TRAIN tokens
SEM_FIT_POOL_ROWS = 2048
SEM_AUDIT_POOL_ROWS = 512
SEM_TOKEN_TYPES = 32
SEM_FIT_PER_TOKEN = 64
SEM_AUDIT_PER_TOKEN = 4
SEM_WIDTH = 4096
SEM_TOPK = 32
SEM_REF_STEPS = 4000
SEM_REF_BATCH = 4096
SEM_RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SEM_BUDGETS = tuple(2 ** i for i in range(12, 20))
SEM_REFS = {
    "A": ("anchors/L16_seed31415/model.pt", "anchors/L20_seed27182/model.pt"),
    "B": ("anchors/L16_seed27182/model.pt", "anchors/L20_seed31415/model.pt"),
}
_SEMANTIC_CACHE = {}

# Day 3: transfer a fixed contextual interface edit into each candidate model.
EDIT_FIT_POOL_ROWS = 65536
EDIT_AUDIT_POOL_ROWS = 16384
EDIT_POSITION_FIT_MIN = 32
EDIT_FIT_PER_TOKEN = 64
EDIT_TRAIN_PER_TOKEN = 48
EDIT_CAL_PER_TOKEN = 16
EDIT_CAL_PAIRS_PER_TOKEN = 8
EDIT_PAIRS_PER_TOKEN = 4
EDIT_STRENGTH = 1.0
EDIT_RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024)
EDIT_BUDGETS = tuple(2 ** i for i in range(12, 22))
EDIT_RIDGE_ALPHAS = (0.0,) + tuple(2.0 ** k for k in range(-12, 10, 2))
EDIT_SVD_FLOOR = 1e-5
EDIT_ARTIFACT_VERSION = 5
_CAUSAL_EDIT_CACHE = {}


def load_model(ckpt, device="cuda"):
    """Rebuild the model from a checkpoint and load its weights.

    init_weights() runs first even though the values are immediately overwritten: it
    builds the rotary buffers on the right device and puts the embeddings in bfloat16,
    which is the dtype layout the model was trained in and the one attention expects.
    """
    with torch.device("meta"):
        model = GPT(GPTConfig(**ckpt["config"]))
    model.to_empty(device=device)
    model.init_weights()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train_batches(batch_size=8, device="cuda", seed=0):
    """A loader over the TRAINING set. There is deliberately no validation equivalent."""
    return DataLoader(paths.TRAIN_FILE, batch_size, SEQ_LEN, device=device, seed=seed)


def n_params(ckpt):
    return float(ckpt["n_params"])


def weight_norm(ckpt):
    """Sum of squared Frobenius norms over the transformer blocks."""
    total = 0.0
    for name, w in ckpt["state_dict"].items():
        if name.startswith("transformer.h") and w.ndim == 2:
            total += w.float().pow(2).sum().item()
    return total


def _distill_rows():
    """Two fixed, disjoint TRAIN sequence sets."""
    rows = load_all_seqs(paths.TRAIN_FILE, SEQ_LEN)
    g = torch.Generator().manual_seed(23456)
    ids = torch.randperm(len(rows), generator=g)[:2 * DISTILL_ROWS]
    rows = rows[ids, :DISTILL_LEN].contiguous()
    return rows[:DISTILL_ROWS], rows[DISTILL_ROWS:]


@torch.no_grad()
def _teacher_targets(teacher, rows, batch=2):
    n, t = rows.shape
    vocab = teacher.config.vocab_size
    prob = torch.empty(n, t, vocab, device="cuda")
    qlogq = torch.empty(n, t, device="cuda")
    for i in range(0, n, batch):
        x = rows[i:i + batch].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logq = F.log_softmax(teacher(x), dim=-1)
        q = logq.exp()
        prob[i:i + batch] = q
        qlogq[i:i + batch] = (q * logq).sum(-1)
    return prob, qlogq


@torch.inference_mode()
def _distill_kl(student, rows, q, qlogq, batch=2):
    total = 0.0
    for i in range(0, len(rows), batch):
        x = rows[i:i + batch].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logp = F.log_softmax(student(x), dim=-1)
        total += (qlogq[i:i + batch] - (q[i:i + batch] * logp).sum(-1)).sum().item()
    return total / rows.numel()


def _student(ckpt):
    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)
    config = GPTConfig(sequence_len=DISTILL_LEN,
                       vocab_size=ckpt["config"]["vocab_size"],
                       n_layer=2, n_head=2, n_kv_head=2, n_embd=128,
                       window_pattern="LLLL")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    return torch.compile(model, dynamic=False)


def _distill_curve(ckpt, teach, audit, q_teach, h_teach, q_audit, h_audit):
    student = _student(ckpt)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4,
                                  betas=(0.9, 0.95), weight_decay=0.0)
    teach0 = _distill_kl(student, teach, q_teach, h_teach)
    audit0 = _distill_kl(student, audit, q_audit, h_audit)
    if not all(math.isfinite(x) and x > 1e-6 for x in (teach0, audit0)):
        raise RuntimeError(f"invalid initial distillation KL: {teach0=}, {audit0=}")
    curve = [0.0]
    g = torch.Generator().manual_seed(12345)

    student.train()
    for _ in range(DISTILL_EPOCHS):
        order = torch.randperm(DISTILL_ROWS, generator=g)
        for i in range(0, DISTILL_ROWS, DISTILL_BATCH):
            cpu_ids = order[i:i + DISTILL_BATCH]
            ids = cpu_ids.cuda()
            x = teach[cpu_ids].cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logp = F.log_softmax(student(x), dim=-1)
                loss = -(q_teach[ids] * logp).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        student.eval()
        d_teach = _distill_kl(student, teach, q_teach, h_teach)
        d_audit = _distill_kl(student, audit, q_audit, h_audit)
        curve.append(d_audit / audit0 - d_teach / teach0)
        student.train()

    if not all(math.isfinite(x) for x in curve):
        raise RuntimeError(f"non-finite distillation curve: {curve}")
    progress = 1 - d_teach / teach0
    del student, optimizer
    return curve, progress


def distill_xgap(ckpt):
    """Cross-fitted distillation gap; high means teacher behavior transfers poorly.

    A fixed small student sees exact soft targets on one TRAIN shard. The score is the
    area between its normalized KL on that shard and a disjoint TRAIN shard, averaged
    in both directions so shard difficulty cancels.
    """
    teacher = load_model(ckpt)
    teacher = torch.compile(teacher, dynamic=False)
    a, b = _distill_rows()
    qa, ha = _teacher_targets(teacher, a)
    qb, hb = _teacher_targets(teacher, b)
    del teacher
    torch.cuda.empty_cache()

    ab, progress_ab = _distill_curve(ckpt, a, b, qa, ha, qb, hb)
    ba, progress_ba = _distill_curve(ckpt, b, a, qb, hb, qa, ha)
    if min(progress_ab, progress_ba) < 0.1:
        raise RuntimeError("fixed student learned less than 10% of in-shard teacher KL; "
                           "distill_xgap is under-capacity")
    curve = [(x + y) / 2 for x, y in zip(ab, ba)]
    value = sum((curve[i] + curve[i + 1]) / 2 for i in range(DISTILL_EPOCHS))
    value /= DISTILL_EPOCHS

    del qa, qb, ha, hb
    torch.cuda.empty_cache()
    return float(value)


def _tdl_rec_bound(kl_bits):
    """Qiu et al. Eq. (2), using the conservative kappa < 5.21 bound."""
    if not math.isfinite(kl_bits) or kl_bits < 0:
        raise RuntimeError(f"invalid REC KL: {kl_bits}")
    return kl_bits + 2 * math.log2(1 + kl_bits) + 5.21


def _tdl_stop_bits(steps):
    """Elias-delta code length for the number of decoded REC messages."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError(f"invalid TDL stop count: {steps}")
    log = math.floor(math.log2(steps))
    return log + 2 * math.floor(math.log2(log + 1)) + 1


def _tdl_config():
    return {
        "length": TDL_LEN, "rows": TDL_ROWS, "batch": TDL_BATCH,
        "epochs": TDL_EPOCHS, "rhos": TDL_RHOS,
        "student": (TDL_STUDENT_LAYERS, TDL_STUDENT_WIDTH,
                    TDL_STUDENT_HEADS),
        "seeds": TDL_SEEDS, "selection_seed": TDL_SELECTION_SEED,
        "optimizer": (3e-4, (0.9, 0.95), 0.0),
        "rec_bound": (2.0, 5.21), "shuffle_roll": 1,
    }


def _tdl_rows():
    rows = load_all_seqs(paths.TRAIN_FILE, SEQ_LEN)
    g = torch.Generator().manual_seed(TDL_SELECTION_SEED)
    ids = torch.randperm(len(rows), generator=g)[:2 * TDL_ROWS]
    rows = rows[ids, :TDL_LEN].contiguous()
    return rows[:TDL_ROWS], rows[TDL_ROWS:]


def _tdl_student(ckpt, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    config = GPTConfig(
        sequence_len=TDL_LEN, vocab_size=ckpt["config"]["vocab_size"],
        n_layer=TDL_STUDENT_LAYERS, n_head=TDL_STUDENT_HEADS,
        n_kv_head=TDL_STUDENT_HEADS, n_embd=TDL_STUDENT_WIDTH,
        window_pattern="L" * TDL_STUDENT_LAYERS)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    return torch.compile(model, dynamic=False)


@torch.no_grad()
def _tdl_kl(teacher, student, rows):
    total = 0.0
    teacher.eval()
    student.eval()
    for i in range(0, len(rows), TDL_BATCH):
        x = rows[i:i + TDL_BATCH].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_logits, p_logits = teacher(x), student(x)
        logq = F.log_softmax(q_logits.float(), dim=-1)
        logp = F.log_softmax(p_logits.float(), dim=-1)
        token_kl = (logq.exp() * (logq - logp)).sum(-1)
        total += token_kl.double().sum().item()
    value = total / rows.numel()
    if not math.isfinite(value) or value < -1e-7:
        raise RuntimeError(f"invalid teacher-student KL: {value}")
    return max(value, 0.0)


@torch.no_grad()
def _tdl_message(teacher, student, inputs, targets, generator):
    """Price one joint REC message and sample the hard payload it decodes."""
    teacher.eval()
    student.eval()
    x, target_x = inputs.cuda(), targets.cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q_logits, p_logits = teacher(target_x), student(x)
    logq = F.log_softmax(q_logits.float(), dim=-1)
    logp = F.log_softmax(p_logits.float(), dim=-1)
    q = logq.exp()
    total_nats = (q * (logq - logp)).sum(-1).double().sum().item()
    if not math.isfinite(total_nats) or total_nats < -1e-7:
        raise RuntimeError(f"invalid REC block KL: {total_nats}")
    labels = torch.multinomial(q.flatten(0, -2), 1, generator=generator)
    kl_bits = max(total_nats / math.log(2), 0.0)
    return labels.view(inputs.shape).cpu(), _tdl_rec_bound(kl_bits), kl_bits


def _tdl_update(student, optimizer, rows, labels):
    student.train()
    x, y = rows.cuda(), labels.cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(student(x).flatten(0, -2), y.flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def _tdl_path(ckpt, teacher, teach, audit, seed, shuffle=False, stop_ratio=None,
              label=""):
    """One decoder-reconstructable hard-distillation trajectory."""
    student = _tdl_student(ckpt, seed)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
    sample_g = torch.Generator(device="cuda").manual_seed(seed + 1)
    order_g = torch.Generator().manual_seed(seed + 2)
    initial = _tdl_kl(teacher, student, audit)
    if initial <= 1e-6:
        raise RuntimeError(f"initial TDL audit KL is too small: {initial}")

    curve = [{"epoch": 0, "messages": 0, "code_bits": 0.0,
              "audit_kl": initial, "ratio": 1.0, "recovery": 0.0}]
    cumulative, messages = 0.0, 0
    for epoch in range(1, TDL_EPOCHS + 1):
        order = torch.randperm(TDL_ROWS, generator=order_g)
        for i in range(0, TDL_ROWS, TDL_BATCH):
            ids = order[i:i + TDL_BATCH]
            inputs = teach[ids]
            targets = teach[(ids + 1) % TDL_ROWS] if shuffle else inputs
            labels, bits, raw_kl = _tdl_message(
                teacher, student, inputs, targets, sample_g)
            if not (math.isfinite(bits) and bits > 0 and
                    math.isfinite(raw_kl) and raw_kl >= 0):
                raise RuntimeError(f"invalid TDL code increment: {bits=}, {raw_kl=}")
            cumulative += bits
            messages += 1
            _tdl_update(student, optimizer, inputs, labels)
        audit_kl = _tdl_kl(teacher, student, audit)
        ratio = audit_kl / initial
        curve.append({"epoch": epoch, "messages": messages,
                      "code_bits": cumulative + _tdl_stop_bits(messages),
                      "audit_kl": audit_kl, "ratio": ratio,
                      "recovery": 1 - ratio})
        print(f"tdl {label} seed={seed} shuffle={shuffle} epoch={epoch} "
              f"ratio={ratio:.5f} code={curve[-1]['code_bits']:.0f}", flush=True)
        if stop_ratio is not None and ratio <= stop_ratio:
            break

    if not all(math.isfinite(value) for point in curve for value in point.values()):
        raise RuntimeError(f"non-finite TDL curve: {curve}")
    result = {"label": label, "seed": seed, "shuffle": shuffle, "initial_kl": initial,
              "final_kl": curve[-1]["audit_kl"], "curve": curve}
    del student, optimizer
    torch.cuda.empty_cache()
    return result


def _tdl_hit(path, rho):
    return next((point for point in path["curve"][1:]
                 if point["ratio"] <= rho), None)


def _tdl_summary(paths, nulls, rho):
    hits = [[_tdl_hit(path, rho) for path in pair] for pair in paths]
    if any(hit is None for pair in hits for hit in pair):
        return None
    codes = [[hit["code_bits"] for hit in pair] for pair in hits]
    mean_code = sum(sum(pair) for pair in codes) / 4
    aligned_recovery = sum(1 - hit["ratio"] for pair in hits for hit in pair) / 4
    null_recovery = []
    for path in nulls:
        affordable = [point for point in path["curve"]
                      if point["code_bits"] <= mean_code]
        null_recovery.append(affordable[-1]["recovery"])
    margin = aligned_recovery - sum(null_recovery) / len(null_recovery)
    return {"codes": codes, "mean_code": mean_code,
            "aligned_recovery": aligned_recovery,
            "null_recovery": null_recovery, "margin": margin}


def _tdl_protocol():
    failed = TDL_PROTOCOL_PATH + ".failed"
    if not os.path.exists(TDL_PROTOCOL_PATH):
        raise RuntimeError(
            "missing teaching protocol; run python measures.py --build-teaching-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(TDL_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed teaching calibration {failed}")
    artifact = torch.load(TDL_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    if artifact.get("version") != TDL_ARTIFACT_VERSION:
        raise RuntimeError(f"stale teaching protocol {TDL_PROTOCOL_PATH}")
    if artifact.get("config") != _tdl_config():
        raise RuntimeError("teaching protocol used another configuration")
    if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
        raise RuntimeError("teaching protocol used different TRAIN data")
    if artifact.get("anchor_ids") != tuple(_file_id(path) for path in TDL_ANCHORS):
        raise RuntimeError("teaching protocol used different anchors")
    if artifact.get("rho") not in TDL_RHOS:
        raise RuntimeError("teaching protocol selected an invalid distortion")
    return artifact


def measure_context_id():
    """External TRAIN-only artifacts that current caches depend on."""
    protocols = {
        "contextual_frontier_protocol_v9": FRT_PROTOCOL_PATH,
        "spectral_epiplexity_protocol_v3": SP3_PROTOCOL_PATH,
    }
    return ({name: _file_id(path) for name, path in protocols.items()}
            if all(os.path.exists(path) for path in protocols.values()) else None)


def build_teaching_protocol():
    """Choose the remaining-KL target rho using two unscored TRAIN-only anchors."""
    if abs(_tdl_rec_bound(0.0) - 5.21) > 1e-12:
        raise RuntimeError("REC zero-KL accounting failed")
    if [_tdl_stop_bits(i) for i in (1, 2, 3, 4, 16)] != [1, 4, 4, 5, 9]:
        raise RuntimeError("Elias-delta accounting failed")
    a, b = _tdl_rows()
    directions = (("AtoB", a, b), ("BtoA", b, a))
    os.makedirs(os.path.dirname(TDL_PROTOCOL_PATH), exist_ok=True)
    diagnostics = []
    for anchor_path in TDL_ANCHORS:
        ckpt = torch.load(anchor_path, map_location="cpu", weights_only=False)
        teacher = torch.compile(load_model(ckpt), dynamic=False)
        native_kl = _tdl_kl(teacher, teacher, a[:TDL_BATCH])
        if native_kl >= 1e-6:
            raise RuntimeError(f"Q=P unit gate failed: {native_kl:g}")
        aligned = [[_tdl_path(ckpt, teacher, teach, audit, seed, label=label)
                    for label, teach, audit in directions] for seed in TDL_SEEDS]
        nulls = [_tdl_path(ckpt, teacher, teach, audit, TDL_SEEDS[0],
                           shuffle=True, label=label)
                 for label, teach, audit in directions]
        summaries = {rho: _tdl_summary(aligned, nulls, rho) for rho in TDL_RHOS}
        diagnostics.append({"anchor": anchor_path, "native_kl": native_kl,
                            "summaries": summaries})
        del teacher, ckpt
        torch.cuda.empty_cache()

    rho = next((rho for rho in TDL_RHOS
                if all(item["summaries"][rho] is not None
                       and item["summaries"][rho]["margin"] >= TDL_SHUFFLE_MARGIN
                       for item in diagnostics)), None)
    if rho is None:
        failed = {"version": TDL_ARTIFACT_VERSION, "config": _tdl_config(),
                  "train_id": _file_id(paths.TRAIN_FILE),
                  "anchor_ids": tuple(_file_id(path) for path in TDL_ANCHORS),
                  "diagnostics": diagnostics}
        torch.save(failed, TDL_PROTOCOL_PATH + ".failed")
        raise RuntimeError("no frozen rho passed both anchor gates")

    artifact = {"version": TDL_ARTIFACT_VERSION, "config": _tdl_config(),
                "train_id": _file_id(paths.TRAIN_FILE),
                "anchor_ids": tuple(_file_id(path) for path in TDL_ANCHORS),
                "rho": rho, "diagnostics": diagnostics}
    tmp = f"{TDL_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, TDL_PROTOCOL_PATH)
    print(f"saved {TDL_PROTOCOL_PATH} rho={rho} diagnostics={diagnostics}", flush=True)


def _teaching_stats(ckpt):
    key = id(ckpt)
    if key in _TDL_CACHE:
        return _TDL_CACHE[key]
    rho = _tdl_protocol()["rho"]
    teacher = torch.compile(load_model(ckpt), dynamic=False)
    a, b = _tdl_rows()
    directions = (("AtoB", a, b), ("BtoA", b, a))
    paths = [[_tdl_path(ckpt, teacher, teach, audit, seed,
                        stop_ratio=rho, label=label)
              for label, teach, audit in directions] for seed in TDL_SEEDS]
    nulls = [_tdl_path(ckpt, teacher, teach, audit, TDL_SEEDS[0],
                       shuffle=True, label=label)
             for label, teach, audit in directions]
    summary = _tdl_summary(paths, nulls, rho)
    if summary is None:
        raise RuntimeError(f"TDL target rho={rho} was not reached: {paths}")
    codes = summary["codes"]
    per_seed = [sum(pair) / 2 for pair in codes]
    per_fold = [sum(codes[seed][fold] for seed in range(2)) / 2
                for fold in range(2)]
    stats = {
        "teaching_codelength": summary["mean_code"],
        "teaching_seed_delta": per_seed[0] - per_seed[1],
        "teaching_fold_delta": per_fold[0] - per_fold[1],
        "teaching_shuffle_margin": summary["margin"],
    }
    compact = [[(path["label"], path["seed"], path["curve"][-1])
                for path in pair] for pair in paths]
    null_compact = [(path["label"], path["curve"][-1]) for path in nulls]
    print(f"teaching rho={rho} paths={compact} nulls={null_compact} "
          f"summary={summary} stats={stats}", flush=True)
    del teacher
    torch.cuda.empty_cache()
    _TDL_CACHE[key] = stats
    return stats


def teaching_codelength(ckpt):
    return _teaching_stats(ckpt)["teaching_codelength"]


def teaching_seed_delta(ckpt):
    return _teaching_stats(ckpt)["teaching_seed_delta"]


def teaching_fold_delta(ckpt):
    return _teaching_stats(ckpt)["teaching_fold_delta"]


def teaching_shuffle_margin(ckpt):
    return _teaching_stats(ckpt)["teaching_shuffle_margin"]


def _rct_config():
    return {
        "length": RCT_LEN, "rows": RCT_ROWS, "marginal_rows": RCT_BASE_ROWS,
        "batch": RCT_BATCH, "epochs": RCT_EPOCHS, "rhos": RCT_RHOS,
        "student": (RCT_STUDENT_LAYERS, RCT_STUDENT_WIDTH, RCT_STUDENT_HEADS),
        "seeds": RCT_SEEDS, "selection_seed": RCT_SELECTION_SEED,
        "optimizer": (3e-4, (0.9, 0.95), 0.0),
        "packet": ("row_max_logq0", "little_endian_fp16", 16),
        "rec_bound": (2.0, 5.21), "null_rolls": RCT_NULL_ROLLS,
        "gates": (RCT_PACKET_KL_MAX, RCT_PACKET_REL_MAX, RCT_R0_MIN,
                  RCT_DECOMP_TOL, RCT_LEAKAGE_MAX, RCT_NULL_RECOVERY_MAX,
                  RCT_SHUFFLE_MARGIN, RCT_CODE_CV_MAX),
    }


def _rct_rows():
    """Frozen disjoint A, B, and position-marginal TRAIN shards."""
    rows = load_all_seqs(paths.TRAIN_FILE, SEQ_LEN)
    g = torch.Generator().manual_seed(RCT_SELECTION_SEED)
    count = 2 * RCT_ROWS + RCT_BASE_ROWS
    ids = torch.randperm(len(rows), generator=g)[:count]
    rows = rows[ids, :RCT_LEN].contiguous()
    a = rows[:RCT_ROWS]
    b = rows[RCT_ROWS:2 * RCT_ROWS]
    marginal = rows[2 * RCT_ROWS:]
    return a, b, marginal


def _rct_raw_forward(self, idx):
    """The public residual GPT with an unbounded linear logit head."""
    _, length = idx.size()
    cos_sin = self.cos[:, :length], self.sin[:, :length]
    x = norm(self.transformer.wte(idx))
    x0 = x
    for i, block in enumerate(self.transformer.h):
        x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
        ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
        x = block(x, ve, cos_sin, self.window_sizes[i])
    x = norm(x)
    return self.lm_head(x)[..., :self.config.vocab_size].float()


def _rct_student(ckpt, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    config = GPTConfig(
        sequence_len=RCT_LEN, vocab_size=ckpt["config"]["vocab_size"],
        n_layer=RCT_STUDENT_LAYERS, n_head=RCT_STUDENT_HEADS,
        n_kv_head=RCT_STUDENT_HEADS, n_embd=RCT_STUDENT_WIDTH,
        window_pattern="L" * RCT_STUDENT_LAYERS)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    with torch.no_grad():
        model.lm_head.weight.zero_()
    model.forward = _rct_raw_forward.__get__(model, GPT)
    return torch.compile(model, dynamic=False)


@torch.no_grad()
def _rct_packet(teacher, rows):
    """Encode q0 as canonical little-endian row-major binary16 log probabilities."""
    if sys.byteorder != "little":
        raise RuntimeError("v7 packet requires a little-endian host")
    logsum = None
    teacher.eval()
    for i in range(0, len(rows), RCT_BATCH):
        x = rows[i:i + RCT_BATCH].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logq = F.log_softmax(teacher(x).float(), dim=-1)
        batch = torch.logsumexp(logq, dim=0)
        logsum = batch if logsum is None else torch.logaddexp(logsum, batch)
    logq0 = logsum - math.log(len(rows))
    logq0 = F.log_softmax(logq0, dim=-1)
    centered = logq0 - logq0.amax(dim=-1, keepdim=True)
    packet = centered.half().contiguous().cpu()
    if not torch.isfinite(packet).all():
        raise RuntimeError("non-finite contextual marginal packet")
    raw = packet.numpy().tobytes(order="C")
    if len(raw) != 2 * packet.numel():
        raise RuntimeError("wrong contextual marginal packet length")
    packet_hash = hashlib.sha256(raw).hexdigest()
    replay = torch.frombuffer(bytearray(raw), dtype=torch.float16).clone()
    replay = replay.reshape(packet.shape)
    replay_raw = replay.numpy().tobytes(order="C")
    if replay_raw != raw or hashlib.sha256(replay_raw).hexdigest() != packet_hash:
        raise RuntimeError("contextual marginal packet byte round-trip failed")
    logu = F.log_softmax(replay.cuda().float(), dim=-1)
    if not torch.isfinite(logu).all():
        raise RuntimeError("non-finite decoded contextual marginal")
    q0 = logq0.exp()
    packet_kl = (q0 * (logq0 - logu)).sum(-1).double().mean().item()
    if not math.isfinite(packet_kl) or packet_kl < -1e-7:
        raise RuntimeError(f"invalid contextual packet KL: {packet_kl}")
    packet_kl = max(packet_kl, 0.0)
    if packet_kl > RCT_PACKET_KL_MAX:
        raise RuntimeError(f"contextual packet KL gate failed: {packet_kl:g}")
    return logu, {
        "bits": 16 * packet.numel(), "bytes": len(raw), "sha256": packet_hash,
        "packet_kl": packet_kl,
    }


def _rct_unit_gates():
    """Small algebra/accounting falsifiers independent of any checkpoint."""
    if abs(_tdl_rec_bound(0.0) - 5.21) > 1e-12:
        raise RuntimeError("v7 REC zero-KL accounting failed")
    if [_tdl_stop_bits(i) for i in (1, 2, 3, 4, 16)] != [1, 4, 4, 5, 9]:
        raise RuntimeError("v7 Elias-delta accounting failed")
    g = torch.Generator().manual_seed(13579)
    logu = F.log_softmax(torch.randn(2, 3, 11, generator=g), dim=-1)
    logq = F.log_softmax(torch.randn(2, 3, 11, generator=g), dim=-1)
    zero = F.log_softmax(logu + torch.zeros_like(logu), dim=-1)
    zero_tokens = (logu.exp() * (logu - zero)).sum(-1)
    zero_kl = zero_tokens.double().mean().item()
    zero_mu = max(zero_tokens.double().sum().item() / math.log(2), 0.0)
    zero_charge = _tdl_rec_bound(zero_mu)
    residual = logq - logu
    replay = F.log_softmax(logu + residual, dim=-1)
    replay_kl = (logq.exp() * (logq - replay)).sum(-1).double().mean().item()
    if (abs(zero_kl) > 1e-6 or abs(zero_charge - 5.21) > 1e-5
            or replay_kl > 1e-7):
        raise RuntimeError(f"v7 reconstruction gate failed: {zero_kl=}, "
                           f"{zero_charge=}, {replay_kl=}")
    return {"zero_kl": zero_kl, "zero_mu_bits": zero_mu,
            "zero_charge_bits": zero_charge,
            "synthetic_replay_kl": replay_kl}


@torch.no_grad()
def _rct_audit(teacher, student, rows, logu, return_qbar=False,
               target_rows=None):
    """Joint minus marginal KL, isolating context-dependent predictive mismatch."""
    teacher.eval()
    if student is not None:
        student.eval()
    vocab = logu.shape[-1]
    qsum = torch.zeros(RCT_LEN, vocab, device="cuda", dtype=torch.float64)
    psum = torch.zeros_like(qsum)
    joint = range_sum = 0.0
    range_max = 0.0
    range_over = 0
    for i in range(0, len(rows), RCT_BATCH):
        x = rows[i:i + RCT_BATCH].cuda()
        target_x = (x if target_rows is None else
                    target_rows[i:i + RCT_BATCH].cuda())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_logits = teacher(target_x)
            s = student(x) if student is not None else None
        logq = F.log_softmax(q_logits.float(), dim=-1)
        logp = (logu.unsqueeze(0).expand_as(logq) if s is None else
                F.log_softmax(logu.unsqueeze(0) + s.float(), dim=-1))
        q, p = logq.exp(), logp.exp()
        joint += (q * (logq - logp)).sum(-1).double().sum().item()
        qsum += q.double().sum(0)
        psum += p.double().sum(0)
        required = logq - logu.unsqueeze(0)
        width = required.amax(-1) - required.amin(-1)
        range_sum += width.double().sum().item()
        range_max = max(range_max, width.max().item())
        range_over += (width > 30).sum().item()
    qbar = qsum / len(rows)
    pbar = psum / len(rows)
    qbar /= qbar.sum(-1, keepdim=True)
    pbar /= pbar.sum(-1, keepdim=True)
    logqbar, logpbar = qbar.log(), pbar.log()
    marginal = (qbar * (logqbar - logpbar)).sum(-1).mean().item()
    joint /= rows.numel()
    context = joint - marginal
    if not all(math.isfinite(x) for x in (joint, marginal, context)):
        raise RuntimeError(f"non-finite v7 audit: {joint=}, {marginal=}, {context=}")
    if min(joint, marginal) < -1e-7 or context < -1e-7:
        raise RuntimeError(f"negative v7 KL: {joint=}, {marginal=}, {context=}")
    result = {
        "joint": max(joint, 0.0), "marginal": max(marginal, 0.0),
        "context": max(context, 0.0),
        "required_logit_range_mean": range_sum / rows.numel(),
        "required_logit_range_max": range_max,
        "required_logit_range_gt30": range_over / rows.numel(),
    }
    if return_qbar:
        result["qbar"] = qbar
    return result


@torch.no_grad()
def _rct_context_mi(teacher, rows, qbar):
    logqbar = qbar.log()
    total = 0.0
    teacher.eval()
    for i in range(0, len(rows), RCT_BATCH):
        x = rows[i:i + RCT_BATCH].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logq = F.log_softmax(teacher(x).float(), dim=-1)
        q = logq.exp()
        total += (q * (logq - logqbar.unsqueeze(0))).sum(-1).double().sum().item()
    value = total / rows.numel()
    if not math.isfinite(value) or value < -1e-7:
        raise RuntimeError(f"invalid direct contextual MI: {value}")
    return max(value, 0.0)


def _rct_baseline_diagnostics(teacher, rows, logu, packet_kl, label):
    audit = _rct_audit(teacher, None, rows, logu, return_qbar=True)
    qbar = audit.pop("qbar")
    context_mi = _rct_context_mi(teacher, rows, qbar)
    del qbar
    decomposition_error = abs(audit["joint"] -
                              (context_mi + audit["marginal"]))
    leakage = audit["marginal"] / audit["joint"]
    packet_fraction = packet_kl / audit["joint"]
    if context_mi <= RCT_R0_MIN:
        raise RuntimeError(f"v7 {label} contextual signal gate failed: {context_mi:g}")
    if decomposition_error > RCT_DECOMP_TOL:
        raise RuntimeError(f"v7 {label} decomposition failed: {decomposition_error:g}")
    if leakage > RCT_LEAKAGE_MAX:
        raise RuntimeError(f"v7 {label} marginal leakage failed: {leakage:g}")
    if packet_fraction > RCT_PACKET_REL_MAX:
        raise RuntimeError(f"v7 {label} relative packet KL failed: {packet_fraction:g}")
    return {**audit, "context_mi": context_mi,
            "decomposition_error": decomposition_error,
            "leakage_fraction": leakage, "packet_fraction": packet_fraction}


@torch.no_grad()
def _rct_message(teacher, student, inputs, targets, logu, generator):
    """Price Q against decoded P and direct-sample the hard REC payload."""
    teacher.eval()
    student.eval()
    x, target_x = inputs.cuda(), targets.cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q_logits, s = teacher(target_x), student(x)
    logq = F.log_softmax(q_logits.float(), dim=-1)
    logp = F.log_softmax(logu.unsqueeze(0) + s.float(), dim=-1)
    q = logq.exp()
    total_nats = (q * (logq - logp)).sum(-1).double().sum().item()
    if not math.isfinite(total_nats) or total_nats < -1e-7:
        raise RuntimeError(f"invalid v7 REC block KL: {total_nats}")
    labels = torch.multinomial(q.flatten(0, -2), 1, generator=generator)
    kl_bits = max(total_nats / math.log(2), 0.0)
    return labels.view(inputs.shape).cpu(), _tdl_rec_bound(kl_bits), kl_bits


def _rct_update(student, optimizer, rows, labels, logu):
    """Decoder update: only public prompts, decoded packet, and hard labels enter."""
    student.train()
    x, y = rows.cuda(), labels.cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = student(x)
        loss = F.cross_entropy(
            (logu.unsqueeze(0) + logits.float()).flatten(0, -2), y.flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def _rct_state_hash(student):
    model = getattr(student, "_orig_mod", student)
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _rct_decoder_replay_gate(ckpt, rows, logu):
    """Two teacher-free decoders must replay identical messages bit-for-bit."""
    g = torch.Generator().manual_seed(24680)
    labels = [torch.randint(ckpt["config"]["vocab_size"],
                            (RCT_BATCH, RCT_LEN), generator=g) for _ in range(2)]

    def replay():
        student = _rct_student(ckpt, RCT_SEEDS[0])
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zero = student(rows[:RCT_BATCH].cuda())
            zero_max = zero.abs().max().item()
            logp = F.log_softmax(logu.unsqueeze(0) + zero.float(), dim=-1)
            zero_kl = (logu.exp() * (logu - logp[0])).sum(-1).double().mean().item()
        if zero_max != 0.0 or abs(zero_kl) > 1e-6:
            raise RuntimeError(f"v7 zero-head gate failed: {zero_max=}, {zero_kl=}")
        optimizer = torch.optim.AdamW(
            student.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
        for hard in labels:
            _rct_update(student, optimizer, rows[:RCT_BATCH], hard, logu)
        state = _rct_state_hash(student)
        del student, optimizer
        torch.cuda.empty_cache()
        return state, zero_kl

    first, zero_kl = replay()
    second, _ = replay()
    if first != second:
        raise RuntimeError(f"v7 decoder replay hash mismatch: {first} != {second}")
    return {"state_sha256": first, "zero_head_kl": zero_kl}


def _rct_path(ckpt, teacher, teach, audit, logu, r0, seed, roll=0,
              stop_ratio=None, label=""):
    student = _rct_student(ckpt, seed)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
    sample_g = torch.Generator(device="cuda").manual_seed(seed + 1)
    order_g = torch.Generator().manual_seed(seed + 2)
    initial = _rct_audit(teacher, student, audit, logu)
    if abs(initial["context"] - r0) > RCT_DECOMP_TOL:
        raise RuntimeError(f"v7 zero-head R0 mismatch: {initial['context']=}, {r0=}")
    curve = [{"epoch": 0, "messages": 0, "code_bits": 0.0,
              "context_r": r0, "ratio": 1.0, "recovery": 0.0}]
    cumulative = 0.0
    messages = 0
    for epoch in range(1, RCT_EPOCHS + 1):
        order = torch.randperm(RCT_ROWS, generator=order_g)
        for i in range(0, RCT_ROWS, RCT_BATCH):
            ids = order[i:i + RCT_BATCH]
            inputs = teach[ids]
            targets = teach[(ids + roll) % RCT_ROWS] if roll else inputs
            labels, bits, raw_kl = _rct_message(
                teacher, student, inputs, targets, logu, sample_g)
            if not (math.isfinite(bits) and bits > 0 and
                    math.isfinite(raw_kl) and raw_kl >= 0):
                raise RuntimeError(f"invalid v7 code increment: {bits=}, {raw_kl=}")
            cumulative += bits
            messages += 1
            _rct_update(student, optimizer, inputs, labels, logu)
        current = _rct_audit(teacher, student, audit, logu)
        ratio = current["context"] / r0
        point = {"epoch": epoch, "messages": messages,
                 "code_bits": cumulative + _tdl_stop_bits(messages),
                 "context_r": current["context"], "ratio": ratio,
                 "recovery": 1 - ratio}
        curve.append(point)
        print(f"rct {label} seed={seed} roll={roll} epoch={epoch} "
              f"ratio={ratio:.5f} code={point['code_bits']:.0f}", flush=True)
        if stop_ratio is not None and ratio <= stop_ratio:
            break
    if not all(math.isfinite(value) for point in curve for value in point.values()):
        raise RuntimeError(f"non-finite v7 curve: {curve}")
    result = {"label": label, "seed": seed, "roll": roll, "r0": r0,
              "curve": curve}
    del student, optimizer
    torch.cuda.empty_cache()
    return result


def _rct_hit(path, rho):
    return next((point for point in path["curve"][1:]
                 if point["ratio"] <= rho), None)


def _rct_summary(paths, nulls, rho):
    hits = [[_rct_hit(path, rho) for path in pair] for pair in paths]
    if any(hit is None for pair in hits for hit in pair):
        return None
    codes = [[hit["code_bits"] for hit in pair] for pair in hits]
    flat = [code for pair in codes for code in pair]
    mean_code = sum(flat) / len(flat)
    cv = math.sqrt(sum((code - mean_code) ** 2 for code in flat) / len(flat))
    cv /= mean_code
    aligned_recovery = sum(1 - hit["ratio"] for pair in hits for hit in pair) / 4
    null_recovery = {}
    for roll, seed_paths in nulls.items():
        recoveries = []
        for path in (path for pair in seed_paths for path in pair):
            affordable = [point for point in path["curve"]
                          if point["code_bits"] <= mean_code]
            recoveries.append(affordable[-1]["recovery"])
        null_recovery[roll] = sum(recoveries) / len(recoveries)
    strongest = max(null_recovery.values())
    return {"codes": codes, "mean_code": mean_code, "code_cv": cv,
            "aligned_recovery": aligned_recovery,
            "null_recovery": null_recovery, "strongest_null": strongest,
            "margin": aligned_recovery - strongest}


def _rct_summary_passes(summary):
    return (summary is not None
            and summary["code_cv"] <= RCT_CODE_CV_MAX
            and summary["strongest_null"] <= RCT_NULL_RECOVERY_MAX
            and summary["margin"] >= RCT_SHUFFLE_MARGIN)


def _rct_runtime():
    return {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
    }


def _rct_protocol():
    failed = RCT_PROTOCOL_PATH + ".failed"
    if not os.path.exists(RCT_PROTOCOL_PATH):
        raise RuntimeError(
            "missing v7 protocol; run python measures.py --build-contextual-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(RCT_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed v7 calibration {failed}")
    artifact = torch.load(RCT_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    if artifact.get("version") != RCT_ARTIFACT_VERSION:
        raise RuntimeError(f"stale v7 protocol {RCT_PROTOCOL_PATH}")
    if artifact.get("config") != _rct_config():
        raise RuntimeError("v7 protocol used another configuration")
    if artifact.get("runtime") != _rct_runtime():
        raise RuntimeError("v7 protocol used another decoder runtime")
    if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
        raise RuntimeError("v7 protocol used different TRAIN data")
    if artifact.get("anchor_ids") != tuple(_file_id(path) for path in RCT_ANCHORS):
        raise RuntimeError("v7 protocol used different anchors")
    if artifact.get("rho") not in RCT_RHOS:
        raise RuntimeError("v7 protocol selected an invalid distortion")
    return artifact


def build_contextual_teaching_protocol():
    """Freeze the hardest anchor-safe contextual distortion target using TRAIN only."""
    unit = _rct_unit_gates()
    a, b, marginal = _rct_rows()
    os.makedirs(os.path.dirname(RCT_PROTOCOL_PATH), exist_ok=True)
    diagnostics = []
    base = {
        "version": RCT_ARTIFACT_VERSION, "config": _rct_config(),
        "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
        "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
        "unit_gates": unit,
    }
    try:
        for anchor_path in RCT_ANCHORS:
            ckpt = torch.load(anchor_path, map_location="cpu", weights_only=False)
            teacher = torch.compile(load_model(ckpt), dynamic=False)
            logu, packet = _rct_packet(teacher, marginal)
            expected_bits = 16 * RCT_LEN * ckpt["config"]["vocab_size"]
            if packet["bits"] != expected_bits:
                raise RuntimeError(f"wrong v7 packet bill: {packet['bits']} != {expected_bits}")
            baseline = {
                "A": _rct_baseline_diagnostics(
                    teacher, a, logu, packet["packet_kl"], "A"),
                "B": _rct_baseline_diagnostics(
                    teacher, b, logu, packet["packet_kl"], "B"),
            }
            replay = _rct_decoder_replay_gate(ckpt, a, logu)
            folds = (("AtoB", a, b, baseline["B"]["context_mi"]),
                     ("BtoA", b, a, baseline["A"]["context_mi"]))
            aligned = [[_rct_path(ckpt, teacher, teach, audit, logu, r0, seed,
                                  label=label)
                        for label, teach, audit, r0 in folds]
                       for seed in RCT_SEEDS]
            nulls = {
                roll: [[_rct_path(ckpt, teacher, teach, audit, logu, r0, seed,
                                  roll=roll, label=label)
                        for label, teach, audit, r0 in folds]
                       for seed in RCT_SEEDS]
                for roll in RCT_NULL_ROLLS
            }
            summaries = {rho: _rct_summary(aligned, nulls, rho)
                         for rho in RCT_RHOS}
            diagnostics.append({"anchor": anchor_path, "packet": packet,
                                "baseline": baseline, "decoder_replay": replay,
                                "summaries": summaries})
            del teacher, ckpt, logu
            torch.cuda.empty_cache()
        rho = next((rho for rho in RCT_RHOS
                    if all(_rct_summary_passes(item["summaries"][rho])
                           for item in diagnostics)), None)
        if rho is None:
            raise RuntimeError("no frozen rho passed every v7 anchor gate")
    except Exception as exc:
        torch.save({**base, "diagnostics": diagnostics, "error": repr(exc)},
                   RCT_PROTOCOL_PATH + ".failed")
        raise

    artifact = {**base, "rho": rho, "diagnostics": diagnostics}
    tmp = f"{RCT_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, RCT_PROTOCOL_PATH)
    print(f"saved {RCT_PROTOCOL_PATH} rho={rho}", flush=True)


def _contextual_teaching_stats(ckpt):
    key = id(ckpt)
    if key in _RCT_CACHE:
        return _RCT_CACHE[key]
    rho = _rct_protocol()["rho"]
    teacher = torch.compile(load_model(ckpt), dynamic=False)
    a, b, marginal = _rct_rows()
    logu, packet = _rct_packet(teacher, marginal)
    expected_bits = 16 * RCT_LEN * ckpt["config"]["vocab_size"]
    if packet["bits"] != expected_bits:
        raise RuntimeError(f"wrong v7 packet bill: {packet['bits']} != {expected_bits}")
    baseline = {
        "A": _rct_baseline_diagnostics(
            teacher, a, logu, packet["packet_kl"], "A"),
        "B": _rct_baseline_diagnostics(
            teacher, b, logu, packet["packet_kl"], "B"),
    }
    folds = (("AtoB", a, b, baseline["B"]["context_mi"]),
             ("BtoA", b, a, baseline["A"]["context_mi"]))
    aligned = [[_rct_path(ckpt, teacher, teach, audit, logu, r0, seed,
                          stop_ratio=rho, label=label)
                for label, teach, audit, r0 in folds]
               for seed in RCT_SEEDS]
    nulls = {
        roll: [[_rct_path(ckpt, teacher, teach, audit, logu, r0, seed,
                          roll=roll, label=label)
                for label, teach, audit, r0 in folds]
               for seed in RCT_SEEDS]
        for roll in RCT_NULL_ROLLS
    }
    summary = _rct_summary(aligned, nulls, rho)
    if summary is None:
        raise RuntimeError(f"v7 target rho={rho} was not reached by every aligned path")
    if (summary["code_cv"] > RCT_CODE_CV_MAX
            or summary["strongest_null"] > RCT_NULL_RECOVERY_MAX):
        raise RuntimeError(f"v7 candidate reliability gate failed: {summary}")
    codes = summary["codes"]
    per_seed = [sum(pair) / 2 for pair in codes]
    per_fold = [sum(codes[seed][fold] for seed in range(2)) / 2
                for fold in range(2)]
    stats = {
        "contextual_teaching_codelength": summary["mean_code"],
        "contextual_seed_delta": per_seed[0] - per_seed[1],
        "contextual_fold_delta": per_fold[0] - per_fold[1],
        "contextual_derangement_margin": summary["margin"],
        "contextual_marginal_leakage": max(
            baseline["A"]["leakage_fraction"], baseline["B"]["leakage_fraction"]),
        "contextual_packet_kl": packet["packet_kl"],
        "contextual_total_codelength": packet["bits"] + summary["mean_code"],
        "contextual_code_cv": summary["code_cv"],
        "contextual_strongest_null_recovery": summary["strongest_null"],
    }
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite v7 stats: {stats}")
    print(f"contextual teaching rho={rho} packet={packet} baseline={baseline} "
          f"summary={summary} stats={stats}", flush=True)
    del teacher, logu
    torch.cuda.empty_cache()
    _RCT_CACHE[key] = stats
    return stats


def _fct_config():
    return {
        "length": RCT_LEN, "rows": RCT_ROWS, "batch": RCT_BATCH,
        "epochs": RCT_EPOCHS, "rhos": RCT_RHOS,
        "student": (RCT_STUDENT_LAYERS, RCT_STUDENT_WIDTH, RCT_STUDENT_HEADS),
        "seeds": RCT_SEEDS, "selection_seed": RCT_SELECTION_SEED,
        "optimizer": (3e-4, (0.9, 0.95), 0.0),
        "packets": ("A_and_B", "row_max_logqbar", "little_endian_fp16", 16),
        "transductive": True, "rec_bound": (2.0, 5.21),
        "null_rolls": RCT_NULL_ROLLS,
        "gates": (RCT_PACKET_KL_MAX, RCT_PACKET_REL_MAX, RCT_R0_MIN,
                  RCT_DECOMP_TOL, RCT_LEAKAGE_MAX, RCT_NULL_RECOVERY_MAX,
                  RCT_SHUFFLE_MARGIN, RCT_CODE_CV_MAX, 0.10, 1e-6),
    }


def _fct_rows():
    rows = load_all_seqs(paths.TRAIN_FILE, SEQ_LEN)
    g = torch.Generator().manual_seed(RCT_SELECTION_SEED)
    ids = torch.randperm(len(rows), generator=g)[:2 * RCT_ROWS]
    rows = rows[ids, :RCT_LEN].contiguous()
    return rows[:RCT_ROWS], rows[RCT_ROWS:]


def _fct_path(ckpt, teacher, teach, audit, logu_source, logu_target, r0,
              seed, roll=0, stop_ratio=None, label=""):
    """One independent source-trained, target-reconstructed transductive path."""
    student = _rct_student(ckpt, seed)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
    sample_g = torch.Generator(device="cuda").manual_seed(seed + 1)
    order_g = torch.Generator().manual_seed(seed + 2)
    source_targets = torch.roll(teach, shifts=-roll, dims=0) if roll else teach
    target_initial = _rct_audit(teacher, student, audit, logu_target)
    source_initial = _rct_audit(
        teacher, student, teach, logu_source, target_rows=source_targets)
    if abs(target_initial["context"] - r0) > RCT_DECOMP_TOL:
        raise RuntimeError(f"v8 zero-head R0 mismatch: "
                           f"{target_initial['context']=}, {r0=}")
    curve = [{"epoch": 0, "messages": 0, "code_bits": 0.0,
              "context_r": r0, "ratio": 1.0, "recovery": 0.0,
              "source_joint": source_initial["joint"],
              "source_marginal": source_initial["marginal"]}]
    cumulative = 0.0
    messages = 0
    for epoch in range(1, RCT_EPOCHS + 1):
        order = torch.randperm(RCT_ROWS, generator=order_g)
        for i in range(0, RCT_ROWS, RCT_BATCH):
            ids = order[i:i + RCT_BATCH]
            inputs = teach[ids]
            targets = teach[(ids + roll) % RCT_ROWS] if roll else inputs
            labels, bits, raw_kl = _rct_message(
                teacher, student, inputs, targets, logu_source, sample_g)
            if not (math.isfinite(bits) and bits > 0 and
                    math.isfinite(raw_kl) and raw_kl >= 0):
                raise RuntimeError(f"invalid v8 code increment: {bits=}, {raw_kl=}")
            cumulative += bits
            messages += 1
            _rct_update(student, optimizer, inputs, labels, logu_source)
        target = _rct_audit(teacher, student, audit, logu_target)
        source = _rct_audit(
            teacher, student, teach, logu_source, target_rows=source_targets)
        ratio = target["context"] / r0
        point = {"epoch": epoch, "messages": messages,
                 "code_bits": cumulative + _tdl_stop_bits(messages),
                 "context_r": target["context"], "ratio": ratio,
                 "recovery": 1 - ratio, "source_joint": source["joint"],
                 "source_marginal": source["marginal"]}
        curve.append(point)
        print(f"fct {label} seed={seed} roll={roll} epoch={epoch} "
              f"ratio={ratio:.5f} code={point['code_bits']:.0f} "
              f"source_marg={source['marginal']:.6g}", flush=True)
        if stop_ratio is not None and ratio <= stop_ratio:
            break
    if not all(math.isfinite(value) for point in curve for value in point.values()):
        raise RuntimeError(f"non-finite v8 curve: {curve}")
    result = {"label": label, "seed": seed, "roll": roll, "r0": r0,
              "curve": curve}
    del student, optimizer
    torch.cuda.empty_cache()
    return result


def _fct_summary(paths, nulls, rho):
    hits = [[_rct_hit(path, rho) for path in pair] for pair in paths]
    if any(hit is None for pair in hits for hit in pair):
        return None
    codes = [[hit["code_bits"] for hit in pair] for pair in hits]
    flat = [code for pair in codes for code in pair]
    mean_code = sum(flat) / len(flat)
    cv = math.sqrt(sum((code - mean_code) ** 2 for code in flat) / len(flat))
    cv /= mean_code
    aligned_recovery = sum(1 - hit["ratio"] for pair in hits for hit in pair) / 4
    selected = [hit for pair in hits for hit in pair]
    null_recovery = {}
    for roll, seed_paths in nulls.items():
        recoveries = []
        for seed in range(2):
            for fold in range(2):
                budget = hits[seed][fold]["code_bits"]
                affordable = [point for point in seed_paths[seed][fold]["curve"]
                              if point["code_bits"] <= budget]
                point = affordable[-1]
                recoveries.append(point["recovery"])
                selected.append(point)
        null_recovery[roll] = sum(recoveries) / len(recoveries)
    strongest = max(null_recovery.values())
    drift_excess = max(point["source_marginal"] -
                       0.10 * point["source_joint"] for point in selected)
    drift_ratio = max(point["source_marginal"] /
                      max(point["source_joint"], 1e-12) for point in selected)
    return {"codes": codes, "mean_code": mean_code, "code_cv": cv,
            "aligned_recovery": aligned_recovery,
            "null_recovery": null_recovery, "strongest_null": strongest,
            "margin": aligned_recovery - strongest,
            "source_drift_excess": drift_excess,
            "source_drift_ratio": drift_ratio}


def _fct_anchor_passes(summary):
    return (summary is not None
            and summary["code_cv"] <= RCT_CODE_CV_MAX
            and summary["strongest_null"] <= RCT_NULL_RECOVERY_MAX
            and summary["margin"] >= RCT_SHUFFLE_MARGIN
            and summary["source_drift_excess"] <= 1e-6)


def _fct_protocol():
    failed = FCT_PROTOCOL_PATH + ".failed"
    if not os.path.exists(FCT_PROTOCOL_PATH):
        raise RuntimeError(
            "missing v8 protocol; run python measures.py --build-fold-contextual-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(FCT_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed v8 calibration {failed}")
    artifact = torch.load(FCT_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    if artifact.get("version") != FCT_ARTIFACT_VERSION:
        raise RuntimeError(f"stale v8 protocol {FCT_PROTOCOL_PATH}")
    if artifact.get("config") != _fct_config():
        raise RuntimeError("v8 protocol used another configuration")
    if artifact.get("runtime") != _rct_runtime():
        raise RuntimeError("v8 protocol used another decoder runtime")
    if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
        raise RuntimeError("v8 protocol used different TRAIN data")
    if artifact.get("anchor_ids") != tuple(_file_id(path) for path in RCT_ANCHORS):
        raise RuntimeError("v8 protocol used different anchors")
    if artifact.get("rho") not in RCT_RHOS:
        raise RuntimeError("v8 protocol selected an invalid distortion")
    return artifact


def build_fold_contextual_teaching_protocol():
    """Freeze the transductive two-packet target using only unscored anchors."""
    unit = _rct_unit_gates()
    a, b = _fct_rows()
    os.makedirs(os.path.dirname(FCT_PROTOCOL_PATH), exist_ok=True)
    diagnostics = []
    base = {
        "version": FCT_ARTIFACT_VERSION, "config": _fct_config(),
        "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
        "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
        "unit_gates": unit,
    }
    try:
        for anchor_path in RCT_ANCHORS:
            ckpt = torch.load(anchor_path, map_location="cpu", weights_only=False)
            teacher = torch.compile(load_model(ckpt), dynamic=False)
            logu_a, packet_a = _rct_packet(teacher, a)
            logu_b, packet_b = _rct_packet(teacher, b)
            expected = 16 * RCT_LEN * ckpt["config"]["vocab_size"]
            if packet_a["bits"] != expected or packet_b["bits"] != expected:
                raise RuntimeError("wrong v8 two-packet bill")
            baseline = {
                "A": _rct_baseline_diagnostics(
                    teacher, a, logu_a, packet_a["packet_kl"], "A"),
                "B": _rct_baseline_diagnostics(
                    teacher, b, logu_b, packet_b["packet_kl"], "B"),
            }
            replay = {
                "A": _rct_decoder_replay_gate(ckpt, a, logu_a),
                "B": _rct_decoder_replay_gate(ckpt, b, logu_b),
            }
            folds = (
                ("AtoB", a, b, logu_a, logu_b, baseline["B"]["context_mi"]),
                ("BtoA", b, a, logu_b, logu_a, baseline["A"]["context_mi"]),
            )
            aligned = [[_fct_path(
                ckpt, teacher, teach, audit, source_u, target_u, r0, seed,
                label=label)
                for label, teach, audit, source_u, target_u, r0 in folds]
                for seed in RCT_SEEDS]
            nulls = {
                roll: [[_fct_path(
                    ckpt, teacher, teach, audit, source_u, target_u, r0, seed,
                    roll=roll, label=label)
                    for label, teach, audit, source_u, target_u, r0 in folds]
                    for seed in RCT_SEEDS]
                for roll in RCT_NULL_ROLLS
            }
            summaries = {rho: _fct_summary(aligned, nulls, rho)
                         for rho in RCT_RHOS}
            diagnostics.append({
                "anchor": anchor_path, "packets": {"A": packet_a, "B": packet_b},
                "base_bits": packet_a["bits"] + packet_b["bits"],
                "baseline": baseline, "decoder_replay": replay,
                "summaries": summaries,
            })
            del teacher, ckpt, logu_a, logu_b
            torch.cuda.empty_cache()
        rho = next((rho for rho in RCT_RHOS
                    if all(_fct_anchor_passes(item["summaries"][rho])
                           for item in diagnostics)), None)
        if rho is None:
            raise RuntimeError("no frozen rho passed every v8 anchor gate")
    except Exception as exc:
        torch.save({**base, "diagnostics": diagnostics, "error": repr(exc)},
                   FCT_PROTOCOL_PATH + ".failed")
        raise
    artifact = {**base, "rho": rho, "diagnostics": diagnostics}
    tmp = f"{FCT_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, FCT_PROTOCOL_PATH)
    print(f"saved {FCT_PROTOCOL_PATH} rho={rho}", flush=True)


def _fold_contextual_teaching_stats(ckpt):
    key = id(ckpt)
    if key in _FCT_CACHE:
        return _FCT_CACHE[key]
    rho = _fct_protocol()["rho"]
    teacher = torch.compile(load_model(ckpt), dynamic=False)
    a, b = _fct_rows()
    logu_a, packet_a = _rct_packet(teacher, a)
    logu_b, packet_b = _rct_packet(teacher, b)
    expected = 16 * RCT_LEN * ckpt["config"]["vocab_size"]
    if packet_a["bits"] != expected or packet_b["bits"] != expected:
        raise RuntimeError("wrong v8 two-packet bill")
    baseline = {
        "A": _rct_baseline_diagnostics(
            teacher, a, logu_a, packet_a["packet_kl"], "A"),
        "B": _rct_baseline_diagnostics(
            teacher, b, logu_b, packet_b["packet_kl"], "B"),
    }
    folds = (
        ("AtoB", a, b, logu_a, logu_b, baseline["B"]["context_mi"]),
        ("BtoA", b, a, logu_b, logu_a, baseline["A"]["context_mi"]),
    )
    aligned = [[_fct_path(
        ckpt, teacher, teach, audit, source_u, target_u, r0, seed,
        stop_ratio=rho, label=label)
        for label, teach, audit, source_u, target_u, r0 in folds]
        for seed in RCT_SEEDS]
    nulls = {
        roll: [[_fct_path(
            ckpt, teacher, teach, audit, source_u, target_u, r0, seed,
            roll=roll, label=label)
            for label, teach, audit, source_u, target_u, r0 in folds]
            for seed in RCT_SEEDS]
        for roll in RCT_NULL_ROLLS
    }
    summary = _fct_summary(aligned, nulls, rho)
    if summary is None:
        raise RuntimeError(f"v8 target rho={rho} was not reached by every aligned path")
    if summary["source_drift_excess"] > 1e-6:
        raise RuntimeError(f"v8 source marginal drift gate failed: {summary}")
    codes = summary["codes"]
    per_seed = [sum(pair) / 2 for pair in codes]
    per_fold = [sum(codes[seed][fold] for seed in range(2)) / 2
                for fold in range(2)]
    base_bits = packet_a["bits"] + packet_b["bits"]
    stats = {
        "contextual_teaching_codelength": summary["mean_code"],
        "contextual_seed_delta": per_seed[0] - per_seed[1],
        "contextual_fold_delta": per_fold[0] - per_fold[1],
        "contextual_derangement_margin": summary["margin"],
        "contextual_marginal_leakage": max(
            baseline["A"]["leakage_fraction"], baseline["B"]["leakage_fraction"]),
        "contextual_packet_kl": max(packet_a["packet_kl"], packet_b["packet_kl"]),
        "contextual_total_codelength": base_bits + summary["mean_code"],
        "contextual_code_cv": summary["code_cv"],
        "contextual_strongest_null_recovery": summary["strongest_null"],
        "contextual_source_marginal_drift": summary["source_drift_excess"],
    }
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite v8 stats: {stats}")
    print(f"fold-contextual teaching rho={rho} packets={{'A': {packet_a}, "
          f"'B': {packet_b}}} baseline={baseline} summary={summary} "
          f"stats={stats}", flush=True)
    del teacher, logu_a, logu_b
    torch.cuda.empty_cache()
    _FCT_CACHE[key] = stats
    return stats


def contextual_teaching_codelength(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_teaching_codelength"]


def contextual_seed_delta(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_seed_delta"]


def contextual_fold_delta(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_fold_delta"]


def contextual_derangement_margin(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_derangement_margin"]


def contextual_marginal_leakage(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_marginal_leakage"]


def contextual_packet_kl(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_packet_kl"]


def contextual_total_codelength(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_total_codelength"]


def contextual_code_cv(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_code_cv"]


def contextual_strongest_null_recovery(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_strongest_null_recovery"]


def contextual_source_marginal_drift(ckpt):
    return _fold_contextual_teaching_stats(ckpt)["contextual_source_marginal_drift"]


def _fr_config():
    return {
        "length": RCT_LEN, "rows": RCT_ROWS, "batch": RCT_BATCH,
        "epochs": RCT_EPOCHS, "tiers": FRT_TIERS, "seeds": FRT_SEEDS,
        "selection_seed": RCT_SELECTION_SEED, "null_rolls": FRT_NULL_ROLLS,
        "optimizer": (3e-4, (0.9, 0.95), 0.0),
        "packets": ("A_and_B", "row_max_logqbar", "little_endian_fp16", 16),
        "trace": ("fold_logq", "fp16", FRT_TRACE_KL_MAX),
        "budget": ("conditional_on_both_billed_packets", "exponential",
                   "one_source_context_mi_pass", "source_selected_step_tail"),
        "drift_max": FRT_DRIFT_MAX,
        "gates": ("context_mi_ratio", 0.8, 1.25, "positive_anchor_null_margin",
                  "decoder_replay_each_tier"),
    }


def _fr_config_hash():
    return hashlib.sha256(repr(_fr_config()).encode()).hexdigest()


def _fr_rows():
    rows = load_all_seqs(paths.TRAIN_FILE, SEQ_LEN)
    order = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(RCT_SELECTION_SEED))
    rows = rows[order[:2 * RCT_ROWS], :RCT_LEN].contiguous()
    return rows[:RCT_ROWS], rows[RCT_ROWS:]


def _fr_model_path(ckpt):
    path = ckpt.get("_model_path")
    if not path:
        raise RuntimeError("v9 requires ckpt['_model_path']")
    return path


def _fr_run_dir(ckpt):
    return ckpt.get("_run_dir", os.path.dirname(_fr_model_path(ckpt)))


def _fr_student(ckpt, tier, seed):
    layers, width, heads = tier
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    config = GPTConfig(
        sequence_len=RCT_LEN, vocab_size=ckpt["config"]["vocab_size"],
        n_layer=layers, n_head=heads, n_kv_head=heads, n_embd=width,
        window_pattern="L" * layers)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    with torch.no_grad():
        model.lm_head.weight.zero_()
    model.forward = _rct_raw_forward.__get__(model, GPT)
    return torch.compile(model, dynamic=False)


def _fr_trace_path(ckpt):
    return os.path.join(_fr_run_dir(ckpt), FRT_TRACE_FILENAME)


def _fr_trace_identity(ckpt):
    return {
        "version": FRT_ARTIFACT_VERSION,
        "model": _file_id(_fr_model_path(ckpt)),
        "train": _file_id(paths.TRAIN_FILE),
        "runtime": _rct_runtime(),
        "shape": (2, RCT_ROWS, RCT_LEN, ckpt["config"]["vocab_size"]),
        "selection_seed": RCT_SELECTION_SEED,
    }


def _fr_load_trace(ckpt):
    path = _fr_trace_path(ckpt)
    if not os.path.exists(path):
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity = _fr_trace_identity(ckpt)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    logq = artifact.get("logq")
    if (not isinstance(logq, torch.Tensor) or logq.dtype != torch.float16
            or tuple(logq.shape) != identity["shape"]):
        return None
    return artifact


@torch.no_grad()
def _fr_trace(ckpt):
    artifact = _fr_load_trace(ckpt)
    if artifact is not None:
        return artifact
    a, b = _fr_rows()
    folds = (a, b)
    shape = _fr_trace_identity(ckpt)["shape"]
    logq_trace = torch.empty(shape, dtype=torch.float16)
    teacher = torch.compile(load_model(ckpt), dynamic=False)
    kl_sum = kl_max = 0.0
    try:
        for fold, rows in enumerate(folds):
            for i in range(0, len(rows), RCT_BATCH):
                x = rows[i:i + RCT_BATCH].cuda()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    live = F.log_softmax(teacher(x).float(), dim=-1)
                replay = F.log_softmax(live.half().float(), dim=-1)
                token_kl = (live.exp() * (live - replay)).sum(-1)
                kl_sum += token_kl.double().sum().item()
                kl_max = max(kl_max, token_kl.max().item())
                logq_trace[fold, i:i + len(x)] = live.half().cpu()
    finally:
        del teacher
        torch.cuda.empty_cache()
    trace_kl = max(kl_sum / (2 * RCT_ROWS * RCT_LEN), 0.0)
    kl_max = max(kl_max, 0.0)
    if not all(math.isfinite(value) for value in (trace_kl, kl_max)):
        raise RuntimeError(f"non-finite v9 trace KL: {trace_kl=}, {kl_max=}")
    if kl_max > FRT_TRACE_KL_MAX:
        raise RuntimeError(f"v9 trace KL gate failed: {kl_max:g}")
    artifact = {**_fr_trace_identity(ckpt), "logq": logq_trace,
                "trace_kl": trace_kl, "trace_kl_max": kl_max}
    path = _fr_trace_path(ckpt)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, path)
    del artifact, logq_trace
    return _fr_load_trace(ckpt)


def _fr_decode(logq):
    return F.log_softmax(logq.cuda().float(), dim=-1)


@torch.no_grad()
def _fr_packet(fold_logq):
    if sys.byteorder != "little":
        raise RuntimeError("v9 packet requires a little-endian host")
    logsum = None
    for i in range(0, len(fold_logq), RCT_BATCH):
        batch = torch.logsumexp(_fr_decode(fold_logq[i:i + RCT_BATCH]), dim=0)
        logsum = batch if logsum is None else torch.logaddexp(logsum, batch)
    logq0 = F.log_softmax(logsum - math.log(len(fold_logq)), dim=-1)
    packet = (logq0 - logq0.amax(dim=-1, keepdim=True)).half().cpu().contiguous()
    if not torch.isfinite(packet).all():
        raise RuntimeError("non-finite v9 marginal packet")
    raw = packet.numpy().tobytes(order="C")
    replay = torch.frombuffer(bytearray(raw), dtype=torch.float16).clone()
    replay = replay.reshape(packet.shape)
    if replay.numpy().tobytes(order="C") != raw:
        raise RuntimeError("v9 packet byte round-trip failed")
    logu = F.log_softmax(replay.cuda().float(), dim=-1)
    packet_kl = (logq0.exp() * (logq0 - logu)).sum(-1).double().mean().item()
    packet_kl = max(packet_kl, 0.0)
    if not math.isfinite(packet_kl) or packet_kl > RCT_PACKET_KL_MAX:
        raise RuntimeError(f"v9 packet KL gate failed: {packet_kl:g}")
    return logu, {
        "bits": 16 * packet.numel(), "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(), "packet_kl": packet_kl,
    }


@torch.no_grad()
def _fr_audit(fold_logq, student, rows, logu, roll=0, return_qbar=False):
    if student is not None:
        student.eval()
    vocab = logu.shape[-1]
    qsum = torch.zeros(RCT_LEN, vocab, device="cuda", dtype=torch.float64)
    psum = torch.zeros_like(qsum)
    joint = 0.0
    for i in range(0, len(rows), RCT_BATCH):
        ids = (torch.arange(i, min(i + RCT_BATCH, len(rows))) + roll) % len(rows)
        logq = _fr_decode(fold_logq[ids])
        x = rows[i:i + len(ids)].cuda()
        if student is None:
            logp = logu.unsqueeze(0).expand_as(logq)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                residual = student(x)
            logp = F.log_softmax(logu.unsqueeze(0) + residual.float(), dim=-1)
        q, p = logq.exp(), logp.exp()
        joint += (q * (logq - logp)).sum(-1).double().sum().item()
        qsum += q.double().sum(0)
        psum += p.double().sum(0)
    qbar, pbar = qsum / len(rows), psum / len(rows)
    qbar /= qbar.sum(-1, keepdim=True)
    pbar /= pbar.sum(-1, keepdim=True)
    marginal = (qbar * (qbar.log() - pbar.log())).sum(-1).mean().item()
    joint /= rows.numel()
    context = joint - marginal
    if not all(math.isfinite(value) for value in (joint, marginal, context)):
        raise RuntimeError(f"non-finite v9 audit: {joint=}, {marginal=}, {context=}")
    if min(joint, marginal, context) < -1e-7:
        raise RuntimeError(f"negative v9 audit: {joint=}, {marginal=}, {context=}")
    result = {"joint": max(joint, 0.0), "marginal": max(marginal, 0.0),
              "context": max(context, 0.0)}
    if return_qbar:
        result["qbar"] = qbar
    return result


@torch.no_grad()
def _fr_context_mi(fold_logq, qbar):
    logqbar = qbar.log()
    total = 0.0
    for i in range(0, len(fold_logq), RCT_BATCH):
        logq = _fr_decode(fold_logq[i:i + RCT_BATCH])
        total += (logq.exp() * (logq - logqbar.unsqueeze(0))).sum(-1).double().sum().item()
    value = total / (len(fold_logq) * RCT_LEN)
    if not math.isfinite(value) or value <= RCT_R0_MIN:
        raise RuntimeError(f"invalid v9 contextual MI: {value}")
    return value


def _fr_baseline(fold_logq, rows, logu, packet_kl, label):
    audit = _fr_audit(fold_logq, None, rows, logu, return_qbar=True)
    qbar = audit.pop("qbar")
    context_mi = _fr_context_mi(fold_logq, qbar)
    decomposition = abs(audit["joint"] - context_mi - audit["marginal"])
    leakage = audit["marginal"] / audit["joint"]
    packet_fraction = packet_kl / audit["joint"]
    if decomposition > RCT_DECOMP_TOL:
        raise RuntimeError(f"v9 {label} decomposition failed: {decomposition:g}")
    if leakage > RCT_LEAKAGE_MAX:
        raise RuntimeError(f"v9 {label} marginal leakage failed: {leakage:g}")
    if packet_fraction > RCT_PACKET_REL_MAX:
        raise RuntimeError(f"v9 {label} relative packet KL failed: {packet_fraction:g}")
    return {**audit, "context_mi": context_mi,
            "decomposition_error": decomposition,
            "leakage_fraction": leakage, "packet_fraction": packet_fraction}


@torch.no_grad()
def _fr_message(logq, student, inputs, logu, generator):
    student.eval()
    logq = _fr_decode(logq)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        residual = student(inputs.cuda())
    logp = F.log_softmax(logu.unsqueeze(0) + residual.float(), dim=-1)
    q = logq.exp()
    total_nats = (q * (logq - logp)).sum(-1).double().sum().item()
    if not math.isfinite(total_nats) or total_nats < -1e-7:
        raise RuntimeError(f"invalid v9 REC block KL: {total_nats}")
    labels = torch.multinomial(q.flatten(0, -2), 1, generator=generator)
    kl_bits = max(total_nats / math.log(2), 0.0)
    return labels.view(inputs.shape).cpu(), _tdl_rec_bound(kl_bits), kl_bits


def _fr_decoder_replay_gate(ckpt, rows, logu, tier):
    generator = torch.Generator().manual_seed(24680)
    labels = [torch.randint(ckpt["config"]["vocab_size"],
                            (RCT_BATCH, RCT_LEN), generator=generator)
              for _ in range(2)]

    def replay():
        student = _fr_student(ckpt, tier, FRT_SEEDS[0])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zero = student(rows[:RCT_BATCH].cuda())
        zero_max = zero.abs().max().item()
        logp = F.log_softmax(logu.unsqueeze(0) + zero.float(), dim=-1)
        zero_kl = (logu.exp() * (logu - logp[0])).sum(-1).double().mean().item()
        if zero_max != 0.0 or abs(zero_kl) > 1e-6:
            raise RuntimeError(f"v9 zero-head gate failed: {tier=}, {zero_max=}, {zero_kl=}")
        optimizer = torch.optim.AdamW(
            student.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
        for hard in labels:
            _rct_update(student, optimizer, rows[:RCT_BATCH], hard, logu)
        state = _rct_state_hash(student)
        del student, optimizer
        torch.cuda.empty_cache()
        return state, zero_kl

    first, zero_kl = replay()
    second, _ = replay()
    if first != second:
        raise RuntimeError(f"v9 decoder replay mismatch for {tier}: {first} != {second}")
    return {"state_sha256": first, "zero_head_kl": zero_kl}


def _fr_path(ckpt, tier, seed, label, teach_rows, audit_rows,
             teach_logq, audit_logq, logu_source, logu_target,
             source_r0, target_r0, roll=0):
    student = _fr_student(ckpt, tier, seed)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
    sample_g = torch.Generator(device="cuda").manual_seed(seed + 1)
    order_g = torch.Generator().manual_seed(seed + 2)
    target = _fr_audit(audit_logq, student, audit_rows, logu_target)
    source = _fr_audit(teach_logq, student, teach_rows, logu_source, roll=roll)
    if (abs(target["context"] - target_r0) > RCT_DECOMP_TOL
            or abs(source["context"] - source_r0) > RCT_DECOMP_TOL):
        raise RuntimeError(f"v9 zero-head mismatch: {source=}, {target=}")
    b0_bits = source_r0 * teach_rows.numel() / math.log(2)
    drift = source["marginal"] / max(source["joint"], 1e-12)
    curve = [{"epoch": 0, "messages": 0, "code_bits": 0.0,
              "ratio": 1.0, "source_ratio": source["context"] / source_r0,
              "source_joint": source["joint"],
              "source_marginal": source["marginal"], "source_drift": drift,
              "available": drift <= FRT_DRIFT_MAX}]
    cumulative = 0.0
    messages = 0
    for epoch in range(1, RCT_EPOCHS + 1):
        order = torch.randperm(RCT_ROWS, generator=order_g)
        for i in range(0, RCT_ROWS, RCT_BATCH):
            ids = order[i:i + RCT_BATCH]
            qids = (ids + roll) % RCT_ROWS
            labels, bits, raw_kl = _fr_message(
                teach_logq[qids], student, teach_rows[ids], logu_source, sample_g)
            if not (math.isfinite(bits) and bits > 0
                    and math.isfinite(raw_kl) and raw_kl >= 0):
                raise RuntimeError(f"invalid v9 code increment: {bits=}, {raw_kl=}")
            cumulative += bits
            messages += 1
            _rct_update(student, optimizer, teach_rows[ids], labels, logu_source)
        target = _fr_audit(audit_logq, student, audit_rows, logu_target)
        source = _fr_audit(teach_logq, student, teach_rows, logu_source, roll=roll)
        drift = source["marginal"] / max(source["joint"], 1e-12)
        point = {"epoch": epoch, "messages": messages,
                 "code_bits": cumulative + _tdl_stop_bits(messages),
                 "ratio": target["context"] / target_r0,
                 "source_ratio": source["context"] / source_r0,
                 "source_joint": source["joint"],
                 "source_marginal": source["marginal"], "source_drift": drift,
                 "available": drift <= FRT_DRIFT_MAX}
        curve.append(point)
        print(f"frontier {label} tier={tier[:2]} seed={seed} roll={roll} "
              f"epoch={epoch} ratio={point['ratio']:.5f} "
              f"code={point['code_bits']:.0f} drift={drift:.5f} "
              f"available={point['available']}", flush=True)
    for point in curve:
        if not all(math.isfinite(value) for key, value in point.items()
                   if key != "available"):
            raise RuntimeError(f"non-finite v9 curve: {curve}")
    result = {"label": label, "tier": tier, "seed": seed, "roll": roll,
              "source_r0": source_r0, "target_r0": target_r0,
              "b0_bits": b0_bits, "curve": curve}
    del student, optimizer
    torch.cuda.empty_cache()
    return result


def _fr_source_envelope(curve):
    """Select checkpoints only by source progress; carry their audit ratio verbatim."""
    points = [point for point in curve if point["available"]]
    if not points or points[0]["code_bits"] != 0.0:
        raise RuntimeError("v9 curve has no available zero-bit point")
    answer = []
    best_source = float("inf")
    selected_target = None
    for point in points:
        bits = float(point["code_bits"])
        if answer and bits <= answer[-1][0]:
            raise RuntimeError("v9 curve budgets are not strictly increasing")
        source = float(point["source_ratio"])
        if source < best_source:
            best_source = source
            selected_target = float(point["ratio"])
        answer.append((bits, selected_target))
    return answer


def _fr_expectation(path):
    b0 = float(path["b0_bits"])
    if not math.isfinite(b0) or b0 <= 0:
        raise RuntimeError(f"invalid v9 exponential budget mean: {b0}")
    envelope = _fr_source_envelope(path["curve"])
    score = 0.0
    for (left, ratio), (right, _) in zip(envelope, envelope[1:]):
        score += ratio * (math.exp(-left / b0) - math.exp(-right / b0))
    last_bits, tail = envelope[-1]
    score += tail * math.exp(-last_bits / b0)
    unavailable = sum(not point["available"] for point in path["curve"][1:])
    unavailable /= max(len(path["curve"]) - 1, 1)
    if not all(math.isfinite(value) for value in (score, tail, unavailable)):
        raise RuntimeError("non-finite v9 exponential integral")
    return {"score": score, "tail": tail, "unavailable": unavailable,
            "max_drift": max(point["source_drift"] for point in path["curve"])}


def _fr_fragment_path(ckpt, tier, seed, fold, roll):
    name = f"L{tier[0]}D{tier[1]}_s{seed}_f{fold}_r{roll}.pt"
    return os.path.join(_fr_run_dir(ckpt), FRT_FRAGMENT_DIR, name)


def _fr_fragment_identity(ckpt, trace_path, tier, seed, fold, roll):
    return {
        "version": FRT_ARTIFACT_VERSION,
        "model": _file_id(_fr_model_path(ckpt)), "trace": _file_id(trace_path),
        "config_hash": _fr_config_hash(), "runtime": _rct_runtime(),
        "spec": (tier, seed, fold, roll),
    }


def _fr_cached_path(ckpt, trace_path, tier, seed, fold, roll, build):
    path = _fr_fragment_path(ckpt, tier, seed, fold, roll)
    identity = _fr_fragment_identity(ckpt, trace_path, tier, seed, fold, roll)
    if os.path.exists(path):
        artifact = torch.load(path, map_location="cpu", weights_only=False)
        if all(artifact.get(key) == value for key, value in identity.items()):
            return artifact["path"]
    if build is None:
        raise RuntimeError(f"missing v9 path fragment: {path}")
    result = build()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save({**identity, "path": result}, tmp)
    os.replace(tmp, path)
    return result


def _fr_specs(rolls):
    return [(tier, seed, fold, roll)
            for tier in FRT_TIERS for seed in FRT_SEEDS for fold in range(2)
            for roll in (0, *rolls)]


def _fr_run(ckpt, rolls, selected=None, load_only=False, decoder_replay=False):
    trace = _fr_trace(ckpt)
    rows = _fr_rows()
    logus, packets, baselines = [], [], []
    for fold, label in enumerate(("A", "B")):
        logu, packet = _fr_packet(trace["logq"][fold])
        baseline = _fr_baseline(
            trace["logq"][fold], rows[fold], logu, packet["packet_kl"], label)
        logus.append(logu)
        packets.append(packet)
        baselines.append(baseline)
    ratio = baselines[0]["context_mi"] / baselines[1]["context_mi"]
    if not 0.8 <= ratio <= 1.25:
        raise RuntimeError(f"v9 fold contextual-MI balance failed: {ratio:g}")
    replay = ({tier: _fr_decoder_replay_gate(ckpt, rows[0], logus[0], tier)
               for tier in FRT_TIERS} if decoder_replay else None)
    trace_path = _fr_trace_path(ckpt)
    paths_out = {}
    directions = ((0, 1, "AtoB"), (1, 0, "BtoA"))
    for index, spec in enumerate(_fr_specs(rolls)):
        if selected is not None and index not in selected:
            continue
        tier, seed, fold, roll = spec
        source, target, label = directions[fold]
        build = None if load_only else lambda: _fr_path(
            ckpt, tier, seed, label, rows[source], rows[target],
            trace["logq"][source], trace["logq"][target],
            logus[source], logus[target], baselines[source]["context_mi"],
            baselines[target]["context_mi"], roll=roll)
        paths_out[spec] = _fr_cached_path(
            ckpt, trace_path, tier, seed, fold, roll, build)
    result = {"paths": paths_out, "packets": packets, "baselines": baselines,
              "trace": {key: trace[key] for key in ("trace_kl", "trace_kl_max")},
              "trace_id": _file_id(trace_path), "decoder_replay": replay}
    del logus, trace
    torch.cuda.empty_cache()
    return result


def _fr_summary(run, roll):
    cells = []
    for tier in FRT_TIERS:
        for seed in FRT_SEEDS:
            for fold in range(2):
                aligned = _fr_expectation(run["paths"][(tier, seed, fold, 0)])
                null = _fr_expectation(run["paths"][(tier, seed, fold, roll)])
                cells.append({"tier": tier, "seed": seed, "fold": fold,
                              "aligned": aligned, "null": null})

    def mean(items):
        return sum(items) / len(items)

    primary = mean([cell["aligned"]["score"] for cell in cells])
    seed_values = [mean([cell["aligned"]["score"] for cell in cells
                         if cell["seed"] == seed]) for seed in FRT_SEEDS]
    fold_values = [mean([cell["aligned"]["score"] for cell in cells
                         if cell["fold"] == fold]) for fold in range(2)]
    tier_values = {tier: mean([cell["aligned"]["score"] for cell in cells
                               if cell["tier"] == tier]) for tier in FRT_TIERS}
    null_score = mean([cell["null"]["score"] for cell in cells])
    selected = [cell[mode] for cell in cells for mode in ("aligned", "null")]
    return {
        "primary": primary, "seed_delta": seed_values[0] - seed_values[1],
        "fold_delta": fold_values[0] - fold_values[1],
        "null_margin": null_score - primary, "null_score": null_score,
        "tail_ratio": mean([cell["aligned"]["tail"] for cell in cells]),
        "unavailable_fraction": mean([item["unavailable"] for item in selected]),
        "source_marginal_drift": max(item["max_drift"] for item in selected),
        "packet_kl": max(packet["packet_kl"] for packet in run["packets"]),
        "packet_bits": sum(packet["bits"] for packet in run["packets"]),
        "trace_kl": run["trace"]["trace_kl_max"],
        "marginal_leakage": max(
            baseline["leakage_fraction"] for baseline in run["baselines"]),
        "tier_values": tier_values,
    }


def _fr_anchor_ckpt(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt["_model_path"] = path
    ckpt["_run_dir"] = os.path.dirname(path)
    return ckpt


def _fr_protocol():
    failed = FRT_PROTOCOL_PATH + ".failed"
    if not os.path.exists(FRT_PROTOCOL_PATH):
        raise RuntimeError(
            "missing v9 protocol; run python measures.py --build-frontier-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(FRT_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed v9 calibration {failed}")
    artifact = torch.load(FRT_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    if artifact.get("version") != FRT_ARTIFACT_VERSION:
        raise RuntimeError(f"stale v9 protocol {FRT_PROTOCOL_PATH}")
    if artifact.get("config") != _fr_config():
        raise RuntimeError("v9 protocol used another configuration")
    if artifact.get("runtime") != _rct_runtime():
        raise RuntimeError("v9 protocol used another decoder runtime")
    if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
        raise RuntimeError("v9 protocol used different TRAIN data")
    if artifact.get("anchor_ids") != tuple(_file_id(path) for path in RCT_ANCHORS):
        raise RuntimeError("v9 protocol used different anchors")
    if artifact.get("strongest_roll") not in FRT_NULL_ROLLS:
        raise RuntimeError("v9 protocol selected an invalid null roll")
    return artifact


def build_frontier_protocol(worker=0, workers=1, traces_only=False, finalize=False):
    if not 0 <= worker < workers:
        raise RuntimeError("require 0 <= frontier worker < frontier workers")
    os.makedirs(os.path.dirname(FRT_PROTOCOL_PATH), exist_ok=True)
    if traces_only:
        for index, path in enumerate(RCT_ANCHORS):
            if index % workers != worker:
                continue
            ckpt = _fr_anchor_ckpt(path)
            trace = _fr_trace(ckpt)
            print(f"frontier trace ready {path} id={_file_id(_fr_trace_path(ckpt))} "
                  f"kl={trace['trace_kl_max']:.3g}", flush=True)
            del trace, ckpt
        return

    if not finalize:
        _rct_unit_gates()
        selected = {index for index in range(len(_fr_specs(FRT_NULL_ROLLS)))
                    if index % workers == worker}
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            _fr_run(ckpt, FRT_NULL_ROLLS, selected=selected)
            del ckpt
        if workers > 1:
            print(f"saved v9 anchor shard {worker}/{workers}", flush=True)
            return

    base = {
        "version": FRT_ARTIFACT_VERSION, "config": _fr_config(),
        "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
        "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
        "unit_gates": _rct_unit_gates(),
    }
    diagnostics = []
    try:
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            run = _fr_run(ckpt, FRT_NULL_ROLLS, load_only=True,
                          decoder_replay=True)
            summaries = {roll: _fr_summary(run, roll) for roll in FRT_NULL_ROLLS}
            diagnostics.append({"anchor": path, "trace_id": run["trace_id"],
                                "packets": run["packets"],
                                "baselines": run["baselines"],
                                "decoder_replay": run["decoder_replay"],
                                "summaries": summaries})
            del ckpt, run
        roll_scores = {roll: sum(item["summaries"][roll]["null_score"]
                                 for item in diagnostics) / len(diagnostics)
                       for roll in FRT_NULL_ROLLS}
        strongest = min(FRT_NULL_ROLLS, key=lambda roll: (roll_scores[roll], roll))
        if any(item["summaries"][strongest]["null_margin"] <= 0
               for item in diagnostics):
            raise RuntimeError(
                f"v9 strongest null beat aligned on an anchor: roll={strongest}")
    except Exception as exc:
        torch.save({**base, "diagnostics": diagnostics, "error": repr(exc)},
                   FRT_PROTOCOL_PATH + ".failed")
        raise
    artifact = {**base, "strongest_roll": strongest,
                "roll_scores": roll_scores, "diagnostics": diagnostics}
    tmp = f"{FRT_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, FRT_PROTOCOL_PATH)
    print(f"saved {FRT_PROTOCOL_PATH} strongest_roll={strongest} "
          f"roll_scores={roll_scores}", flush=True)


def _frontier_stats(ckpt):
    key = id(ckpt)
    if key in _FRT_CACHE:
        return _FRT_CACHE[key]
    roll = _fr_protocol()["strongest_roll"]
    run = _fr_run(ckpt, (roll,))
    summary = _fr_summary(run, roll)
    stats = {
        "frontier_distortion": summary["primary"],
        "frontier_seed_delta": summary["seed_delta"],
        "frontier_fold_delta": summary["fold_delta"],
        "frontier_null_margin": summary["null_margin"],
        "frontier_tail_ratio": summary["tail_ratio"],
        "frontier_unavailable_fraction": summary["unavailable_fraction"],
        "frontier_packet_kl": summary["packet_kl"],
        "frontier_trace_kl": summary["trace_kl"],
        "frontier_marginal_leakage": summary["marginal_leakage"],
        "frontier_source_marginal_drift": summary["source_marginal_drift"],
        "frontier_packet_bits": summary["packet_bits"],
        "frontier_tier_2x128": summary["tier_values"][FRT_TIERS[0]],
        "frontier_tier_4x256": summary["tier_values"][FRT_TIERS[1]],
        "frontier_tier_8x512": summary["tier_values"][FRT_TIERS[2]],
        "frontier_tier_12x768": summary["tier_values"][FRT_TIERS[3]],
    }
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite v9 stats: {stats}")
    print(f"frontier roll={roll} summary={summary} stats={stats}", flush=True)
    _FRT_CACHE[key] = stats
    return stats


def frontier_distortion(ckpt):
    """Residual transfer distortion conditional on both separately billed packets."""
    return _frontier_stats(ckpt)["frontier_distortion"]


def frontier_seed_delta(ckpt):
    return _frontier_stats(ckpt)["frontier_seed_delta"]


def frontier_fold_delta(ckpt):
    return _frontier_stats(ckpt)["frontier_fold_delta"]


def frontier_null_margin(ckpt):
    return _frontier_stats(ckpt)["frontier_null_margin"]


def frontier_tail_ratio(ckpt):
    return _frontier_stats(ckpt)["frontier_tail_ratio"]


def frontier_unavailable_fraction(ckpt):
    return _frontier_stats(ckpt)["frontier_unavailable_fraction"]


def frontier_packet_kl(ckpt):
    return _frontier_stats(ckpt)["frontier_packet_kl"]


def frontier_trace_kl(ckpt):
    return _frontier_stats(ckpt)["frontier_trace_kl"]


def frontier_marginal_leakage(ckpt):
    return _frontier_stats(ckpt)["frontier_marginal_leakage"]


def frontier_source_marginal_drift(ckpt):
    return _frontier_stats(ckpt)["frontier_source_marginal_drift"]


def frontier_packet_bits(ckpt):
    return _frontier_stats(ckpt)["frontier_packet_bits"]


def frontier_tier_2x128(ckpt):
    return _frontier_stats(ckpt)["frontier_tier_2x128"]


def frontier_tier_4x256(ckpt):
    return _frontier_stats(ckpt)["frontier_tier_4x256"]


def frontier_tier_8x512(ckpt):
    return _frontier_stats(ckpt)["frontier_tier_8x512"]


def frontier_tier_12x768(ckpt):
    return _frontier_stats(ckpt)["frontier_tier_12x768"]


def _sp_config():
    return {
        "folds": (2, RCT_ROWS, RCT_LEN), "e_rows": RCT_ROWS,
        "selection_seeds": (RCT_SELECTION_SEED, SP_E_SEED),
        "reservoir": (4, 1024, 16, "LLLL", SP_RESERVOIR_SEEDS,
                      "final_normalized_hidden_no_head"),
        "whitening": ("disjoint_E", SP_WHITEN_EPS), "widths": SP_WIDTHS,
        "target": ("sqrt_q_minus_sqrt_fold_u", "divide_by_anchor_uY"),
        "ridge": SP_LAMBDA, "eta": SP_ETA, "null_roll": SP_NULL_ROLL,
        "index_bits": SP_INDEX_BITS,
        "residual": ("quadratic_bits", "n_over_2ln2"),
        "gates": (SP_TARGET_ENERGY_MIN, SP_ALIGNED_GAIN_MIN,
                  SP_NULL_GAIN_MAX, SP_SEED_DELTA_MAX, SP_FOLD_DELTA_MAX,
                  SP_STAT_ERROR_MAX, SP_CAUSAL_ERROR_MAX,
                  SP_WHITEN_ERROR_MAX, SP_WHITEN_EIGEN_MIN,
                  SP_WHITEN_CONDITION_MAX),
    }


def _sp_config_hash():
    return hashlib.sha256(repr(_sp_config()).encode()).hexdigest()


def _sp_rows():
    rows = load_all_seqs(paths.TRAIN_FILE, SEQ_LEN)
    ab = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(RCT_SELECTION_SEED))
    ab = ab[:2 * RCT_ROWS]
    used = torch.zeros(len(rows), dtype=torch.bool)
    used[ab] = True
    e = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(SP_E_SEED))
    e = e[~used[e]][:RCT_ROWS]
    if len(e) != RCT_ROWS:
        raise RuntimeError("not enough disjoint TRAIN rows for spectral whitening")
    selected = rows[ab, :RCT_LEN].contiguous()
    return selected[:RCT_ROWS], selected[RCT_ROWS:], rows[e, :RCT_LEN].contiguous()


def _sp_hidden_forward(self, idx):
    _, length = idx.size()
    cos_sin = self.cos[:, :length], self.sin[:, :length]
    x = norm(self.transformer.wte(idx))
    x0 = x
    for i, block in enumerate(self.transformer.h):
        x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
        ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
        x = block(x, ve, cos_sin, self.window_sizes[i])
    return norm(x).float()


def _sp_reservoir_model(vocab, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    config = GPTConfig(sequence_len=RCT_LEN, vocab_size=vocab, n_layer=4,
                       n_head=16, n_kv_head=16, n_embd=1024,
                       window_pattern="LLLL")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    model.lm_head = torch.nn.Identity()
    model.forward = _sp_hidden_forward.__get__(model, GPT)
    model.eval()
    return torch.compile(model, dynamic=False)


def _sp_reservoir_path(ckpt, seed):
    vocab = ckpt["config"]["vocab_size"]
    return os.path.join("anchors", f"spectral_reservoir_v1_s{seed}_v{vocab}.pt")


def _sp_reservoir_identity(ckpt, seed):
    return {"version": SP_ARTIFACT_VERSION, "seed": seed,
            "vocab": ckpt["config"]["vocab_size"],
            "train": _file_id(paths.TRAIN_FILE), "runtime": _rct_runtime(),
            "config_hash": _sp_config_hash()}


def _sp_reservoir_gate(artifact):
    values = (artifact.get("causal_error"), artifact.get("whiten_error"),
              artifact.get("whiten_eigen_min"),
              artifact.get("whiten_condition"))
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in values):
        raise RuntimeError("non-finite spectral reservoir diagnostics")
    if (values[0] > SP_CAUSAL_ERROR_MAX or values[1] > SP_WHITEN_ERROR_MAX
            or values[2] < SP_WHITEN_EIGEN_MIN
            or values[3] > SP_WHITEN_CONDITION_MAX
            or artifact.get("whiten_rank") != 1024):
        raise RuntimeError(f"spectral reservoir gate failed: {values}, "
                           f"rank={artifact.get('whiten_rank')}")


def _sp_load_reservoir(ckpt, seed):
    path = _sp_reservoir_path(ckpt, seed)
    if not os.path.exists(path):
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity = _sp_reservoir_identity(ckpt, seed)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    z, g = artifact.get("z"), artifact.get("G")
    if (not isinstance(z, torch.Tensor) or z.dtype != torch.float16
            or tuple(z.shape) != (2, RCT_ROWS, RCT_LEN, 1024)
            or not isinstance(g, torch.Tensor) or tuple(g.shape) != (2, 1024, 1024)):
        return None
    _sp_reservoir_gate(artifact)
    return artifact


@torch.no_grad()
def _sp_raw_features(model, rows):
    answer = torch.empty(len(rows), RCT_LEN, 1024, dtype=torch.float16)
    for i in range(0, len(rows), RCT_BATCH):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(rows[i:i + RCT_BATCH].cuda())
        answer[i:i + len(hidden)] = hidden.half().cpu()
    return answer


@torch.no_grad()
def _sp_reservoir(ckpt, seed):
    artifact = _sp_load_reservoir(ckpt, seed)
    if artifact is not None:
        return artifact
    a, b, e = _sp_rows()
    model = _sp_reservoir_model(ckpt["config"]["vocab_size"], seed)
    changed = e[:1].clone()
    changed[:, RCT_LEN // 2:] = torch.randint(
        ckpt["config"]["vocab_size"], changed[:, RCT_LEN // 2:].shape,
        generator=torch.Generator().manual_seed(seed + 99))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        before = model(e[:1].cuda())[:, :RCT_LEN // 2]
        after = model(changed.cuda())[:, :RCT_LEN // 2]
    causal_error = (before - after).abs().max().item()
    if causal_error > SP_CAUSAL_ERROR_MAX:
        raise RuntimeError(f"non-causal spectral reservoir: {causal_error:g}")
    raw = [_sp_raw_features(model, rows) for rows in (a, b, e)]
    del model
    torch.cuda.empty_cache()

    eflat = raw[2].flatten(0, 1).cuda().float()
    mean = eflat.mean(0)
    centered = eflat - mean
    covariance = centered.T @ centered / len(eflat)
    values, vectors = torch.linalg.eigh(covariance)
    whitener = (vectors * values.clamp_min(0).add(SP_WHITEN_EPS).rsqrt()) @ vectors.T

    def whiten(value, keep):
        flat = value.flatten(0, 1)
        output = (torch.empty_like(flat) if keep else None)
        gram = torch.zeros(1024, 1024, device="cuda")
        for i in range(0, len(flat), 2048):
            z = (flat[i:i + 2048].cuda().float() - mean) @ whitener
            if keep:
                stored = z.half()
                gram += stored.float().T @ stored.float()
                output[i:i + len(z)] = stored.cpu()
            else:
                gram += z.T @ z
        gram /= len(flat)
        return (output.reshape(RCT_ROWS, RCT_LEN, 1024) if keep else None), gram

    za, ga = whiten(raw[0], True)
    zb, gb = whiten(raw[1], True)
    _, ge = whiten(raw[2], False)
    whiten_error = (ge - torch.eye(1024, device="cuda")).square().mean().sqrt().item()
    if not math.isfinite(whiten_error):
        raise RuntimeError("non-finite spectral whitening")
    positive = values.clamp_min(0)
    whiten_rank = int((positive >= SP_WHITEN_EIGEN_MIN).sum().item())
    whiten_condition = (positive.max() / positive.min().clamp_min(1e-30)).item()
    artifact = {**_sp_reservoir_identity(ckpt, seed), "z": torch.stack((za, zb)),
                "G": torch.stack((ga.cpu(), gb.cpu())),
                "causal_error": causal_error, "whiten_error": whiten_error,
                "whiten_eigen_min": values.min().item(),
                "whiten_eigen_max": values.max().item(),
                "whiten_rank": whiten_rank,
                "whiten_condition": whiten_condition}
    _sp_reservoir_gate(artifact)
    path = _sp_reservoir_path(ckpt, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, path)
    del artifact, raw, eflat, centered, covariance, values, vectors, whitener
    torch.cuda.empty_cache()
    return _sp_load_reservoir(ckpt, seed)


@torch.no_grad()
def _sp_target_energy(ckpt):
    trace = _fr_trace(ckpt)
    energies, packets, identity_errors = [], [], []
    for fold in range(2):
        logu, packet = _fr_packet(trace["logq"][fold])
        sqrtu = (0.5 * logu).exp()
        energy = affinity = 0.0
        for i in range(0, RCT_ROWS, RCT_BATCH):
            logq = _fr_decode(trace["logq"][fold, i:i + RCT_BATCH])
            sqrtq = (0.5 * logq).exp()
            energy += (sqrtq - sqrtu).square().sum(-1).double().sum().item()
            affinity += (sqrtq * sqrtu).sum(-1).double().sum().item()
        n = RCT_ROWS * RCT_LEN
        energy /= n
        identity = abs(energy - (2.0 - 2.0 * affinity / n))
        if not all(math.isfinite(value) for value in (energy, identity)):
            raise RuntimeError("non-finite spectral Hellinger target")
        energies.append(energy)
        identity_errors.append(identity)
        packets.append(packet)
        del logu
    del trace
    torch.cuda.empty_cache()
    return {"energy": energies, "identity_error": max(identity_errors),
            "packets": packets}


@torch.no_grad()
def _sp_fold_B(fold_logq, z, logu, uY):
    vocab = logu.shape[-1]
    aligned = torch.zeros(1024, vocab, device="cuda")
    shifted = torch.zeros_like(aligned)
    sqrtu = (0.5 * logu).exp()
    energy = 0.0
    row_energy = torch.empty(RCT_ROWS, dtype=torch.float64)
    for i in range(0, RCT_ROWS, RCT_BATCH):
        ids = torch.arange(i, i + RCT_BATCH)
        logq = _fr_decode(fold_logq[ids])
        target = ((0.5 * logq).exp() - sqrtu) / uY
        y = target.flatten(0, 1)
        za = z[ids].flatten(0, 1).cuda().float()
        zn = z[(ids - SP_NULL_ROLL) % RCT_ROWS].flatten(0, 1).cuda().float()
        aligned += za.T @ y
        shifted += zn.T @ y
        batch_energy = target.square().double().sum((1, 2)).cpu()
        row_energy[i:i + RCT_BATCH] = batch_energy
        energy += batch_energy.sum().item()
    n = RCT_ROWS * RCT_LEN
    roll_error = abs(row_energy.sum().item()
                     - row_energy.roll(SP_NULL_ROLL).sum().item()) / max(energy, 1e-30)
    return aligned / n, shifted / n, energy / n, roll_error


def _sp_aligned_H(ba, bb):
    return torch.stack((ba @ ba.T, ba @ bb.T, bb @ bb.T)).cpu()


def _sp_null_H(ba, bb, na, nb):
    # Null source is row-shifted; its audit target remains the aligned other fold.
    return torch.stack((na @ na.T, bb @ na.T,
                        nb @ nb.T, ba @ nb.T)).cpu()


def _sp_stat_residual(g_source, g_audit, hss, hfs, s, width):
    g_source = g_source[:width, :width].cuda().float()
    g_audit = g_audit[:width, :width].cuda().float()
    hss = hss[:width, :width].cuda().float()
    hfs = hfs[:width, :width].cuda().float()
    a = g_source + SP_LAMBDA * torch.eye(width, device="cuda")
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(a))
    q = inverse @ hss @ inverse
    residual = (s - 2 * (inverse.T * hfs).sum().item()
                + (g_audit.T * q).sum().item())
    return residual, q


@torch.no_grad()
def _sp_direct_mse(fold_logq, z, logu, uY, w):
    sqrtu = (0.5 * logu).exp()
    total = 0.0
    for i in range(0, RCT_ROWS, RCT_BATCH):
        logq = _fr_decode(fold_logq[i:i + RCT_BATCH])
        target = ((0.5 * logq).exp() - sqrtu) / uY
        prediction = z[i:i + RCT_BATCH].flatten(0, 1).cuda().float() @ w
        total += (target.flatten(0, 1) - prediction).square().double().sum().item()
    return total / (RCT_ROWS * RCT_LEN)


def _sp_stats_path(ckpt, seed):
    return os.path.join(_fr_run_dir(ckpt), f"spectral_stats_v1_s{seed}.pt")


def _sp_stats_identity(ckpt, seed, uY):
    return {"version": SP_ARTIFACT_VERSION, "seed": seed, "uY": uY,
            "model": _file_id(_fr_model_path(ckpt)),
            "trace": _file_id(_fr_trace_path(ckpt)),
            "reservoir": _file_id(_sp_reservoir_path(ckpt, seed)),
            "runtime": _rct_runtime(), "config_hash": _sp_config_hash()}


def _sp_load_stats(ckpt, seed, uY):
    path = _sp_stats_path(ckpt, seed)
    if not os.path.exists(path):
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity = _sp_stats_identity(ckpt, seed, uY)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    if (tuple(artifact["H_aligned"].shape) != (3, 1024, 1024)
            or tuple(artifact["H_null"].shape) != (4, 1024, 1024)):
        return None
    if (not math.isfinite(artifact.get("direct_stat_error", float("nan")))
            or artifact["direct_stat_error"] > SP_STAT_ERROR_MAX
            or not math.isfinite(artifact.get("roll_energy_error", float("nan")))
            or artifact["roll_energy_error"] > 1e-12):
        raise RuntimeError("spectral sufficient-stat artifact failed replay gates")
    return artifact


@torch.no_grad()
def _sp_stats(ckpt, seed, uY):
    artifact = _sp_load_stats(ckpt, seed, uY)
    if artifact is not None:
        return artifact
    trace = _fr_trace(ckpt)
    reservoir = _sp_reservoir(ckpt, seed)
    logus, packets, b, null_b, energy, roll_errors = [], [], [], [], [], []
    for fold in range(2):
        logu, packet = _fr_packet(trace["logq"][fold])
        bf, nf, sf, roll_error = _sp_fold_B(
            trace["logq"][fold], reservoir["z"][fold], logu, uY)
        logus.append(logu)
        packets.append(packet)
        b.append(bf)
        null_b.append(nf)
        energy.append(sf)
        roll_errors.append(roll_error)
        if roll_error > 1e-12:
            raise RuntimeError(f"spectral row-roll changed target energy: {roll_error:g}")
    aligned_h = _sp_aligned_H(b[0], b[1])
    null_h = _sp_null_H(b[0], b[1], null_b[0], null_b[1])

    direct_errors = []
    for source, audit in ((0, 1), (1, 0)):
        g = reservoir["G"][source].cuda().float()
        a = g + SP_LAMBDA * torch.eye(1024, device="cuda")
        w = torch.linalg.solve(a, b[source])
        hss = aligned_h[0 if source == 0 else 2]
        hfs = aligned_h[1].T if source == 0 else aligned_h[1]
        stat, _ = _sp_stat_residual(
            reservoir["G"][source], reservoir["G"][audit],
            hss, hfs, energy[audit], 1024)
        direct = _sp_direct_mse(
            trace["logq"][audit], reservoir["z"][audit],
            logus[audit], uY, w)
        direct_errors.append(abs(direct - stat) / max(energy[audit], 1e-12))
        del g, a, w
    direct_error = max(direct_errors)
    if not math.isfinite(direct_error) or direct_error > SP_STAT_ERROR_MAX:
        raise RuntimeError(f"spectral stat replay failed: {direct_error:g}")

    artifact = {**_sp_stats_identity(ckpt, seed, uY),
                "n": RCT_ROWS * RCT_LEN, "s": energy,
                "raw_s": [value * uY * uY for value in energy],
                "H_aligned": aligned_h, "H_null": null_h,
                "packet_bits": sum(packet["bits"] for packet in packets),
                "packet_kl": max(packet["packet_kl"] for packet in packets),
                "direct_stat_error": direct_error,
                "roll_energy_error": max(roll_errors)}
    path = _sp_stats_path(ckpt, seed)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, path)
    del artifact, trace, reservoir, logus, b, null_b, aligned_h, null_h
    torch.cuda.empty_cache()
    return _sp_load_stats(ckpt, seed, uY)


def _sp_H(stats, mode, source):
    if mode == "aligned":
        h = stats["H_aligned"]
        return ((h[0], h[1].T) if source == 0 else (h[2], h[1]))
    h = stats["H_null"]
    return ((h[0], h[1]) if source == 0 else (h[2], h[3]))


@torch.no_grad()
def _sp_candidate(stats, reservoir, source, mode, width):
    audit = 1 - source
    scale = stats["n"] / (2 * math.log(2))
    l0_source = scale * stats["s"][source]
    l0_audit = max(scale * stats["s"][audit], 1e-12)
    baseline = l0_audit + SP_INDEX_BITS
    if width == 0:
        return {"width": 0, "Cspec": 0.0,
                "source_total": l0_source + SP_INDEX_BITS,
                "audit_ratio": 1.0,
                "epiplexity_ratio": 0.0, "residual_ratio": 1.0,
                "source_residual": stats["s"][source],
                "audit_residual": stats["s"][audit]}

    gs = reservoir["G"][source, :width, :width].cuda().double()
    ga = reservoir["G"][audit, :width, :width].cuda().double()
    hss, hfs = _sp_H(stats, mode, source)
    hss = hss[:width, :width].cuda().double()
    hfs = hfs[:width, :width].cuda().double()
    a = gs + SP_LAMBDA * torch.eye(width, device="cuda", dtype=torch.float64)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(a))
    q = inverse @ hss @ inverse
    source_residual = (stats["s"][source]
                       - 2 * (inverse.T * hss).sum().item()
                       + (gs.T * q).sum().item())
    audit_residual = (stats["s"][audit]
                      - 2 * (inverse.T * hfs).sum().item()
                      + (ga.T * q).sum().item())
    floor = -1e-6 * max(stats["s"])
    if min(source_residual, audit_residual) < floor:
        raise RuntimeError(
            f"negative spectral residual: {source_residual=}, {audit_residual=}")
    source_residual, audit_residual = max(source_residual, 0.0), max(audit_residual, 0.0)
    eigenvalues = torch.linalg.eigvalsh((q + q.T) / 2)
    if eigenvalues.min().item() < floor:
        raise RuntimeError(f"negative spectral covariance: {eigenvalues.min().item():g}")
    cspec = 0.5 * torch.log2(1 + SP_ETA * eigenvalues.clamp_min(0)).sum().item()
    lres_source = scale * source_residual
    lres_audit = scale * audit_residual
    return {"width": width, "Cspec": cspec,
            "source_total": cspec + lres_source + SP_INDEX_BITS,
            "audit_ratio": (cspec + lres_audit + SP_INDEX_BITS) / baseline,
            "epiplexity_ratio": cspec / l0_audit,
            "residual_ratio": lres_audit / l0_audit,
            "source_residual": source_residual, "audit_residual": audit_residual}


def _sp_select(candidates):
    return min(enumerate(candidates), key=lambda item: (item[1]["source_total"], item[0]))[1]


def _sp_cell(stats, reservoir, source, mode):
    candidates = [_sp_candidate(stats, reservoir, source, mode, width)
                  for width in (0, *SP_WIDTHS)]
    # Audit values are carried after this source-only model selection.
    return _sp_select(candidates)


def _sp_model_summary(ckpt, uY):
    cells = []
    stat_errors, raw_energy, packet_bits = [], [], []
    reservoir_gates = []
    for seed in SP_RESERVOIR_SEEDS:
        reservoir = _sp_reservoir(ckpt, seed)
        _sp_reservoir_gate(reservoir)
        stats = _sp_stats(ckpt, seed, uY)
        stat_errors.append(stats["direct_stat_error"])
        raw_energy.extend(stats["raw_s"])
        packet_bits.append(stats["packet_bits"])
        reservoir_gates.append({"seed": seed, "causal_error": reservoir["causal_error"],
                                "whiten_error": reservoir["whiten_error"]})
        for fold in range(2):
            aligned = _sp_cell(stats, reservoir, fold, "aligned")
            null = _sp_cell(stats, reservoir, fold, "null")
            cells.append({"seed": seed, "fold": fold,
                          "aligned": aligned, "null": null})
        del stats, reservoir
        torch.cuda.empty_cache()

    def mean(values):
        return sum(values) / len(values)

    primary = mean([cell["aligned"]["audit_ratio"] for cell in cells])
    seed_values = [mean([cell["aligned"]["audit_ratio"] for cell in cells
                         if cell["seed"] == seed]) for seed in SP_RESERVOIR_SEEDS]
    fold_values = [mean([cell["aligned"]["audit_ratio"] for cell in cells
                         if cell["fold"] == fold]) for fold in range(2)]
    return {
        "spectral_free_energy_ratio": primary,
        "aligned_gain": 1 - primary,
        "spectral_epiplexity_ratio": mean(
            [cell["aligned"]["epiplexity_ratio"] for cell in cells]),
        "spectral_residual_ratio": mean(
            [cell["aligned"]["residual_ratio"] for cell in cells]),
        "spectral_seed_delta": seed_values[0] - seed_values[1],
        "spectral_fold_delta": fold_values[0] - fold_values[1],
        "spectral_null_gain": mean(
            [1 - cell["null"]["audit_ratio"] for cell in cells]),
        "spectral_dark_room_energy": mean(raw_energy),
        "spectral_stat_mse_error": max(stat_errors),
        "spectral_packet_bits": max(packet_bits),
        "selected_widths": [(cell["seed"], cell["fold"],
                             cell["aligned"]["width"], cell["null"]["width"])
                            for cell in cells],
        "packet_bits": max(packet_bits), "reservoir_gates": reservoir_gates,
    }


def _sp_unit_gates():
    generator = torch.Generator().manual_seed(63001)
    n, d, vocab = 256, 12, 17
    zs = torch.randn(n, d, generator=generator, dtype=torch.float64)
    za = torch.randn(n, d, generator=generator, dtype=torch.float64)
    ys = torch.randn(n, vocab, generator=generator, dtype=torch.float64)
    ya = torch.randn(n, vocab, generator=generator, dtype=torch.float64)
    gs, ga = zs.T @ zs / n, za.T @ za / n
    bs, ba = zs.T @ ys / n, za.T @ ya / n
    hss, hfs = bs @ bs.T, ba @ bs.T
    a = gs + SP_LAMBDA * torch.eye(d, dtype=torch.float64)
    inverse = torch.linalg.inv(a)
    w = inverse @ bs
    direct = (ya - za @ w).square().sum().item() / n
    replay = (ya.square().sum().item() / n
              - 2 * (inverse.T * hfs).sum().item()
              + (ga.T * (inverse @ hss @ inverse)).sum().item())
    stat_error = abs(direct - replay) / max(direct, 1e-12)

    p = torch.softmax(torch.randn(5, 13, generator=generator, dtype=torch.float64), -1)
    u = torch.softmax(torch.randn(5, 13, generator=generator, dtype=torch.float64), -1)
    hellinger = (p.sqrt() - u.sqrt()).square().sum(-1)
    identity = (hellinger - (2 - 2 * (p * u).sqrt().sum(-1))).abs().max().item()
    zero = (p.sqrt() - p.sqrt()).square().sum().item()
    rolled = torch.randn(7, 3, 11, generator=generator, dtype=torch.float64)
    roll_error = abs(rolled.square().sum().item()
                     - rolled.roll(SP_NULL_ROLL, 0).square().sum().item())
    q = inverse @ hss @ inverse
    cspec = 0.5 * torch.log2(1 + torch.linalg.eigvalsh(q).clamp_min(0)).sum().item()
    noisy_ratio = direct / (ya.square().sum().item() / n)
    source_totals = [8.0, 4.0, 6.0]
    first = _sp_select([{"source_total": value, "audit": index}
                        for index, value in enumerate(source_totals)])
    second = _sp_select([{"source_total": value, "audit": -100 * index}
                         for index, value in enumerate(source_totals)])
    selection_invariant = first["source_total"] == second["source_total"] == 4.0
    if (stat_error > 1e-10 or identity > 1e-12 or zero != 0.0
            or roll_error > 1e-10 or noisy_ratio < 0.8
            or not selection_invariant
            or not math.isfinite(cspec) or cspec < 0):
        raise RuntimeError("spectral synthetic controls failed")
    return {"stat_replay_error": stat_error, "hellinger_identity_error": identity,
            "zero_target_energy": zero, "roll_energy_error": roll_error,
            "noisy_audit_ratio": noisy_ratio,
            "source_selection_invariant": selection_invariant,
            "spectral_estimator": cspec}


def _sp_protocol():
    failed = SP_PROTOCOL_PATH + ".failed"
    if not os.path.exists(SP_PROTOCOL_PATH):
        raise RuntimeError(
            "missing spectral protocol; run python measures.py --build-spectral-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(SP_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed spectral calibration {failed}")
    artifact = torch.load(SP_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    if artifact.get("version") != SP_ARTIFACT_VERSION:
        raise RuntimeError(f"stale spectral protocol {SP_PROTOCOL_PATH}")
    if artifact.get("config") != _sp_config():
        raise RuntimeError("spectral protocol used another configuration")
    if artifact.get("runtime") != _rct_runtime():
        raise RuntimeError("spectral protocol used another decoder runtime")
    if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
        raise RuntimeError("spectral protocol used different TRAIN data")
    if artifact.get("anchor_ids") != tuple(_file_id(path) for path in RCT_ANCHORS):
        raise RuntimeError("spectral protocol used different anchors")
    uY = artifact.get("uY")
    if not isinstance(uY, float) or not math.isfinite(uY) or uY <= 0:
        raise RuntimeError("spectral protocol has invalid uY")
    return artifact


def build_spectral_protocol():
    os.makedirs(os.path.dirname(SP_PROTOCOL_PATH), exist_ok=True)
    base = {"version": SP_ARTIFACT_VERSION, "config": _sp_config(),
            "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
            "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
            "unit_gates": _sp_unit_gates()}
    energy_diagnostics, diagnostics = [], []
    try:
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            target = _sp_target_energy(ckpt)
            if (min(target["energy"]) <= SP_TARGET_ENERGY_MIN
                    or target["identity_error"] > 1e-6):
                raise RuntimeError(f"spectral anchor target-energy gate failed: {target}")
            energy_diagnostics.append({"anchor": path, **target})
            del ckpt
        uY = math.sqrt(sum(value for item in energy_diagnostics
                           for value in item["energy"])
                       / (2 * len(energy_diagnostics)))
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            summary = _sp_model_summary(ckpt, uY)
            if summary["aligned_gain"] < SP_ALIGNED_GAIN_MIN:
                raise RuntimeError(f"spectral aligned compression failed on {path}: {summary}")
            if summary["spectral_null_gain"] > SP_NULL_GAIN_MAX:
                raise RuntimeError(f"spectral null compressed on {path}: {summary}")
            if abs(summary["spectral_seed_delta"]) > SP_SEED_DELTA_MAX:
                raise RuntimeError(f"spectral seed instability on {path}: {summary}")
            if abs(summary["spectral_fold_delta"]) > SP_FOLD_DELTA_MAX:
                raise RuntimeError(f"spectral fold instability on {path}: {summary}")
            if summary["spectral_stat_mse_error"] > SP_STAT_ERROR_MAX:
                raise RuntimeError(f"spectral stat replay failed on {path}: {summary}")
            diagnostics.append({"anchor": path, "summary": summary})
            del ckpt
    except Exception as exc:
        torch.save({**base, "energy_diagnostics": energy_diagnostics,
                    "diagnostics": diagnostics, "error": repr(exc)},
                   SP_PROTOCOL_PATH + ".failed")
        raise
    artifact = {**base, "uY": uY, "uY_rule": "sqrt_mean_anchor_fold_energy",
                "energy_diagnostics": energy_diagnostics,
                "diagnostics": diagnostics}
    tmp = f"{SP_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, SP_PROTOCOL_PATH)
    print(f"saved {SP_PROTOCOL_PATH} uY={uY:.8g}", flush=True)


def _spectral_stats(ckpt):
    key = id(ckpt)
    if key in _SP_CACHE:
        return _SP_CACHE[key]
    protocol = _sp_protocol()
    summary = _sp_model_summary(ckpt, protocol["uY"])
    names = ("spectral_free_energy_ratio", "spectral_epiplexity_ratio",
             "spectral_residual_ratio", "spectral_seed_delta",
             "spectral_fold_delta", "spectral_null_gain",
             "spectral_dark_room_energy", "spectral_stat_mse_error",
             "spectral_packet_bits")
    stats = {name: summary[name] for name in names}
    if summary["spectral_stat_mse_error"] > SP_STAT_ERROR_MAX:
        raise RuntimeError(f"spectral candidate stat replay failed: {summary}")
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite spectral stats: {stats}")
    print(f"spectral free energy uY={protocol['uY']:.8g} "
          f"summary={summary} stats={stats}", flush=True)
    _SP_CACHE[key] = stats
    return stats


def spectral_free_energy_ratio(ckpt):
    """Higher-worse free energy conditional on canonical fold marginals.

    Their complete FP16 packet cost is reported separately as spectral_packet_bits.
    """
    return _spectral_stats(ckpt)["spectral_free_energy_ratio"]


def spectral_epiplexity_ratio(ckpt):
    """Spectral learned-program estimator; this is not an executable code length."""
    return _spectral_stats(ckpt)["spectral_epiplexity_ratio"]


def spectral_residual_ratio(ckpt):
    return _spectral_stats(ckpt)["spectral_residual_ratio"]


def spectral_seed_delta(ckpt):
    return _spectral_stats(ckpt)["spectral_seed_delta"]


def spectral_fold_delta(ckpt):
    return _spectral_stats(ckpt)["spectral_fold_delta"]


def spectral_null_gain(ckpt):
    return _spectral_stats(ckpt)["spectral_null_gain"]


def spectral_dark_room_energy(ckpt):
    return _spectral_stats(ckpt)["spectral_dark_room_energy"]


def spectral_stat_mse_error(ckpt):
    return _spectral_stats(ckpt)["spectral_stat_mse_error"]


def spectral_packet_bits(ckpt):
    return _spectral_stats(ckpt)["spectral_packet_bits"]


def _sp2_config():
    return {
        "base_operation": _sp_config(),
        "paper_scaling": ("standardize_then_divide_sqrt_width",
                          "unnormalized_sse_plus_lambda_norm",
                          "lambda_eff=lambda_times_width_over_n",
                          "Q_code=width_times_Qz"),
        "target_adaptation": ("fold_contextual_hellinger",
                              "not_paper_target_centering"),
        "shared_preprocessing": ("copied_exactly_from_whitened_v1_Z",
                                 "identity_bound_v1_sufficient_statistics"),
    }


def _sp2_config_hash():
    return hashlib.sha256(repr(_sp2_config()).encode()).hexdigest()


def _sp2_reservoir_path(ckpt, seed):
    vocab = ckpt["config"]["vocab_size"]
    return os.path.join("anchors", f"spectral_reservoir_v2_s{seed}_v{vocab}.pt")


def _sp2_reservoir_identity(ckpt, seed, source_path):
    return {"version": SP2_ARTIFACT_VERSION, "seed": seed,
            "vocab": ckpt["config"]["vocab_size"],
            "train": _file_id(paths.TRAIN_FILE), "runtime": _rct_runtime(),
            "config_hash": _sp2_config_hash(), "source": _file_id(source_path)}


def _sp2_load_reservoir(ckpt, seed):
    path = _sp2_reservoir_path(ckpt, seed)
    source_path = _sp_reservoir_path(ckpt, seed)
    if not os.path.exists(path) or not os.path.exists(source_path):
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity = _sp2_reservoir_identity(ckpt, seed, source_path)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    z, g = artifact.get("z"), artifact.get("G")
    if (not isinstance(z, torch.Tensor) or z.dtype != torch.float16
            or tuple(z.shape) != (2, RCT_ROWS, RCT_LEN, 1024)
            or not isinstance(g, torch.Tensor) or tuple(g.shape) != (2, 1024, 1024)):
        return None
    _sp_reservoir_gate(artifact)
    return artifact


def _sp2_reservoir(ckpt, seed):
    artifact = _sp2_load_reservoir(ckpt, seed)
    if artifact is not None:
        return artifact
    source = _sp_reservoir(ckpt, seed)
    source_path = _sp_reservoir_path(ckpt, seed)
    identity = _sp2_reservoir_identity(ckpt, seed, source_path)
    keys = ("z", "G", "causal_error", "whiten_error", "whiten_eigen_min",
            "whiten_eigen_max", "whiten_rank", "whiten_condition")
    artifact = {**identity, **{key: source[key] for key in keys}}
    _sp_reservoir_gate(artifact)
    path = _sp2_reservoir_path(ckpt, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, path)
    del source, artifact
    return _sp2_load_reservoir(ckpt, seed)


def _sp2_stats_path(ckpt, seed):
    return os.path.join(_fr_run_dir(ckpt), f"spectral_stats_v2_s{seed}.pt")


def _sp2_stats_identity(ckpt, seed, uY):
    source_stats = _sp_stats_path(ckpt, seed)
    return {"version": SP2_ARTIFACT_VERSION, "seed": seed, "uY": uY,
            "model": _file_id(_fr_model_path(ckpt)),
            "trace": _file_id(_fr_trace_path(ckpt)),
            "reservoir": _file_id(_sp2_reservoir_path(ckpt, seed)),
            "source_stats": _file_id(source_stats),
            "runtime": _rct_runtime(), "config_hash": _sp2_config_hash()}


def _sp2_load_stats(ckpt, seed, uY):
    path = _sp2_stats_path(ckpt, seed)
    if not os.path.exists(path):
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity = _sp2_stats_identity(ckpt, seed, uY)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    aligned, null = artifact.get("H_aligned"), artifact.get("H_null")
    if (not isinstance(aligned, torch.Tensor) or not isinstance(null, torch.Tensor)
            or tuple(aligned.shape) != (3, 1024, 1024)
            or tuple(null.shape) != (4, 1024, 1024)):
        return None
    if (not math.isfinite(artifact.get("direct_stat_error", float("nan")))
            or artifact["direct_stat_error"] > SP_STAT_ERROR_MAX
            or not math.isfinite(artifact.get("roll_energy_error", float("nan")))
            or artifact["roll_energy_error"] > 1e-12):
        raise RuntimeError("spectral v2 sufficient-stat artifact failed gates")
    return artifact


def _sp2_stat_residual(g_source, g_audit, hss, hfs, s, width, n):
    gs = g_source[:width, :width].cuda().double()
    ga = g_audit[:width, :width].cuda().double()
    hss = hss[:width, :width].cuda().double()
    hfs = hfs[:width, :width].cuda().double()
    ridge = SP_LAMBDA * width / n
    a = gs + ridge * torch.eye(width, device="cuda", dtype=torch.float64)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(a))
    qz = inverse @ hss @ inverse
    residual = s - 2 * (inverse.T * hfs).sum().item() + (ga.T * qz).sum().item()
    return residual, qz, inverse


@torch.no_grad()
def _sp2_stats(ckpt, seed, uY):
    artifact = _sp2_load_stats(ckpt, seed, uY)
    if artifact is not None:
        return artifact
    _sp2_reservoir(ckpt, seed)
    source_path = _sp_stats_path(ckpt, seed)
    source = _sp_load_stats(ckpt, seed, uY)
    if source is None:
        # Fresh checkpoints generate the same raw H/s container; its v1 solver is unscored.
        source = _sp_stats(ckpt, seed, uY)
    keys = ("n", "s", "raw_s", "H_aligned", "H_null", "packet_bits",
            "packet_kl", "direct_stat_error", "roll_energy_error")
    artifact = {**_sp2_stats_identity(ckpt, seed, uY),
                **{key: source[key] for key in keys}}
    path = _sp2_stats_path(ckpt, seed)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, path)
    del artifact, source
    return _sp2_load_stats(ckpt, seed, uY)


@torch.no_grad()
def _sp2_candidate(stats, reservoir, source, mode, width):
    audit = 1 - source
    scale = stats["n"] / (2 * math.log(2))
    l0_source = scale * stats["s"][source]
    l0_audit = max(scale * stats["s"][audit], 1e-12)
    baseline = l0_audit + SP_INDEX_BITS
    if width == 0:
        return {"width": 0, "Cspec": 0.0,
                "source_total": l0_source + SP_INDEX_BITS,
                "audit_ratio": 1.0, "epiplexity_ratio": 0.0,
                "residual_ratio": 1.0,
                "source_residual": stats["s"][source],
                "audit_residual": stats["s"][audit]}
    hss, hfs = _sp_H(stats, mode, source)
    source_residual, qz, inverse = _sp2_stat_residual(
        reservoir["G"][source], reservoir["G"][source],
        hss, hss, stats["s"][source], width, stats["n"])
    ga = reservoir["G"][audit, :width, :width].cuda().double()
    hfs = hfs[:width, :width].cuda().double()
    audit_residual = (stats["s"][audit]
                      - 2 * (inverse.T * hfs).sum().item()
                      + (ga.T * qz).sum().item())
    floor = -1e-6 * max(stats["s"])
    if min(source_residual, audit_residual) < floor:
        raise RuntimeError(f"negative spectral v2 residual: "
                           f"{source_residual=}, {audit_residual=}")
    source_residual = max(source_residual, 0.0)
    audit_residual = max(audit_residual, 0.0)
    eigenvalues = torch.linalg.eigvalsh((qz + qz.T) / 2)
    if eigenvalues.min().item() < floor:
        raise RuntimeError(f"negative spectral v2 covariance: {eigenvalues.min().item():g}")
    cspec = 0.5 * torch.log2(
        1 + SP_ETA * width * eigenvalues.clamp_min(0)).sum().item()
    lres_source, lres_audit = scale * source_residual, scale * audit_residual
    del qz, inverse
    return {"width": width, "Cspec": cspec,
            "source_total": cspec + lres_source + SP_INDEX_BITS,
            "audit_ratio": (cspec + lres_audit + SP_INDEX_BITS) / baseline,
            "epiplexity_ratio": cspec / l0_audit,
            "residual_ratio": lres_audit / l0_audit,
            "source_residual": source_residual, "audit_residual": audit_residual}


def _sp2_select(candidates):
    return min(enumerate(candidates),
               key=lambda item: (item[1]["source_total"], item[0]))[1]


def _sp2_cell(stats, reservoir, source, mode):
    candidates = [_sp2_candidate(stats, reservoir, source, mode, width)
                  for width in (0, *SP_WIDTHS)]
    return _sp2_select(candidates)


def _sp2_model_summary(ckpt, uY):
    cells, stat_errors, raw_energy, packet_bits, reservoir_gates = [], [], [], [], []
    for seed in SP_RESERVOIR_SEEDS:
        reservoir = _sp2_reservoir(ckpt, seed)
        _sp_reservoir_gate(reservoir)
        stats = _sp2_stats(ckpt, seed, uY)
        stat_errors.append(stats["direct_stat_error"])
        raw_energy.extend(stats["raw_s"])
        packet_bits.append(stats["packet_bits"])
        reservoir_gates.append({"seed": seed,
                                "causal_error": reservoir["causal_error"],
                                "whiten_error": reservoir["whiten_error"]})
        for fold in range(2):
            aligned = _sp2_cell(stats, reservoir, fold, "aligned")
            null = _sp2_cell(stats, reservoir, fold, "null")
            cells.append({"seed": seed, "fold": fold,
                          "aligned": aligned, "null": null})
        del stats, reservoir
        torch.cuda.empty_cache()

    def mean(values):
        return sum(values) / len(values)

    primary = mean([cell["aligned"]["audit_ratio"] for cell in cells])
    seed_values = [mean([cell["aligned"]["audit_ratio"] for cell in cells
                         if cell["seed"] == seed]) for seed in SP_RESERVOIR_SEEDS]
    fold_values = [mean([cell["aligned"]["audit_ratio"] for cell in cells
                         if cell["fold"] == fold]) for fold in range(2)]
    return {
        "spectral_v2_free_energy_ratio": primary, "aligned_gain": 1 - primary,
        "spectral_v2_epiplexity_ratio": mean(
            [cell["aligned"]["epiplexity_ratio"] for cell in cells]),
        "spectral_v2_residual_ratio": mean(
            [cell["aligned"]["residual_ratio"] for cell in cells]),
        "spectral_v2_seed_delta": seed_values[0] - seed_values[1],
        "spectral_v2_fold_delta": fold_values[0] - fold_values[1],
        "spectral_v2_null_gain": mean(
            [1 - cell["null"]["audit_ratio"] for cell in cells]),
        "spectral_v2_dark_room_energy": mean(raw_energy),
        "spectral_v2_stat_mse_error": max(stat_errors),
        "spectral_v2_packet_bits": max(packet_bits),
        "selected_widths": [(cell["seed"], cell["fold"],
                             cell["aligned"]["width"], cell["null"]["width"])
                            for cell in cells],
        "reservoir_gates": reservoir_gates,
    }


def _sp2_unit_gates():
    generator = torch.Generator().manual_seed(64001)
    n, width, vocab = 256, 12, 17
    zs = torch.randn(n, width, generator=generator, dtype=torch.float64)
    za = torch.randn(n, width, generator=generator, dtype=torch.float64)
    ys = torch.randn(n, vocab, generator=generator, dtype=torch.float64)
    ya = torch.randn(n, vocab, generator=generator, dtype=torch.float64)
    xpaper = zs / math.sqrt(width)
    wp = torch.linalg.solve(
        xpaper.T @ xpaper + SP_LAMBDA * torch.eye(width, dtype=torch.float64),
        xpaper.T @ ys)
    gs, ga = zs.T @ zs / n, za.T @ za / n
    bs, ba = zs.T @ ys / n, za.T @ ya / n
    inverse = torch.linalg.inv(
        gs + SP_LAMBDA * width / n * torch.eye(width, dtype=torch.float64))
    wz = inverse @ bs
    prediction_error = (xpaper @ wp - zs @ wz).abs().max().item()
    weight_error = (wp - math.sqrt(width) * wz).abs().max().item()
    hss, hfs = bs @ bs.T, ba @ bs.T
    qz = inverse @ hss @ inverse
    direct = (ya - za @ wz).square().sum().item() / n
    replay = (ya.square().sum().item() / n
              - 2 * (inverse.T * hfs).sum().item()
              + (ga.T * qz).sum().item())
    stat_error = abs(direct - replay) / max(direct, 1e-12)
    code_error = (wp @ wp.T - width * qz).abs().max().item()
    source_totals = [8.0, 4.0, 6.0]
    first = _sp2_select([{"source_total": value, "audit": index}
                         for index, value in enumerate(source_totals)])
    second = _sp2_select([{"source_total": value, "audit": -1e9 * index}
                          for index, value in enumerate(source_totals)])
    if (prediction_error > 1e-10 or weight_error > 1e-10
            or stat_error > 1e-10 or code_error > 1e-9
            or first["source_total"] != second["source_total"]):
        raise RuntimeError("spectral v2 scaling controls failed")
    return {"paper_prediction_error": prediction_error,
            "paper_weight_error": weight_error,
            "stat_replay_error": stat_error, "Q_code_error": code_error,
            "source_selection_invariant": True}


def _sp2_protocol():
    failed = SP2_PROTOCOL_PATH + ".failed"
    if not os.path.exists(SP2_PROTOCOL_PATH):
        raise RuntimeError(
            "missing spectral v2 protocol; run python measures.py --build-spectral-v2-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(SP2_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed spectral v2 calibration {failed}")
    artifact = torch.load(SP2_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    expected = {"version": SP2_ARTIFACT_VERSION, "config": _sp2_config(),
                "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
                "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS)}
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise RuntimeError("spectral v2 protocol identity mismatch")
    uY = artifact.get("uY")
    if not isinstance(uY, float) or not math.isfinite(uY) or uY <= 0:
        raise RuntimeError("spectral v2 protocol has invalid uY")
    unit = artifact.get("unit_gates", {})
    errors = [unit.get(key, math.inf) for key in
              ("paper_prediction_error", "paper_weight_error",
               "stat_replay_error", "Q_code_error")]
    if (not all(math.isfinite(value) and value <= 1e-9 for value in errors)
            or unit.get("source_selection_invariant") is not True):
        raise RuntimeError("spectral v2 protocol unit gates failed")
    return artifact


def build_spectral_v2_protocol():
    os.makedirs(os.path.dirname(SP2_PROTOCOL_PATH), exist_ok=True)
    base = {"version": SP2_ARTIFACT_VERSION, "config": _sp2_config(),
            "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
            "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
            "unit_gates": _sp2_unit_gates()}
    energy_diagnostics, diagnostics = [], []
    try:
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            target = _sp_target_energy(ckpt)
            if (min(target["energy"]) <= SP_TARGET_ENERGY_MIN
                    or target["identity_error"] > 1e-6):
                raise RuntimeError(f"spectral v2 target-energy gate failed: {target}")
            energy_diagnostics.append({"anchor": path, **target})
            del ckpt
        uY = math.sqrt(sum(value for item in energy_diagnostics
                           for value in item["energy"])
                       / (2 * len(energy_diagnostics)))
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            summary = _sp2_model_summary(ckpt, uY)
            if summary["aligned_gain"] < SP_ALIGNED_GAIN_MIN:
                raise RuntimeError(f"spectral v2 compression failed on {path}: {summary}")
            if summary["spectral_v2_null_gain"] > SP_NULL_GAIN_MAX:
                raise RuntimeError(f"spectral v2 null compressed on {path}: {summary}")
            if abs(summary["spectral_v2_seed_delta"]) > SP_SEED_DELTA_MAX:
                raise RuntimeError(f"spectral v2 seed instability on {path}: {summary}")
            if abs(summary["spectral_v2_fold_delta"]) > SP_FOLD_DELTA_MAX:
                raise RuntimeError(f"spectral v2 fold instability on {path}: {summary}")
            if summary["spectral_v2_stat_mse_error"] > SP_STAT_ERROR_MAX:
                raise RuntimeError(f"spectral v2 stat replay failed on {path}: {summary}")
            diagnostics.append({"anchor": path, "summary": summary})
            del ckpt
    except Exception as exc:
        torch.save({**base, "energy_diagnostics": energy_diagnostics,
                    "diagnostics": diagnostics, "error": repr(exc)},
                   SP2_PROTOCOL_PATH + ".failed")
        raise
    artifact = {**base, "uY": uY, "uY_rule": "sqrt_mean_anchor_fold_energy",
                "energy_diagnostics": energy_diagnostics,
                "diagnostics": diagnostics}
    tmp = f"{SP2_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, SP2_PROTOCOL_PATH)
    print(f"saved {SP2_PROTOCOL_PATH} uY={uY:.8g}", flush=True)


def _spectral_v2_stats(ckpt):
    key = id(ckpt)
    if key in _SP2_CACHE:
        return _SP2_CACHE[key]
    protocol = _sp2_protocol()
    summary = _sp2_model_summary(ckpt, protocol["uY"])
    names = ("spectral_v2_free_energy_ratio", "spectral_v2_epiplexity_ratio",
             "spectral_v2_residual_ratio", "spectral_v2_seed_delta",
             "spectral_v2_fold_delta", "spectral_v2_null_gain",
             "spectral_v2_dark_room_energy", "spectral_v2_stat_mse_error",
             "spectral_v2_packet_bits")
    stats = {name: summary[name] for name in names}
    if summary["spectral_v2_stat_mse_error"] > SP_STAT_ERROR_MAX:
        raise RuntimeError(f"spectral v2 candidate replay failed: {summary}")
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite spectral v2 stats: {stats}")
    print(f"spectral v2 uY={protocol['uY']:.8g} summary={summary} stats={stats}",
          flush=True)
    _SP2_CACHE[key] = stats
    return stats


def spectral_v2_free_energy_ratio(ckpt):
    """Paper-scaled free energy for our declared contextual Hellinger adaptation."""
    return _spectral_v2_stats(ckpt)["spectral_v2_free_energy_ratio"]


def spectral_v2_epiplexity_ratio(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_epiplexity_ratio"]


def spectral_v2_residual_ratio(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_residual_ratio"]


def spectral_v2_seed_delta(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_seed_delta"]


def spectral_v2_fold_delta(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_fold_delta"]


def spectral_v2_null_gain(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_null_gain"]


def spectral_v2_dark_room_energy(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_dark_room_energy"]


def spectral_v2_stat_mse_error(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_stat_mse_error"]


def spectral_v2_packet_bits(ckpt):
    return _spectral_v2_stats(ckpt)["spectral_v2_packet_bits"]


def _sp3_config():
    return {
        "paper_coordinates": _sp2_config(),
        "free_energy": ("Cspec=half_logdet_bits",
                        "Lres=n*MSE/(2*lambda*ln2)", SP_LAMBDA, SP_ETA),
        "primary": ("negative_mean_matched_null_minus_aligned_over_L0",
                    SP_WIDTHS, SP_RESERVOIR_SEEDS, "both_folds"),
        "selection": "source_only_absolute_curve_is_diagnostic",
        "raw_stats": "immutable_spectral_v2_sufficient_statistics",
    }


def _sp3_unit_gates():
    generator = torch.Generator().manual_seed(65001)
    n, width, outputs = 256, 12, 7
    x = torch.randn(n, width, generator=generator, dtype=torch.float64)
    x /= math.sqrt(width)
    y = 1e-4 * torch.randn(n, outputs, generator=generator, dtype=torch.float64)
    w = torch.linalg.solve(
        x.T @ x + SP_LAMBDA * torch.eye(width, dtype=torch.float64), x.T @ y)
    residual_coefficient = 1 / (2 * SP_LAMBDA * math.log(2))
    small_w_coefficient = SP_ETA / (2 * math.log(2))
    implied_ridge = small_w_coefficient / residual_coefficient
    coefficient_error = abs(implied_ridge - SP_LAMBDA)
    stationarity = (2 * residual_coefficient * x.T @ (x @ w - y)
                    + 2 * small_w_coefficient * w).abs().max().item()
    eigenvalues = torch.linalg.eigvalsh(w @ w.T).clamp_min(0)
    exact_code = 0.5 * torch.log2(1 + SP_ETA * eigenvalues).sum().item()
    quadratic_code = small_w_coefficient * w.square().sum().item()
    small_w_error = abs(exact_code - quadratic_code) / max(quadratic_code, 1e-30)
    sse = (y - x @ w).square().sum().item()
    residual_error = abs(residual_coefficient * sse
                         - n * (sse / n) / (2 * SP_LAMBDA * math.log(2)))
    candidates = [{"source_total": value, "audit_total": audit}
                  for value, audit in ((8.0, 1.0), (4.0, 2.0), (6.0, -1e9))]
    selected = _sp3_select(candidates)
    shifted = _sp3_select([{**item, "audit_total": -item["audit_total"]}
                           for item in candidates])
    constant_error = abs(((17.0 + 5.0) - (11.0 + 5.0)) - (17.0 - 11.0))
    base = _sp2_unit_gates()
    if (coefficient_error > 1e-12 or stationarity > 1e-10
            or small_w_error > 1e-6 or residual_error > 1e-12
            or selected["source_total"] != shifted["source_total"]
            or constant_error > 1e-12):
        raise RuntimeError("spectral v3 free-energy controls failed")
    return {
        "ridge_free_energy_coefficient_error": coefficient_error,
        "ridge_stationarity_error": stationarity,
        "small_W_code_error": small_w_error,
        "residual_scaling_error": residual_error,
        "matched_width_constant_error": constant_error,
        "paper_prediction_error": base["paper_prediction_error"],
        "paper_weight_error": base["paper_weight_error"],
        "Q_code_error": base["Q_code_error"],
        "source_selection_invariant": True,
    }


@torch.no_grad()
def _sp3_candidate(stats, reservoir, source, mode, width):
    audit = 1 - source
    scale = stats["n"] / (2 * SP_LAMBDA * math.log(2))
    l0_source = scale * stats["s"][source]
    l0_audit = max(scale * stats["s"][audit], 1e-12)
    baseline = l0_audit + SP_INDEX_BITS
    if width == 0:
        return {"width": 0, "Cspec": 0.0,
                "source_total": l0_source + SP_INDEX_BITS,
                "audit_total": baseline, "empty_audit_bits": l0_audit,
                "audit_ratio": 1.0, "epiplexity_ratio": 0.0,
                "residual_ratio": 1.0,
                "source_residual": stats["s"][source],
                "audit_residual": stats["s"][audit]}
    hss, hfs = _sp_H(stats, mode, source)
    source_residual, qz, inverse = _sp2_stat_residual(
        reservoir["G"][source], reservoir["G"][source],
        hss, hss, stats["s"][source], width, stats["n"])
    ga = reservoir["G"][audit, :width, :width].cuda().double()
    hfs = hfs[:width, :width].cuda().double()
    audit_residual = (stats["s"][audit]
                      - 2 * (inverse.T * hfs).sum().item()
                      + (ga.T * qz).sum().item())
    floor = -1e-6 * max(stats["s"])
    if min(source_residual, audit_residual) < floor:
        raise RuntimeError(f"negative spectral v3 residual: "
                           f"{source_residual=}, {audit_residual=}")
    source_residual = max(source_residual, 0.0)
    audit_residual = max(audit_residual, 0.0)
    eigenvalues = torch.linalg.eigvalsh((qz + qz.T) / 2)
    if eigenvalues.min().item() < floor:
        raise RuntimeError(f"negative spectral v3 covariance: {eigenvalues.min().item():g}")
    cspec = 0.5 * torch.log2(
        1 + SP_ETA * width * eigenvalues.clamp_min(0)).sum().item()
    source_bits, audit_bits = scale * source_residual, scale * audit_residual
    audit_total = cspec + audit_bits + SP_INDEX_BITS
    del qz, inverse
    return {"width": width, "Cspec": cspec,
            "source_total": cspec + source_bits + SP_INDEX_BITS,
            "audit_total": audit_total, "empty_audit_bits": l0_audit,
            "audit_ratio": audit_total / baseline,
            "epiplexity_ratio": cspec / l0_audit,
            "residual_ratio": audit_bits / l0_audit,
            "source_residual": source_residual, "audit_residual": audit_residual}


def _sp3_select(candidates):
    return min(enumerate(candidates),
               key=lambda item: (item[1]["source_total"], item[0]))[1]


def _sp3_model_summary(ckpt, uY):
    cells, stat_errors, raw_energy, packet_bits = [], [], [], []
    for seed in SP_RESERVOIR_SEEDS:
        reservoir = _sp2_reservoir(ckpt, seed)
        _sp_reservoir_gate(reservoir)
        stats = _sp2_stats(ckpt, seed, uY)
        stat_errors.append(stats["direct_stat_error"])
        raw_energy.extend(stats["raw_s"])
        packet_bits.append(stats["packet_bits"])
        for fold in range(2):
            aligned = [_sp3_candidate(stats, reservoir, fold, "aligned", width)
                       for width in (0, *SP_WIDTHS)]
            null = [_sp3_candidate(stats, reservoir, fold, "null", width)
                    for width in (0, *SP_WIDTHS)]
            matched = [{"width": a["width"],
                        "gain": (b["audit_total"] - a["audit_total"])
                                / a["empty_audit_bits"]}
                       for a, b in zip(aligned[1:], null[1:])]
            cells.append({"seed": seed, "fold": fold,
                          "aligned": _sp3_select(aligned),
                          "null": _sp3_select(null), "matched": matched,
                          "aligned_curve": aligned})
        del stats, reservoir
        torch.cuda.empty_cache()

    def mean(values):
        return sum(values) / len(values)

    def primary(items):
        return -mean([point["gain"] for cell in items for point in cell["matched"]])

    higher_worse = primary(cells)
    seed_values = [primary([cell for cell in cells if cell["seed"] == seed])
                   for seed in SP_RESERVOIR_SEEDS]
    fold_values = [primary([cell for cell in cells if cell["fold"] == fold])
                   for fold in range(2)]
    selected_ratio = mean([cell["aligned"]["audit_ratio"] for cell in cells])
    summary = {
        "spectral_v3_matched_margin": higher_worse,
        "matched_gain": -higher_worse,
        "spectral_v3_seed_delta": seed_values[0] - seed_values[1],
        "spectral_v3_fold_delta": fold_values[0] - fold_values[1],
        "spectral_v3_source_selected_ratio": selected_ratio,
        "aligned_gain_diagnostic": 1 - selected_ratio,
        "spectral_v3_epiplexity_ratio": mean(
            [cell["aligned"]["epiplexity_ratio"] for cell in cells]),
        "spectral_v3_residual_ratio": mean(
            [cell["aligned"]["residual_ratio"] for cell in cells]),
        "spectral_v3_null_gain": mean(
            [1 - cell["null"]["audit_ratio"] for cell in cells]),
        "spectral_v3_dark_room_energy": mean(raw_energy),
        "spectral_v3_stat_mse_error": max(stat_errors),
        "spectral_v3_packet_bits": max(packet_bits),
        "matched_gain_by_width": {
            width: mean([point["gain"] for cell in cells
                         for point in cell["matched"] if point["width"] == width])
            for width in SP_WIDTHS},
        "selected_widths_diagnostic": [
            (cell["seed"], cell["fold"], cell["aligned"]["width"],
             cell["null"]["width"]) for cell in cells],
    }
    summary.update({f"spectral_v3_width_{width}": mean([
        next(point["audit_ratio"] for point in cell["aligned_curve"]
             if point["width"] == width) for cell in cells]) for width in SP_WIDTHS})
    return summary


def _sp3_protocol():
    failed = SP3_PROTOCOL_PATH + ".failed"
    if not os.path.exists(SP3_PROTOCOL_PATH):
        raise RuntimeError(
            "missing spectral v3 protocol; run python measures.py --build-spectral-v3-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(SP3_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed spectral v3 calibration {failed}")
    artifact = torch.load(SP3_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    expected = {"version": SP3_ARTIFACT_VERSION, "config": _sp3_config(),
                "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
                "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS)}
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise RuntimeError("spectral v3 protocol identity mismatch")
    if (not isinstance(artifact.get("uY"), float) or not math.isfinite(artifact["uY"])
            or artifact["uY"] <= 0):
        raise RuntimeError("spectral v3 protocol has invalid uY")
    unit = artifact.get("unit_gates", {})
    errors = [unit.get(key, math.inf) for key in
              ("ridge_free_energy_coefficient_error", "ridge_stationarity_error",
               "small_W_code_error", "residual_scaling_error",
               "matched_width_constant_error", "paper_prediction_error",
               "paper_weight_error", "Q_code_error")]
    if (not all(math.isfinite(value) and value <= 1e-6 for value in errors)
            or unit.get("source_selection_invariant") is not True):
        raise RuntimeError("spectral v3 protocol unit gates failed")
    return artifact


def build_spectral_v3_protocol():
    os.makedirs(os.path.dirname(SP3_PROTOCOL_PATH), exist_ok=True)
    base = {"version": SP3_ARTIFACT_VERSION, "config": _sp3_config(),
            "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
            "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
            "unit_gates": _sp3_unit_gates()}
    energy_diagnostics, diagnostics = [], []
    try:
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            target = _sp_target_energy(ckpt)
            if (min(target["energy"]) <= SP_TARGET_ENERGY_MIN
                    or target["identity_error"] > 1e-6):
                raise RuntimeError(f"spectral v3 target-energy gate failed: {target}")
            energy_diagnostics.append({"anchor": path, **target})
            del ckpt
        uY = math.sqrt(sum(value for item in energy_diagnostics
                           for value in item["energy"])
                       / (2 * len(energy_diagnostics)))
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            summary = _sp3_model_summary(ckpt, uY)
            if summary["matched_gain"] < SP_ALIGNED_GAIN_MIN:
                raise RuntimeError(f"spectral v3 matched compression failed on {path}: {summary}")
            if abs(summary["spectral_v3_seed_delta"]) > SP_SEED_DELTA_MAX:
                raise RuntimeError(f"spectral v3 seed instability on {path}: {summary}")
            if abs(summary["spectral_v3_fold_delta"]) > SP_FOLD_DELTA_MAX:
                raise RuntimeError(f"spectral v3 fold instability on {path}: {summary}")
            if summary["spectral_v3_stat_mse_error"] > SP_STAT_ERROR_MAX:
                raise RuntimeError(f"spectral v3 stat replay failed on {path}: {summary}")
            diagnostics.append({"anchor": path, "summary": summary})
            del ckpt
    except Exception as exc:
        torch.save({**base, "energy_diagnostics": energy_diagnostics,
                    "diagnostics": diagnostics, "error": repr(exc)},
                   SP3_PROTOCOL_PATH + ".failed")
        raise
    artifact = {**base, "uY": uY, "uY_rule": "sqrt_mean_anchor_fold_energy",
                "energy_diagnostics": energy_diagnostics, "diagnostics": diagnostics}
    tmp = f"{SP3_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, SP3_PROTOCOL_PATH)
    print(f"saved {SP3_PROTOCOL_PATH} uY={uY:.8g}", flush=True)


def _spectral_v3_stats(ckpt):
    key = id(ckpt)
    if key in _SP3_CACHE:
        return _SP3_CACHE[key]
    protocol = _sp3_protocol()
    summary = _sp3_model_summary(ckpt, protocol["uY"])
    names = ("spectral_v3_matched_margin", "spectral_v3_seed_delta",
             "spectral_v3_fold_delta", "spectral_v3_source_selected_ratio",
             "spectral_v3_epiplexity_ratio", "spectral_v3_residual_ratio",
             "spectral_v3_null_gain", "spectral_v3_dark_room_energy",
             "spectral_v3_stat_mse_error", "spectral_v3_packet_bits",
             *(f"spectral_v3_width_{width}" for width in SP_WIDTHS))
    stats = {name: summary[name] for name in names}
    if summary["spectral_v3_stat_mse_error"] > SP_STAT_ERROR_MAX:
        raise RuntimeError(f"spectral v3 candidate replay failed: {summary}")
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite spectral v3 stats: {stats}")
    print(f"spectral v3 uY={protocol['uY']:.8g} summary={summary} stats={stats}",
          flush=True)
    _SP3_CACHE[key] = stats
    return stats


def spectral_v3_matched_margin(ckpt):
    """Negative matched aligned-vs-row-shift free-energy margin; higher is worse."""
    return _spectral_v3_stats(ckpt)["spectral_v3_matched_margin"]


def spectral_v3_seed_delta(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_seed_delta"]


def spectral_v3_fold_delta(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_fold_delta"]


def spectral_v3_source_selected_ratio(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_source_selected_ratio"]


def spectral_v3_epiplexity_ratio(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_epiplexity_ratio"]


def spectral_v3_residual_ratio(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_residual_ratio"]


def spectral_v3_null_gain(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_null_gain"]


def spectral_v3_dark_room_energy(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_dark_room_energy"]


def spectral_v3_stat_mse_error(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_stat_mse_error"]


def spectral_v3_packet_bits(ckpt):
    return _spectral_v3_stats(ckpt)["spectral_v3_packet_bits"]


def spectral_v3_width(ckpt, width):
    return _spectral_v3_stats(ckpt)[f"spectral_v3_width_{width}"]


def _pc_truncate(left, right, rank):
    rank = min(int(rank), left.shape[0], left.shape[1],
               right.shape[0], right.shape[1])
    if rank < 1 or left.shape[1] != right.shape[0]:
        raise ValueError("invalid functional patch factor shapes/rank")
    return left[:, :rank].contiguous(), right[:rank].contiguous()


def _pc_header(rank, qbits):
    try:
        code = PC_RANKS.index(rank) * len(PC_QBITS) + PC_QBITS.index(qbits)
    except ValueError as exc:
        raise ValueError(f"unsupported patch rank/precision: {rank}/{qbits}") from exc
    return bytes((code,))


def _pc_decode_header(value):
    if value >= len(PC_RANKS) * len(PC_QBITS):
        raise ValueError(f"reserved patch codec header: {value}")
    return PC_RANKS[value // len(PC_QBITS)], PC_QBITS[value % len(PC_QBITS)]


def _pc_raw_bytes(value):
    if sys.byteorder != "little":
        raise RuntimeError("functional patch codec requires little endian")
    return value.detach().cpu().contiguous().numpy().tobytes(order="C")


def _pc_pack_quantized(value, qbits):
    limit = (1 << (qbits - 1)) - 1
    peak = value.float().abs().max().item()
    scale_raw = struct.pack("<f", peak / limit if peak else 1.0)
    scale = struct.unpack("<f", scale_raw)[0]
    if not (scale > 0 and math.isfinite(scale)):
        raise ValueError("invalid functional patch quantization scale")
    code = ((value.float() / scale).round().clamp(-limit, limit)
            .to(torch.int16).add(limit).flatten().cpu())
    if qbits == 8:
        packed = _pc_raw_bytes(code.to(torch.uint8))
    elif qbits == 4:
        if code.numel() % 2:
            code = torch.cat((code, torch.zeros(1, dtype=code.dtype)))
        packed = _pc_raw_bytes(
            (code[0::2] | (code[1::2] << 4)).to(torch.uint8))
    else:
        raise ValueError("integer patch precision must be 4 or 8")
    return scale_raw + packed


def _pc_unpack_quantized(raw, offset, count, qbits):
    if offset + 4 > len(raw):
        raise ValueError("truncated patch quantization scale")
    scale = struct.unpack_from("<f", raw, offset)[0]
    offset += 4
    if not (scale > 0 and math.isfinite(scale)):
        raise ValueError("invalid patch quantization scale")
    size = (count * qbits + 7) // 8
    if offset + size > len(raw):
        raise ValueError("truncated quantized patch tensor")
    packed = torch.frombuffer(bytearray(raw[offset:offset + size]), dtype=torch.uint8)
    offset += size
    if qbits == 8:
        code = packed.to(torch.int16)
    else:
        code = torch.empty(2 * len(packed), dtype=torch.int16)
        code[0::2] = packed.to(torch.int16) & 15
        code[1::2] = packed.to(torch.int16) >> 4
        if count % 2 and code[count].item() != 0:
            raise ValueError("nonzero functional patch padding nibble")
    limit = (1 << (qbits - 1)) - 1
    code = code[:count]
    if (code > 2 * limit).any():
        raise ValueError("reserved functional patch quantization symbol")
    return (code - limit).float() * scale, offset


def _pc_encode(factors, specs, rank, qbits):
    payload = bytearray(_pc_header(rank, qbits))
    for name, out_dim, in_dim in specs:
        left, right = _pc_truncate(*factors[name], min(rank, out_dim, in_dim))
        for value in (left, right):
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite patch factors for {name}")
            if qbits == 16:
                half = value.half()
                if not torch.isfinite(half).all():
                    raise ValueError(f"FP16 patch overflow for {name}")
                payload.extend(_pc_raw_bytes(half))
            else:
                payload.extend(_pc_pack_quantized(value, qbits))
    payload = bytes(payload)
    return {"payload": payload, "bits": 8 * len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "rank": rank, "qbits": qbits}


def _pc_decode(payload, specs):
    if sys.byteorder != "little" or not payload:
        raise ValueError("empty patch or non-little-endian host")
    rank, qbits = _pc_decode_header(payload[0])
    offset, factors, deltas = 1, {}, {}
    for name, out_dim, in_dim in specs:
        effective = min(rank, out_dim, in_dim)
        values = []
        for shape in ((out_dim, effective), (effective, in_dim)):
            count = shape[0] * shape[1]
            if qbits == 16:
                size = 2 * count
                if offset + size > len(payload):
                    raise ValueError("truncated FP16 patch tensor")
                value = torch.frombuffer(
                    bytearray(payload[offset:offset + size]),
                    dtype=torch.float16).clone().reshape(shape).float()
                offset += size
            else:
                value, offset = _pc_unpack_quantized(
                    payload, offset, count, qbits)
                value = value.reshape(shape)
            if not torch.isfinite(value).all():
                raise ValueError("non-finite decoded functional patch factor")
            values.append(value)
        factors[name] = tuple(values)
        deltas[name] = values[0] @ values[1]
    if offset != len(payload):
        raise ValueError(f"trailing patch bytes: {len(payload) - offset}")
    return {"rank": rank, "qbits": qbits, "factors": factors,
            "deltas": deltas, "bits": 8 * len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def _pc_controlled_program(factors, specs, rank, qbits):
    generator = torch.Generator().manual_seed(PC_CONTROL_SEED)
    control = {}
    for name, out_dim, in_dim in specs:
        left, right = _pc_truncate(*factors[name], min(rank, out_dim, in_dim))
        out_order = torch.randperm(out_dim, generator=generator)
        in_order = torch.randperm(in_dim, generator=generator)
        out_sign = 2 * torch.randint(2, (out_dim,), generator=generator) - 1
        in_sign = 2 * torch.randint(2, (in_dim,), generator=generator) - 1
        control[name] = (left[out_order] * out_sign[:, None],
                         right[:, in_order] * in_sign[None, :])
    return _pc_encode(control, specs, rank, qbits)


def _pc_config():
    return {
        "receiver": (4, 256, 4, "LLLL", PC_RECEIVER_SEED,
                     "one_train_epoch", PC_RECEIVER_BATCH, 3e-4,
                     (0.9, 0.95), 0.1),
        "rows": (PC_ROW_SEED, PC_FOLD_ROWS, PC_FIT_ROWS, PC_CAL_ROWS, PC_LEN),
        "patch": ("all_nn_linear", "B_at_A", "A_normal_inv_sqrt_in",
                  "B_zero", PC_PATCH_SEEDS, PC_BATCH, 1e-3,
                  (0.9, 0.95), 0.0, PC_EPOCHS),
        "codec": ("functional_patch_codec_v1", PC_RANKS, PC_QBITS,
                  "one_byte_rank_precision_header", "per_factor_fp32_scale",
                  "little_endian", "float64_small_core_svd_float32_factors",
                  PC_STOP_BITS,
                  "separate_epoch_stop_field"),
        "loss": "full_teacher_soft_KL", "null_roll": PC_NULL_ROLL,
        "selection": "source_calibration_only_audit_carried",
        "budget": ("exponential", "full_train_prediction_horizon",
                   PC_NONZERO_MASS_MIN),
        "controls": ("row_shift", "decoded_reverse", "signed_permutation",
                     PC_CONTROL_SEED, "zero"),
        "gates": (PC_CODEC_ERROR_MAX, PC_CODEC_NUMERIC_MAX, PC_DECOMP_ERROR_MAX,
                  PC_NULL_MARGIN_MIN, PC_CONTROL_GAIN_MAX,
                  PC_SEED_DELTA_MAX, PC_FOLD_DELTA_MAX,
                  PC_BASE_RATIO_MIN, PC_BASE_RATIO_MAX,
                  "matched_32_row_base_balance",
                  "anchor_row_null_margin", "anchor_reverse_gain",
                  "anchor_orientation_gain"),
    }


def _pc_config_hash():
    return hashlib.sha256(repr(_pc_config()).encode()).hexdigest()


def _pc_rows():
    global _PC_ROWS_CACHE, _PC_TRAIN_TOKENS
    if _PC_ROWS_CACHE is not None:
        return _PC_ROWS_CACHE
    rows = load_all_seqs(paths.TRAIN_FILE, PC_LEN)
    _PC_TRAIN_TOKENS = rows.numel()
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(PC_ROW_SEED))
    if len(rows) < 2 * PC_FOLD_ROWS + 1:
        raise RuntimeError("not enough TRAIN rows for functional patch protocol")
    patch = rows[order[:2 * PC_FOLD_ROWS]].contiguous()
    receiver = rows[order[2 * PC_FOLD_ROWS:]].contiguous()
    _PC_ROWS_CACHE = (patch[:PC_FOLD_ROWS], patch[PC_FOLD_ROWS:], receiver)
    return _PC_ROWS_CACHE


def _pc_train_tokens():
    _pc_rows()
    return _PC_TRAIN_TOKENS


def _pc_receiver_identity(vocab, row_count):
    return {
        "version": PC_ARTIFACT_VERSION, "vocab": vocab, "rows": row_count,
        "seed": PC_RECEIVER_SEED, "train": _file_id(paths.TRAIN_FILE),
        "config_hash": _pc_config_hash(), "runtime": _rct_runtime(),
    }


def _pc_receiver_artifact(vocab):
    if not os.path.exists(PC_RECEIVER_PATH):
        return None
    artifact = torch.load(
        PC_RECEIVER_PATH, map_location="cpu", weights_only=False, mmap=True)
    _, _, receiver_rows = _pc_rows()
    identity = _pc_receiver_identity(vocab, len(receiver_rows))
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    state = artifact.get("state_dict")
    if not isinstance(state, dict) or not state:
        return None
    if not all(isinstance(value, torch.Tensor)
               and (not value.is_floating_point() or torch.isfinite(value).all())
               for value in state.values()):
        raise RuntimeError("functional patch receiver has non-finite state")
    return artifact


def _pc_new_receiver(vocab):
    config = GPTConfig(sequence_len=PC_LEN, vocab_size=vocab, n_layer=4,
                       n_head=4, n_kv_head=4, n_embd=256,
                       window_pattern="LLLL")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    return model


def build_patch_receiver():
    vocabs = []
    for path in RCT_ANCHORS:
        anchor = torch.load(path, map_location="cpu", weights_only=False)
        vocabs.append(anchor["config"]["vocab_size"])
        del anchor
    if len(set(vocabs)) != 1:
        raise RuntimeError(f"patch anchors use different vocabularies: {vocabs}")
    vocab = vocabs[0]
    if _pc_receiver_artifact(vocab) is not None:
        print(f"reuse {PC_RECEIVER_PATH}", flush=True)
        return
    _, _, rows = _pc_rows()
    torch.manual_seed(PC_RECEIVER_SEED)
    torch.cuda.manual_seed_all(PC_RECEIVER_SEED)
    model = _pc_new_receiver(vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4,
                                  betas=(0.9, 0.95), weight_decay=0.1)
    order = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(PC_RECEIVER_SEED))
    total = 0.0
    model.train()
    for i in range(0, len(rows), PC_RECEIVER_BATCH):
        batch = rows[order[i:i + PC_RECEIVER_BATCH]].cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(batch[:, :-1].contiguous(), batch[:, 1:].contiguous())
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite functional patch receiver loss")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
        if i % (32 * PC_RECEIVER_BATCH) == 0:
            print(f"patch receiver rows={min(i + len(batch), len(rows))}/{len(rows)} "
                  f"ce={loss.item():.5f}", flush=True)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    artifact = {**_pc_receiver_identity(vocab, len(rows)), "state_dict": state,
                "mean_train_ce": total / len(rows)}
    os.makedirs(os.path.dirname(PC_RECEIVER_PATH), exist_ok=True)
    tmp = f"{PC_RECEIVER_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, PC_RECEIVER_PATH)
    print(f"saved {PC_RECEIVER_PATH} ce={artifact['mean_train_ce']:.6g}", flush=True)
    del model, optimizer, artifact, state
    torch.cuda.empty_cache()


def _pc_receiver(ckpt):
    vocab = ckpt["config"]["vocab_size"]
    artifact = _pc_receiver_artifact(vocab)
    if artifact is None:
        raise RuntimeError(
            "missing/stale patch receiver; run python measures.py --build-patch-receiver")
    model = _pc_new_receiver(vocab)
    model.load_state_dict(artifact["state_dict"])
    return model


def _pc_linears(model):
    return [(name, module) for name, module in sorted(model.named_modules())
            if isinstance(module, torch.nn.Linear)]


def _pc_linear_forward(self, inputs):
    return (F.linear(inputs, self.weight)
            + F.linear(F.linear(inputs, self.patch_A), self.patch_B))


def _pc_attach(model, seed):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for _, module in _pc_linears(model):
        out_dim, in_dim = module.weight.shape
        rank = min(64, out_dim, in_dim)
        a = torch.randn(rank, in_dim, device="cuda", generator=generator)
        a /= math.sqrt(in_dim)
        module.register_parameter("patch_A", torch.nn.Parameter(a))
        module.register_parameter(
            "patch_B", torch.nn.Parameter(torch.zeros(out_dim, rank, device="cuda")))
        module.forward = _pc_linear_forward.__get__(module, torch.nn.Linear)
    return model


def _pc_patch_state(model):
    return {name: (module.patch_A.detach().cpu(), module.patch_B.detach().cpu())
            for name, module in _pc_linears(model)}


def _pc_load_patch_state(model, state):
    modules = dict(_pc_linears(model))
    if set(state) != set(modules):
        raise RuntimeError("functional patch state has another module catalogue")
    with torch.no_grad():
        for name, (a, b) in state.items():
            modules[name].patch_A.copy_(a)
            modules[name].patch_B.copy_(b)


@torch.no_grad()
def _pc_canonical_factors(model):
    """Canonical SVD factors via the exact small core of each rank-64 delta."""
    specs, factors = [], {}
    for name, module in _pc_linears(model):
        # The rank-64 core can be ill-conditioned even when B @ A is benign.
        # Factor it in float64, then gate the float32 factors we actually encode.
        b, a = module.patch_B.float(), module.patch_A.float()
        bd, ad = b.double(), a.double()
        qb, rb = torch.linalg.qr(bd, mode="reduced")
        qa, ra = torch.linalg.qr(ad.T, mode="reduced")
        u, singular, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        u, vh = qb @ u, vh @ qa.T
        pivot = u.abs().argmax(0)
        sign = torch.sign(u[pivot, torch.arange(len(singular), device=u.device)])
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        root = singular.clamp_min(0).sqrt()
        left_live = (u * sign * root).float()
        right_live = (root[:, None] * sign[:, None] * vh).float()
        delta = b @ a
        error = (left_live @ right_live - delta).abs().max().item()
        error /= max(delta.abs().max().item(), 1.0)
        if not math.isfinite(error) or error > PC_CODEC_NUMERIC_MAX:
            raise RuntimeError(f"functional patch canonical SVD failed for {name}: {error:g}")
        left = left_live.cpu().contiguous()
        right = right_live.cpu().contiguous()
        specs.append((name, module.weight.shape[0], module.weight.shape[1]))
        factors[name] = (left, right)
    return tuple(specs), factors


def _pc_apply(model, replay=None, reverse=False):
    modules = dict(_pc_linears(model))
    with torch.no_grad():
        for name, module in modules.items():
            module.patch_A.zero_()
            module.patch_B.zero_()
            if replay is None:
                continue
            left, right = replay["factors"][name]
            rank = left.shape[1]
            module.patch_A[:rank].copy_(right)
            module.patch_B[:, :rank].copy_(-left if reverse else left)


def _pc_codec_error(replay, specs):
    generator = torch.Generator().manual_seed(58001)
    error = 0.0
    for name, _, in_dim in specs:
        left, right = replay["factors"][name]
        inputs = torch.randn(2, in_dim, generator=generator)
        factored = F.linear(F.linear(inputs, right), left)
        dense = F.linear(inputs, replay["deltas"][name])
        scale = max(dense.abs().max().item(), 1.0)
        error = max(error, (factored - dense).abs().max().item() / scale)
    return error


@torch.no_grad()
def _pc_distortions(teacher, receiver, rows, target_rows, replays, reverse=False):
    receiver.eval()
    teacher.eval()
    vocab = receiver.config.vocab_size
    qsum = torch.zeros(PC_LEN, vocab, device="cuda", dtype=torch.float64)
    psums = [torch.zeros_like(qsum) for _ in replays]
    joints = [0.0 for _ in replays]
    for i in range(0, len(rows), PC_BATCH):
        inputs = rows[i:i + PC_BATCH, :-1].cuda()
        targets = target_rows[i:i + PC_BATCH, :-1].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logq = F.log_softmax(teacher(targets).float(), dim=-1)
        q = logq.exp()
        qsum += q.double().sum(0)
        for index, replay in enumerate(replays):
            _pc_apply(receiver, replay, reverse=reverse)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logp = F.log_softmax(receiver(inputs).float(), dim=-1)
            p = logp.exp()
            joints[index] += (q * (logq - logp)).sum(-1).double().sum().item()
            psums[index] += p.double().sum(0)
    qbar = qsum / len(rows)
    qbar /= qbar.sum(-1, keepdim=True)
    output = []
    for joint, psum in zip(joints, psums):
        pbar = psum / len(rows)
        pbar /= pbar.sum(-1, keepdim=True)
        marginal = (qbar * (qbar.log() - pbar.log())).sum(-1).mean().item()
        joint /= len(rows) * PC_LEN
        context = joint - marginal
        decomposition_error = max(-context, 0.0)
        values = (joint, marginal, context, decomposition_error)
        if (not all(math.isfinite(value) for value in values)
                or decomposition_error > PC_DECOMP_ERROR_MAX):
            raise RuntimeError(f"invalid functional patch decomposition: {values}")
        output.append({"joint": max(joint, 0.0),
                       "marginal": max(marginal, 0.0),
                       "context": max(context, 0.0),
                       "decomposition_error": decomposition_error})
    _pc_apply(receiver)
    return output


@torch.no_grad()
def _pc_live_replay_kls(receiver, rows, live, replay):
    receiver.eval()
    totals = [0.0 for _ in live]
    for i in range(0, len(rows), PC_BATCH):
        inputs = rows[i:i + PC_BATCH, :-1].cuda()
        for index, (live_program, replay_program) in enumerate(zip(live, replay)):
            _pc_apply(receiver, live_program)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logp = F.log_softmax(receiver(inputs).float(), dim=-1)
            _pc_apply(receiver, replay_program)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logq = F.log_softmax(receiver(inputs).float(), dim=-1)
            totals[index] += (logp.exp() * (logp - logq)).sum(-1).double().sum().item()
    _pc_apply(receiver)
    return [max(value / (len(rows) * PC_LEN), 0.0) for value in totals]


def _pc_programs(model, epoch, mode):
    specs, factors = _pc_canonical_factors(model)
    programs, live_replays, decoded_replays = [], [], []
    for rank in PC_RANKS:
        live_factors = {name: _pc_truncate(*factors[name], rank)
                        for name, _, _ in specs}
        live_replay = {"rank": rank, "factors": live_factors}
        for qbits in PC_QBITS:
            encoded = _pc_encode(factors, specs, rank, qbits)
            decoded = _pc_decode(encoded["payload"], specs)
            if (decoded["sha256"] != encoded["sha256"]
                    or decoded["bits"] != encoded["bits"]
                    or (decoded["rank"], decoded["qbits"]) != (rank, qbits)
                    or encoded["bits"] != 8 * len(encoded["payload"])):
                raise RuntimeError("functional patch byte replay/accounting failed")
            numeric_error = _pc_codec_error(decoded, specs)
            decoded.pop("deltas")
            orientation = None
            if mode == "aligned":
                orientation = _pc_controlled_program(
                    factors, specs, rank, qbits)
                if orientation["bits"] != encoded["bits"]:
                    raise RuntimeError("functional patch control is not bit matched")
            programs.append({"epoch": epoch, "rank": rank, "qbits": qbits,
                             "codec_bits": encoded["bits"],
                             "stop_bits": PC_STOP_BITS,
                             "bits": encoded["bits"] + PC_STOP_BITS,
                             "payload": encoded["payload"],
                             "orientation_payload": (orientation["payload"]
                                                     if orientation else None),
                             "sha256": encoded["sha256"],
                             "numeric_error": numeric_error})
            live_replays.append(live_replay)
            decoded_replays.append(decoded)
    return specs, programs, live_replays, decoded_replays


def _pc_update_best(best, programs, distortions, replay_kls, base):
    for program, distortion, replay_kl in zip(programs, distortions, replay_kls):
        if not math.isfinite(replay_kl) or replay_kl < 0:
            raise RuntimeError(f"invalid functional patch replay KL: {replay_kl}")
        item = {**program, "source_context": distortion["context"],
                "source_ratio": distortion["context"] / base,
                "replay_kl": replay_kl,
                "order": (PC_EPOCHS.index(program["epoch"]),
                          PC_RANKS.index(program["rank"]),
                          PC_QBITS.index(program["qbits"]))}
        old = best.get(program["bits"])
        if old is None or (item["source_ratio"], item["order"]) < (
                old["source_ratio"], old["order"]):
            best[program["bits"]] = item


def _pc_frontier(best):
    points = [{"bits": 0, "codec_bits": 0, "source_ratio": 1.0,
               "stop_bits": 0,
               "epoch": 0, "rank": 0, "qbits": 0, "payload": None,
               "orientation_payload": None, "replay_kl": 0.0,
               "numeric_error": 0.0}]
    best_source = 1.0
    for item in sorted(best.values(), key=lambda value: (value["bits"], value["order"])):
        if item["source_ratio"] < best_source:
            points.append(item)
            best_source = item["source_ratio"]
    return points


def _pc_expectation(points, b0, key):
    if not math.isfinite(b0) or b0 <= 0:
        raise RuntimeError(f"invalid functional patch budget mean: {b0}")
    score = 0.0
    for left, right in zip(points, points[1:]):
        score += left[key] * (math.exp(-left["bits"] / b0)
                              - math.exp(-right["bits"] / b0))
    score += points[-1][key] * math.exp(-points[-1]["bits"] / b0)
    if not math.isfinite(score):
        raise RuntimeError("non-finite functional patch outage integral")
    return score


def _pc_fragment_path(ckpt, seed, fold, mode):
    model = os.path.splitext(os.path.basename(_fr_model_path(ckpt)))[0]
    name = f"{model}_s{seed}_f{fold}_{mode}.pt"
    return os.path.join(_fr_run_dir(ckpt), PC_FRAGMENT_DIR, name)


def _pc_fragment_identity(ckpt, seed, fold, mode):
    return {
        "version": PC_ARTIFACT_VERSION, "model": _file_id(_fr_model_path(ckpt)),
        "receiver": _file_id(PC_RECEIVER_PATH), "train": _file_id(paths.TRAIN_FILE),
        "config_hash": _pc_config_hash(), "runtime": _rct_runtime(),
        "spec": (seed, fold, mode),
    }


def _pc_save_fragment(path, identity, **values):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save({**identity, **values}, tmp)
    os.replace(tmp, path)


def _pc_load_fragment(ckpt, seed, fold, mode):
    path = _pc_fragment_path(ckpt, seed, fold, mode)
    if not os.path.exists(path):
        return path, None
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    identity = _pc_fragment_identity(ckpt, seed, fold, mode)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return path, None
    if artifact.get("status") not in ("running", "complete"):
        return path, None
    if artifact["status"] == "running":
        required = ("epoch", "best", "numeric_error", "patch_state", "optimizer")
        if (any(key not in artifact for key in required)
                or artifact.get("epoch") not in PC_EPOCHS
                or not isinstance(artifact.get("best"), dict)):
            return path, None
    else:
        result = artifact.get("result")
        required = ("score", "tail", "b0_bits", "nonzero_mass",
                    "expected_bits", "tail_bits", "replay_kl", "numeric_error",
                    "frontier")
        if not isinstance(result, dict):
            return path, None
        scalar = [value for key, value in result.items()
                  if key != "frontier" and value is not None]
        if (any(key not in result for key in required)
                or not isinstance(result.get("frontier"), list)
                or not result["frontier"]
                or not all(isinstance(value, (int, float)) and math.isfinite(value)
                           for value in scalar)):
            return path, None
    return path, artifact


def _pc_soft_kl(teacher, receiver, inputs, targets):
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logq = F.log_softmax(teacher(targets).float(), dim=-1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logp = F.log_softmax(receiver(inputs).float(), dim=-1)
    return (logq.exp() * (logq - logp)).sum(-1).mean()


def _pc_null_targets(rows):
    targets = rows.roll(-PC_NULL_ROLL, 0)
    if not torch.equal(targets.roll(PC_NULL_ROLL, 0), rows):
        raise RuntimeError("functional patch null did not preserve row marginals")
    return targets


def _pc_path(ckpt, teacher, source, audit, base_source, base_audit,
             budget_base, train_tokens, seed, fold, mode):
    path, artifact = _pc_load_fragment(ckpt, seed, fold, mode)
    if artifact is not None and artifact["status"] == "complete":
        return artifact["result"]
    fit, calibration = source[:PC_FIT_ROWS], source[PC_FIT_ROWS:]
    if mode == "null":
        fit_targets = _pc_null_targets(fit)
        calibration_targets = _pc_null_targets(calibration)
    else:
        fit_targets, calibration_targets = fit, calibration

    receiver = _pc_attach(_pc_receiver(ckpt), seed)
    evaluator = _pc_attach(_pc_receiver(ckpt), 0)
    parameters = [parameter for _, module in _pc_linears(receiver)
                  for parameter in (module.patch_A, module.patch_B)]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, betas=(0.9, 0.95),
                                  weight_decay=0.0)
    start, best, numeric_error = 0, {}, 0.0
    if artifact is not None:
        start = artifact["epoch"]
        best = artifact["best"]
        numeric_error = artifact["numeric_error"]
        _pc_load_patch_state(receiver, artifact["patch_state"])
        optimizer.load_state_dict(artifact["optimizer"])
    receiver.train()
    for epoch in range(start + 1, PC_EPOCHS[-1] + 1):
        order = torch.randperm(
            len(fit), generator=torch.Generator().manual_seed(seed * 1000003 + epoch))
        epoch_loss = 0.0
        for i in range(0, len(fit), PC_BATCH):
            ids = order[i:i + PC_BATCH]
            inputs = fit[ids, :-1].cuda()
            targets = fit_targets[ids, :-1].cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = _pc_soft_kl(teacher, receiver, inputs, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite functional patch training loss")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(ids)
        if epoch not in PC_EPOCHS:
            continue
        specs, programs, live, decoded = _pc_programs(receiver, epoch, mode)
        source_distortions = _pc_distortions(
            teacher, evaluator, calibration, calibration_targets, decoded)
        replay_kls = _pc_live_replay_kls(evaluator, calibration, live, decoded)
        _pc_update_best(best, programs, source_distortions, replay_kls, base_source)
        numeric_error = max(numeric_error,
                            max(program["numeric_error"] for program in programs))
        print(f"patch {mode} seed={seed} fold={fold} epoch={epoch} "
              f"kl={epoch_loss / len(fit):.6g} "
              f"best={min(item['source_ratio'] for item in best.values()):.5f}",
              flush=True)
        identity = _pc_fragment_identity(ckpt, seed, fold, mode)
        _pc_save_fragment(
            path, identity, status="running", epoch=epoch, best=best,
            numeric_error=numeric_error, patch_state=_pc_patch_state(receiver),
            optimizer=optimizer.state_dict())
        del programs, live, decoded, source_distortions, replay_kls
        torch.cuda.empty_cache()

    points = _pc_frontier(best)
    selected = points[1:]
    decoded = []
    orientation = []
    for point in selected:
        replay = _pc_decode(point["payload"],
                            tuple((name, module.weight.shape[0], module.weight.shape[1])
                                  for name, module in _pc_linears(evaluator)))
        replay.pop("deltas")
        decoded.append(replay)
        if mode == "aligned":
            control = _pc_decode(
                point["orientation_payload"],
                tuple((name, module.weight.shape[0], module.weight.shape[1])
                      for name, module in _pc_linears(evaluator)))
            control.pop("deltas")
            orientation.append(control)
    audits = (_pc_distortions(teacher, evaluator, audit, audit, decoded)
              if decoded else [])
    reverse = (_pc_distortions(teacher, evaluator, audit, audit, decoded, reverse=True)
               if mode == "aligned" and decoded else [])
    oriented = (_pc_distortions(teacher, evaluator, audit, audit, orientation)
                if mode == "aligned" and orientation else [])
    points[0].update(audit_ratio=1.0, reverse_ratio=1.0, orientation_ratio=1.0)
    for index, point in enumerate(selected):
        point["audit_ratio"] = audits[index]["context"] / base_audit
        if mode == "aligned":
            point["reverse_ratio"] = reverse[index]["context"] / base_audit
            point["orientation_ratio"] = oriented[index]["context"] / base_audit
        else:
            point["reverse_ratio"] = point["orientation_ratio"] = float("nan")
    b0 = budget_base * train_tokens / math.log(2)
    score = _pc_expectation(points, b0, "audit_ratio")
    result = {
        "score": score, "tail": points[-1]["audit_ratio"], "b0_bits": b0,
        "nonzero_mass": math.exp(-min(best) / b0),
        "expected_bits": _pc_expectation(
            [{**point, "selected_bits": point["bits"]} for point in points],
            b0, "selected_bits"),
        "tail_bits": points[-1]["bits"],
        "replay_kl": max((point["replay_kl"] for point in points), default=0.0),
        "numeric_error": numeric_error,
        "reverse_score": (_pc_expectation(points, b0, "reverse_ratio")
                          if mode == "aligned" else None),
        "orientation_score": (_pc_expectation(points, b0, "orientation_ratio")
                              if mode == "aligned" else None),
        "frontier": [{key: value for key, value in point.items()
                      if key not in ("payload", "orientation_payload", "order")}
                     for point in points],
    }
    values = [value for key, value in result.items()
              if key not in ("frontier",) and value is not None]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError(f"non-finite functional patch result: {result}")
    identity = _pc_fragment_identity(ckpt, seed, fold, mode)
    _pc_save_fragment(path, identity, status="complete", result=result)
    del receiver, evaluator, optimizer
    torch.cuda.empty_cache()
    return result


def _pc_unit_gates():
    generator = torch.Generator().manual_seed(59001)
    specs = (("a", 9, 8), ("b", 11, 9))
    factors = {
        name: (torch.randn(out_dim, min(out_dim, in_dim), generator=generator),
               torch.randn(min(out_dim, in_dim), in_dim, generator=generator))
        for name, out_dim, in_dim in specs
    }
    replay_error = 0.0
    for rank in PC_RANKS:
        for qbits in PC_QBITS:
            encoded = _pc_encode(factors, specs, rank, qbits)
            decoded = _pc_decode(encoded["payload"], specs)
            if (encoded["bits"] != 8 * len(encoded["payload"])
                    or encoded["sha256"] != decoded["sha256"]
                    or (decoded["rank"], decoded["qbits"]) != (rank, qbits)):
                raise RuntimeError("functional patch codec unit gate failed")
            replay_error = max(replay_error, _pc_codec_error(decoded, specs))
    odd = (("odd", 5, 3),)
    odd_factors = {"odd": (torch.randn(5, 1, generator=generator),
                           torch.randn(1, 3, generator=generator))}
    if _pc_encode(odd_factors, odd, 1, 4)["bits"] != 8 + 32 + 8 * 3 + 32 + 8 * 2:
        raise RuntimeError("functional patch four-bit padding gate failed")
    orientation = _pc_controlled_program(factors, specs, 2, 8)
    aligned = _pc_encode(factors, specs, 2, 8)
    if orientation["bits"] != aligned["bits"]:
        raise RuntimeError("functional patch control accounting gate failed")
    replay = _pc_decode(aligned["payload"], specs)
    for name in replay["deltas"]:
        left, right = replay["factors"][name]
        if not torch.allclose((-left) @ right, -replay["deltas"][name]):
            raise RuntimeError("functional patch reverse gate failed")
    for invalid in (aligned["payload"][:-1], aligned["payload"] + b"\0",
                    bytes((255,))):
        try:
            _pc_decode(invalid, specs)
        except ValueError:
            pass
        else:
            raise RuntimeError("functional patch malformed payload was accepted")
    best = {
        100: {"bits": 100, "source_ratio": 0.8, "order": (0,), "audit": 10},
        200: {"bits": 200, "source_ratio": 0.7, "order": (1,), "audit": 20},
    }
    first = [(point["bits"], point["source_ratio"]) for point in _pc_frontier(best)]
    for value in best.values():
        value["audit"] *= -1000
    second = [(point["bits"], point["source_ratio"]) for point in _pc_frontier(best)]
    if first != second:
        raise RuntimeError("functional patch source selection read audit values")
    points = [{"bits": 0, "ratio": 1.0}, {"bits": 10, "ratio": 0.5}]
    expected = 1 - 0.5 * math.exp(-1)
    if abs(_pc_expectation(points, 10, "ratio") - expected) > 1e-12:
        raise RuntimeError("functional patch outage integral gate failed")
    rows = torch.arange(23 * 9).reshape(23, 9)
    if not torch.equal(_pc_null_targets(rows).roll(PC_NULL_ROLL, 0), rows):
        raise RuntimeError("functional patch null marginal gate failed")
    return {"byte_roundtrip": True, "headers": len(PC_RANKS) * len(PC_QBITS),
            "codec_numeric_error": replay_error,
            "source_selection_invariant": True, "row_marginal_preserved": True,
            "outage_integral": expected, "stop_bits": PC_STOP_BITS}


def _pc_summary_path(ckpt):
    return os.path.join(_fr_run_dir(ckpt), PC_SUMMARY_FILENAME)


def _pc_summary_identity(ckpt):
    return {"version": PC_ARTIFACT_VERSION,
            "model": _file_id(_fr_model_path(ckpt)),
            "receiver": _file_id(PC_RECEIVER_PATH),
            "train": _file_id(paths.TRAIN_FILE),
            "runtime": _rct_runtime(), "config_hash": _pc_config_hash()}


def _pc_load_summary(ckpt):
    path = _pc_summary_path(ckpt)
    if not os.path.exists(path):
        return None
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    identity = _pc_summary_identity(ckpt)
    if any(artifact.get(key) != value for key, value in identity.items()):
        return None
    summary = artifact.get("summary")
    required = ("patch_outage_distortion", "patch_seed_delta", "patch_fold_delta",
                "patch_null_margin", "patch_tail_ratio",
                "patch_codec_replay_error", "patch_packet_bits", "cells")
    if not isinstance(summary, dict) or any(key not in summary for key in required):
        return None
    scalars = [summary[key] for key in required if key != "cells"]
    if (not all(isinstance(value, (int, float)) and math.isfinite(value)
                for value in scalars)
            or not isinstance(summary["cells"], list)
            or len(summary["cells"]) != len(PC_PATCH_SEEDS) * 2
            or len(summary.get("base_ratios", ())) != 2):
        return None
    return summary


def _pc_model_summary(ckpt, load_only=False):
    cached = _pc_load_summary(ckpt)
    if cached is not None:
        return cached
    if load_only:
        raise RuntimeError(f"missing complete functional patch summary: {_pc_summary_path(ckpt)}")
    a, b, receiver_rows = _pc_rows()
    train_tokens = _pc_train_tokens()
    if train_tokens != (len(a) + len(b) + len(receiver_rows)) * (PC_LEN + 1):
        raise RuntimeError("functional patch TRAIN horizon accounting failed")
    receiver = _pc_attach(_pc_receiver(ckpt), 0)
    if len(_pc_linears(receiver)) != 27:
        raise RuntimeError(f"expected 27 receiver linear matrices, got "
                           f"{len(_pc_linears(receiver))}")
    teacher = torch.compile(load_model(ckpt), dynamic=False)
    folds = (a, b)
    baselines = []
    for fold in range(2):
        source, audit = folds[fold], folds[1 - fold]
        calibration = source[PC_FIT_ROWS:]
        source_base = _pc_distortions(
            teacher, receiver, calibration, calibration, [None])[0]
        audit_base = _pc_distortions(teacher, receiver, audit, audit, [None])[0]
        audit_balance = _pc_distortions(
            teacher, receiver, audit[PC_FIT_ROWS:], audit[PC_FIT_ROWS:], [None])[0]
        null_base = _pc_distortions(
            teacher, receiver, calibration, _pc_null_targets(calibration), [None])[0]
        if min(source_base["context"], audit_base["context"], audit_balance["context"],
               null_base["context"]) < RCT_R0_MIN:
            raise RuntimeError("degenerate functional patch base contextual KL")
        ratio = source_base["context"] / audit_balance["context"]
        if not PC_BASE_RATIO_MIN <= ratio <= PC_BASE_RATIO_MAX:
            raise RuntimeError(f"functional patch base balance failed: {ratio:g}")
        baselines.append({"source": source_base, "audit": audit_base,
                          "audit_balance": audit_balance,
                          "null_source": null_base, "ratio": ratio})

    cells = []
    for seed in PC_PATCH_SEEDS:
        for fold in range(2):
            source, audit = folds[fold], folds[1 - fold]
            base = baselines[fold]
            aligned = _pc_path(
                ckpt, teacher, source, audit, base["source"]["context"],
                base["audit"]["context"], base["source"]["context"],
                train_tokens, seed, fold, "aligned")
            null = _pc_path(
                ckpt, teacher, source, audit, base["null_source"]["context"],
                base["audit"]["context"], base["source"]["context"],
                train_tokens, seed, fold, "null")
            cells.append({"seed": seed, "fold": fold,
                          "aligned": aligned, "null": null})
    del teacher, receiver
    torch.cuda.empty_cache()

    def mean(values):
        return sum(values) / len(values)

    primary = mean([cell["aligned"]["score"] for cell in cells])
    seed_values = [mean([cell["aligned"]["score"] for cell in cells
                         if cell["seed"] == seed]) for seed in PC_PATCH_SEEDS]
    fold_values = [mean([cell["aligned"]["score"] for cell in cells
                         if cell["fold"] == fold]) for fold in range(2)]
    null_score = mean([cell["null"]["score"] for cell in cells])
    reverse_score = mean([cell["aligned"]["reverse_score"] for cell in cells])
    orientation_score = mean(
        [cell["aligned"]["orientation_score"] for cell in cells])
    selected = [cell[mode] for cell in cells for mode in ("aligned", "null")]
    summary = {
        "patch_outage_distortion": primary,
        "patch_seed_delta": seed_values[0] - seed_values[1],
        "patch_fold_delta": fold_values[0] - fold_values[1],
        "patch_null_margin": null_score - primary,
        "patch_tail_ratio": mean([cell["aligned"]["tail"] for cell in cells]),
        "patch_codec_replay_error": max(item["replay_kl"] for item in selected),
        "patch_packet_bits": mean(
            [cell["aligned"]["expected_bits"] for cell in cells]),
        "null_score": null_score, "reverse_score": reverse_score,
        "orientation_score": orientation_score,
        "reverse_gain": 1 - reverse_score,
        "orientation_gain": 1 - orientation_score,
        "min_nonzero_mass": min(cell["aligned"]["nonzero_mass"] for cell in cells),
        "codec_numeric_error": max(item["numeric_error"] for item in selected),
        "base_ratios": [item["ratio"] for item in baselines],
        "train_prediction_tokens": train_tokens,
        "tail_bits": mean([cell["aligned"]["tail_bits"] for cell in cells]),
        "cells": cells,
    }
    scalar = [value for key, value in summary.items()
              if key not in ("base_ratios", "cells")]
    if not all(math.isfinite(value) for value in scalar):
        raise RuntimeError(f"non-finite functional patch summary: {summary}")
    path = _pc_summary_path(ckpt)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save({**_pc_summary_identity(ckpt), "summary": summary}, tmp)
    os.replace(tmp, path)
    return summary


def _pc_protocol():
    failed = PC_PROTOCOL_PATH + ".failed"
    if not os.path.exists(PC_PROTOCOL_PATH):
        raise RuntimeError(
            "missing patch protocol; run python measures.py --build-patch-protocol")
    if (os.path.exists(failed)
            and os.path.getmtime(failed) >= os.path.getmtime(PC_PROTOCOL_PATH)):
        raise RuntimeError(f"newer failed functional patch calibration {failed}")
    artifact = torch.load(PC_PROTOCOL_PATH, map_location="cpu", weights_only=False)
    expected = {
        "version": PC_ARTIFACT_VERSION, "config": _pc_config(),
        "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
        "receiver_id": _file_id(PC_RECEIVER_PATH),
        "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
        "train_prediction_tokens": _pc_train_tokens(),
    }
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise RuntimeError("functional patch protocol identity mismatch")
    unit = artifact.get("unit_gates", {})
    if (unit.get("byte_roundtrip") is not True
            or unit.get("headers") != len(PC_RANKS) * len(PC_QBITS)
            or unit.get("codec_numeric_error", math.inf) > PC_CODEC_NUMERIC_MAX
            or unit.get("source_selection_invariant") is not True
            or unit.get("row_marginal_preserved") is not True
            or unit.get("stop_bits") != PC_STOP_BITS):
        raise RuntimeError("functional patch protocol unit gates failed")
    return artifact


def build_patch_protocol(worker=0, workers=1, finalize=False):
    if not 0 <= worker < workers:
        raise RuntimeError("require 0 <= patch worker < patch workers")
    if not os.path.exists(PC_RECEIVER_PATH):
        raise RuntimeError("build the public patch receiver first")
    if not finalize:
        for index, path in enumerate(RCT_ANCHORS):
            if index % workers != worker:
                continue
            ckpt = _fr_anchor_ckpt(path)
            summary = _pc_model_summary(ckpt)
            print(f"patch anchor ready {path} "
                  f"score={summary['patch_outage_distortion']:.6g}", flush=True)
            del ckpt
        if workers > 1:
            print(f"saved patch anchor shard {worker}/{workers}", flush=True)
            return
    train_tokens = _pc_train_tokens()
    base = {
        "version": PC_ARTIFACT_VERSION, "config": _pc_config(),
        "runtime": _rct_runtime(), "train_id": _file_id(paths.TRAIN_FILE),
        "receiver_id": _file_id(PC_RECEIVER_PATH),
        "anchor_ids": tuple(_file_id(path) for path in RCT_ANCHORS),
        "train_prediction_tokens": train_tokens, "unit_gates": _pc_unit_gates(),
    }
    diagnostics = []
    os.makedirs(os.path.dirname(PC_PROTOCOL_PATH), exist_ok=True)
    try:
        for path in RCT_ANCHORS:
            ckpt = _fr_anchor_ckpt(path)
            summary = _pc_model_summary(ckpt, load_only=True)
            if summary["patch_null_margin"] < PC_NULL_MARGIN_MIN:
                raise RuntimeError(f"patch null margin failed on {path}: {summary}")
            if not all(PC_BASE_RATIO_MIN <= ratio <= PC_BASE_RATIO_MAX
                       for ratio in summary["base_ratios"]):
                raise RuntimeError(f"patch base balance failed on {path}: {summary}")
            if abs(summary["patch_seed_delta"]) > PC_SEED_DELTA_MAX:
                raise RuntimeError(f"patch seed gate failed on {path}: {summary}")
            if abs(summary["patch_fold_delta"]) > PC_FOLD_DELTA_MAX:
                raise RuntimeError(f"patch fold gate failed on {path}: {summary}")
            # Negative gain means the control is worse than zero and is allowed.
            if summary["reverse_gain"] > PC_CONTROL_GAIN_MAX:
                raise RuntimeError(f"patch reverse control failed on {path}: {summary}")
            if summary["orientation_gain"] > PC_CONTROL_GAIN_MAX:
                raise RuntimeError(f"patch orientation control failed on {path}: {summary}")
            if summary["patch_codec_replay_error"] > PC_CODEC_ERROR_MAX:
                raise RuntimeError(f"patch codec replay failed on {path}: {summary}")
            if summary["codec_numeric_error"] > PC_CODEC_NUMERIC_MAX:
                raise RuntimeError(f"patch codec execution failed on {path}: {summary}")
            if summary["min_nonzero_mass"] < PC_NONZERO_MASS_MIN:
                raise RuntimeError(f"patch outage mass failed on {path}: {summary}")
            diagnostics.append({"anchor": path, "summary": summary})
            del ckpt
    except Exception as exc:
        torch.save({**base, "diagnostics": diagnostics, "error": repr(exc)},
                   PC_PROTOCOL_PATH + ".failed")
        raise
    artifact = {**base, "diagnostics": diagnostics}
    tmp = f"{PC_PROTOCOL_PATH}.tmp.{os.getpid()}"
    torch.save(artifact, tmp)
    os.replace(tmp, PC_PROTOCOL_PATH)
    print(f"saved {PC_PROTOCOL_PATH}", flush=True)


def _patch_stats(ckpt):
    key = id(ckpt)
    if key in _PC_CACHE:
        return _PC_CACHE[key]
    _pc_protocol()
    summary = _pc_model_summary(ckpt)
    names = ("patch_outage_distortion", "patch_seed_delta", "patch_fold_delta",
             "patch_null_margin", "patch_tail_ratio", "patch_codec_replay_error",
             "patch_packet_bits")
    stats = {name: summary[name] for name in names}
    if summary["patch_codec_replay_error"] > PC_CODEC_ERROR_MAX:
        raise RuntimeError(f"functional patch codec replay failed: {summary}")
    if summary["codec_numeric_error"] > PC_CODEC_NUMERIC_MAX:
        raise RuntimeError(f"functional patch codec execution failed: {summary}")
    if not all(math.isfinite(value) for value in stats.values()):
        raise RuntimeError(f"non-finite functional patch measures: {stats}")
    print(f"functional patch summary={summary} stats={stats}", flush=True)
    _PC_CACHE[key] = stats
    return stats


def patch_outage_distortion(ckpt):
    """Higher-worse audit distortion under an exponential executable-patch link."""
    return _patch_stats(ckpt)["patch_outage_distortion"]


def patch_seed_delta(ckpt):
    return _patch_stats(ckpt)["patch_seed_delta"]


def patch_fold_delta(ckpt):
    return _patch_stats(ckpt)["patch_fold_delta"]


def patch_null_margin(ckpt):
    return _patch_stats(ckpt)["patch_null_margin"]


def patch_tail_ratio(ckpt):
    return _patch_stats(ckpt)["patch_tail_ratio"]


def patch_codec_replay_error(ckpt):
    return _patch_stats(ckpt)["patch_codec_replay_error"]


def patch_packet_bits(ckpt):
    """Expected selected byte-payload bits plus the separate three-bit epoch stop."""
    return _patch_stats(ckpt)["patch_packet_bits"]


@torch.inference_mode()
def causal_codec(ckpt):
    """Causal distortion from a real <=256-bit/token midpoint PCA codec.

    A TRAIN-fitted rank-63 PCA code sends four-bit latent coefficients plus an FP16
    decoder, amortized over the full TRAIN corpus. The score is downstream KL, so high
    is worse. This measures one fixed codec, not the optimal causal representation.
    """
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = load_model(ckpt)
    # Same relative site, short-window type, and no value embedding in both zoo sizes.
    block = model.transformer.h[model.config.n_layer // 2]
    loader = train_batches(batch_size=1, seed=1729)
    fit = [next(loader)[0].cpu() for _ in range(64)]
    audit = [next(loader)[0].cpu() for _ in range(64)]

    d = model.config.n_embd
    budget = 256.0
    rank = max(k for k in range(1, d + 1)
               if 4 * k + 16 * (d * k + d + k) / loader.total_tokens <= budget)

    acts = []
    handle = block.register_forward_hook(
        lambda _module, _inputs, output: acts.append(output.detach().cpu().half()))
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for x in fit:
                model(x.cuda())
    finally:
        handle.remove()

    activation = torch.cat(acts).reshape(-1, d).cuda().float()
    mean = activation.mean(0)
    activation.sub_(mean)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    _, _, basis = torch.pca_lowrank(activation, q=rank, center=False, niter=4)
    latent = activation @ basis
    step = latent.abs().quantile(0.995, dim=0).clamp_min(1e-6) / 7
    mean, basis, step = mean.half(), basis.half(), step.half()
    del acts, activation, latent

    def codec_hook(_module, _inputs, output):
        z = (output.float() - mean.float()) @ basis.float()
        z = (z / step.float()).round().clamp(-7, 7) * step.float()
        return (mean.float() + z @ basis.float().T).to(output.dtype)

    codec_kl = 0.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, x in enumerate(audit):
            x = x.cuda()
            qlog = F.log_softmax(model(x), dim=-1)

            if i == 0:
                handle = block.register_forward_hook(
                    lambda _module, _inputs, output: output)
                try:
                    identity = F.log_softmax(model(x), dim=-1)
                finally:
                    handle.remove()
                identity_kl = F.kl_div(identity, qlog, log_target=True,
                                       reduction="none").sum(-1).mean().item()
                if abs(identity_kl) > 1e-6:
                    raise RuntimeError(f"identity-hook KL is not zero: {identity_kl:g}")

            handle = block.register_forward_hook(codec_hook)
            try:
                plog = F.log_softmax(model(x), dim=-1)
            finally:
                handle.remove()
            codec_kl += F.kl_div(plog, qlog, log_target=True, reduction="none").sum(-1).mean().item()

    codec_kl /= len(audit)
    if not math.isfinite(codec_kl) or codec_kl < 0:
        raise RuntimeError(f"invalid codec KL: {codec_kl:g}")

    del model, mean, basis, step
    torch.cuda.empty_cache()
    return float(codec_kl)


def _semantic_reference_path(name):
    return os.path.join("anchors", f"semantic_reference_{name}.pt")


def _semantic_edit_path(name):
    return os.path.join("anchors", f"semantic_edits_{name}.pt")


def _file_id(path):
    stat = os.stat(path)
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _semantic_selection(rows):
    """Fixed, disjoint reference-fit / adapter-fit / audit TRAIN contexts."""
    g = torch.Generator().manual_seed(8675309)
    order = torch.randperm(len(rows), generator=g)
    ref_rows = order[:SEM_REF_ROWS]
    i = SEM_REF_ROWS
    fit_pool = order[i:i + SEM_FIT_POOL_ROWS]
    i += SEM_FIT_POOL_ROWS
    audit_pool = order[i:i + SEM_AUDIT_POOL_ROWS]

    fit_tokens = rows[fit_pool, :-1].reshape(-1)
    audit_tokens = rows[audit_pool, :-1].reshape(-1)
    fit_count = torch.bincount(fit_tokens, minlength=50257)
    audit_count = torch.bincount(audit_tokens, minlength=50257)
    eligible = (fit_count >= SEM_FIT_PER_TOKEN) & (audit_count >= SEM_AUDIT_PER_TOKEN)
    counts = fit_count.clone()
    counts[~eligible] = -1
    token_set = torch.argsort(counts, descending=True, stable=True)[:SEM_TOKEN_TYPES]
    if (counts[token_set] < 0).any():
        raise RuntimeError("not enough frequent TRAIN tokens for semantic interface split")

    fit_rows, fit_pos, fit_tok = [], [], []
    audit_rows, audit_pos, audit_tok = [], [], []
    used_audit_rows = set()
    for token in token_set.tolist():
        fg = torch.Generator().manual_seed(1000003 + token)
        ag = torch.Generator().manual_seed(2000003 + token)
        fi = (fit_tokens == token).nonzero().flatten()
        ai = (audit_tokens == token).nonzero().flatten()
        fi = fi[torch.randperm(len(fi), generator=fg)[:SEM_FIT_PER_TOKEN]]
        ai = ai[torch.randperm(len(ai), generator=ag)]
        chosen = []
        for candidate in ai.tolist():
            row = int(audit_pool[candidate // SEM_LEN])
            if row not in used_audit_rows:
                used_audit_rows.add(row)
                chosen.append(candidate)
                if len(chosen) == SEM_AUDIT_PER_TOKEN:
                    break
        if len(chosen) != SEM_AUDIT_PER_TOKEN:
            raise RuntimeError(f"not enough row-disjoint audit occurrences for token {token}")
        ai = torch.tensor(chosen)
        fit_rows.append(fit_pool[fi // SEM_LEN])
        fit_pos.append(fi % SEM_LEN)
        fit_tok.append(torch.full((len(fi),), token))
        audit_rows.append(audit_pool[ai // SEM_LEN])
        audit_pos.append(ai % SEM_LEN)
        audit_tok.append(torch.full((len(ai),), token))

    return {
        "ref_rows": ref_rows,
        "fit_rows": torch.cat(fit_rows), "fit_pos": torch.cat(fit_pos),
        "fit_tok": torch.cat(fit_tok),
        "audit_rows": torch.cat(audit_rows), "audit_pos": torch.cat(audit_pos),
        "audit_tok": torch.cat(audit_tok),
        "token_set": token_set,
    }


def _edit_position_counts(rows, pool, token_set):
    lookup = torch.full((50257,), -1, dtype=torch.long)
    lookup[token_set] = torch.arange(len(token_set))
    counts = torch.zeros(len(token_set) * SEM_LEN, dtype=torch.long)
    positions = torch.arange(SEM_LEN)[None]
    for start in range(0, len(pool), 4096):
        tokens = rows[pool[start:start + 4096], :-1]
        local = lookup[tokens]
        valid = local >= 0
        code = local[valid] * SEM_LEN + positions.expand_as(local)[valid]
        counts += torch.bincount(code, minlength=len(counts))
    return counts.view(len(token_set), SEM_LEN)


def _edit_occurrences(rows, pool, token, position, count, seed, used=None):
    candidates = (rows[pool, position] == token).nonzero().flatten()
    order = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))
    answer = []
    for index in candidates[order].tolist():
        row = int(pool[index])
        if used is None or row not in used:
            answer.append(row)
            if len(answer) == count:
                return answer
    return None


def _edit_selection(rows, token_set):
    """Exact token-position fit/audit groups, disjoint from Day 2."""
    if (EDIT_TRAIN_PER_TOKEN + EDIT_CAL_PER_TOKEN != EDIT_FIT_PER_TOKEN
            or 2 * EDIT_CAL_PAIRS_PER_TOKEN != EDIT_CAL_PER_TOKEN):
        raise RuntimeError("invalid causal edit fit/calibration split")
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(8675309))
    start = SEM_REF_ROWS + SEM_FIT_POOL_ROWS + SEM_AUDIT_POOL_ROWS
    fit_pool = order[start:start + EDIT_FIT_POOL_ROWS]
    start += EDIT_FIT_POOL_ROWS
    audit_pool = order[start:start + EDIT_AUDIT_POOL_ROWS]
    if min(len(fit_pool), len(audit_pool)) == 0:
        raise RuntimeError("not enough TRAIN rows for causal edit splits")

    fit_count = _edit_position_counts(rows, fit_pool, token_set)
    audit_count = _edit_position_counts(rows, audit_pool, token_set)
    need_pair = 2 * EDIT_PAIRS_PER_TOKEN
    fit_rows, fit_pos, fit_tok = [], [], []
    cal_rows, cal_pos, cal_tok = [], [], []
    audit_rows, audit_pos, audit_tok, audit_half = [], [], [], []
    used_fit = set()
    used_audit = set()

    for token_index, token in enumerate(token_set.tolist()):
        viability = torch.minimum(fit_count[token_index] // EDIT_POSITION_FIT_MIN,
                                  audit_count[token_index] // need_pair)
        chosen = None
        for position in torch.argsort(viability, descending=True, stable=True).tolist():
            if viability[position] < 1:
                break
            fit = _edit_occurrences(rows, fit_pool, token, position,
                                    EDIT_FIT_PER_TOKEN, 3000003 + token + position)
            audit = _edit_occurrences(rows, audit_pool, token, position, need_pair,
                                      5000003 + token + position, used_audit)
            if fit is not None and audit is not None:
                chosen = position, fit, audit
                break
        if chosen is None:
            raise RuntimeError(f"no exact-position edit split for token {token}")
        position, _fit_probe, audit = chosen
        fit = _edit_occurrences(rows, fit_pool, token, position,
                                EDIT_FIT_PER_TOKEN, 3000003 + token + position,
                                used_fit)
        if fit is None:
            raise RuntimeError(f"cannot make edit fit rows globally unique for token {token}")
        used_fit.update(fit)
        used_audit.update(audit)
        fit_rows += fit[:EDIT_TRAIN_PER_TOKEN]
        fit_pos += [position] * EDIT_TRAIN_PER_TOKEN
        fit_tok += [token] * EDIT_TRAIN_PER_TOKEN
        cal_rows += fit[EDIT_TRAIN_PER_TOKEN:]
        cal_pos += [position] * EDIT_CAL_PER_TOKEN
        cal_tok += [token] * EDIT_CAL_PER_TOKEN
        audit_rows += audit
        audit_pos += [position] * len(audit)
        audit_tok += [token] * len(audit)
        audit_half += [pair // (EDIT_PAIRS_PER_TOKEN // 2)
                       for pair in range(EDIT_PAIRS_PER_TOKEN) for _ in range(2)]

    selection = {
        "fit_rows": torch.tensor(fit_rows), "fit_pos": torch.tensor(fit_pos),
        "fit_tok": torch.tensor(fit_tok),
        "cal_rows": torch.tensor(cal_rows), "cal_pos": torch.tensor(cal_pos),
        "cal_tok": torch.tensor(cal_tok),
        "audit_rows": torch.tensor(audit_rows), "audit_pos": torch.tensor(audit_pos),
        "audit_tok": torch.tensor(audit_tok), "audit_half": torch.tensor(audit_half),
    }
    selection["cal_perm"] = torch.arange(len(cal_rows)) ^ 1
    selection["audit_perm"] = torch.arange(len(audit_rows)) ^ 1
    perm = selection["cal_perm"]
    if not torch.equal(selection["cal_tok"], selection["cal_tok"][perm]):
        raise RuntimeError("calibration pair changed token")
    if not torch.equal(selection["cal_pos"], selection["cal_pos"][perm]):
        raise RuntimeError("calibration pair changed position")
    perm = selection["audit_perm"]
    if not torch.equal(selection["audit_tok"], selection["audit_tok"][perm]):
        raise RuntimeError("edit pair changed token")
    if not torch.equal(selection["audit_pos"], selection["audit_pos"][perm]):
        raise RuntimeError("edit pair changed position")
    return selection


@torch.inference_mode()
def _semantic_activations(ckpt, seqs, batch=4, readout=False, half=True):
    model = load_model(ckpt)
    model.set_seq_len(SEM_LEN)
    out = []

    def save(value):
        out.append(value.detach().cpu().half() if half else value.detach().float().cpu())

    if readout:
        handle = model.lm_head.register_forward_pre_hook(
            lambda _module, inputs: save(inputs[0]))
    else:
        block = model.transformer.h[model.config.n_layer // 2]
        handle = block.register_forward_hook(
            lambda _module, _inputs, value: save(value))
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(seqs), batch):
                model(seqs[i:i + batch, :-1].cuda())
    finally:
        handle.remove()
    del model
    torch.cuda.empty_cache()
    return torch.cat(out)


def _semantic_points(ckpt, rows, point_rows, point_pos, readout=False, half=True,
                     batch=4):
    unique, inverse = torch.unique(point_rows, sorted=True, return_inverse=True)
    activation = _semantic_activations(
        ckpt, rows[unique], batch=batch, readout=readout, half=half)
    points = activation[inverse, point_pos].contiguous()
    del activation
    return points


def _semantic_topk(value, k=SEM_TOPK):
    value = F.relu(value)
    v, i = value.topk(k, dim=-1)
    return torch.zeros_like(value).scatter(-1, i, v)


def _semantic_code(x, encoder, bias):
    return _semantic_topk(x @ encoder + bias)


def _train_semantic_crosscoder(x16, x20, seed):
    """Two-model universal SAE; all tensors returned on CPU."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    x16 = x16.reshape(-1, x16.size(-1))
    x20 = x20.reshape(-1, x20.size(-1))
    mean16, mean20 = x16.float().mean(0), x20.float().mean(0)
    scale16 = (x16.float() - mean16).square().mean().sqrt().clamp_min(1e-6)
    scale20 = (x20.float() - mean20).square().mean().sqrt().clamp_min(1e-6)
    mean16g, mean20g = mean16.cuda(), mean20.cuda()
    scale16g, scale20g = scale16.cuda(), scale20.cuda()
    d16, d20 = x16.size(1), x20.size(1)

    e16 = torch.randn(d16, SEM_WIDTH, device="cuda") * (2 / d16) ** 0.5
    e20 = torch.randn(d20, SEM_WIDTH, device="cuda") * (2 / d20) ** 0.5
    d16w = F.normalize(e16.T.clone(), dim=1)
    d20w = F.normalize(e20.T.clone(), dim=1)
    b16 = torch.zeros(SEM_WIDTH, device="cuda")
    b20 = torch.zeros(SEM_WIDTH, device="cuda")
    params = [e16, e20, d16w, d20w, b16, b20]
    for p in params:
        p.requires_grad_()
    optimizer = torch.optim.Adam(params, lr=1e-3)
    g = torch.Generator().manual_seed(seed + 1)

    for step in range(SEM_REF_STEPS):
        ids = torch.randint(len(x16), (SEM_REF_BATCH,), generator=g)
        a = (x16[ids].cuda().float() - mean16g) / scale16g
        b = (x20[ids].cuda().float() - mean20g) / scale20g
        z16 = _semantic_code(a, e16, b16)
        z20 = _semantic_code(b, e20, b20)
        loss = ((z16 @ d16w - a).square().mean()
                + (z20 @ d16w - a).square().mean()
                + (z16 @ d20w - b).square().mean()
                + (z20 @ d20w - b).square().mean()) / 4
        agreement = (z16 - z20).square().sum() / (
            z16.square().sum() + z20.square().sum() + 1e-8)
        loss = loss + 0.1 * agreement
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            norm = (d16w.square().sum(1) + d20w.square().sum(1)).sqrt().clamp_min(1e-6)
            d16w.div_(norm[:, None])
            d20w.div_(norm[:, None])
        if step % 250 == 0 or step + 1 == SEM_REF_STEPS:
            print(f"reference step {step + 1}/{SEM_REF_STEPS} loss={loss.item():.5f}",
                  flush=True)

    state = {
        "mean16": mean16.half(), "mean20": mean20.half(),
        "scale16": scale16.half(), "scale20": scale20.half(),
        "e16": e16.detach().cpu().half(), "e20": e20.detach().cpu().half(),
        "d16": d16w.detach().cpu().half(), "d20": d20w.detach().cpu().half(),
        "b16": b16.detach().cpu().half(), "b20": b20.detach().cpu().half(),
    }
    del optimizer, params, e16, e20, d16w, d20w, b16, b20
    torch.cuda.empty_cache()
    return state


@torch.inference_mode()
def _semantic_interface(state, h16, h20):
    a = (h16.cuda().float() - state["mean16"].cuda().float()) / state["scale16"].cuda().float()
    b = (h20.cuda().float() - state["mean20"].cuda().float()) / state["scale20"].cuda().float()
    e16, e20 = state["e16"].cuda().float(), state["e20"].cuda().float()
    z16 = _semantic_code(a, e16, state["b16"].cuda().float())
    z20 = _semantic_code(b, e20, state["b20"].cuda().float())
    d16, d20 = state["d16"].cuda().float(), state["d20"].cuda().float()
    y16a = (z16 @ d16) * state["scale16"].cuda().float() + state["mean16"].cuda().float()
    y16b = (z20 @ d16) * state["scale16"].cuda().float() + state["mean16"].cuda().float()
    y20a = (z16 @ d20) * state["scale20"].cuda().float() + state["mean20"].cuda().float()
    y20b = (z20 @ d20) * state["scale20"].cuda().float() + state["mean20"].cuda().float()
    shared = torch.cat(((y16a + y16b) / 2, (y20a + y20b) / 2), dim=-1)
    from16 = torch.cat((y16a, y20a), dim=-1)
    from20 = torch.cat((y16b, y20b), dim=-1)
    return shared.cpu().half(), from16.cpu().half(), from20.cpu().half()


def _token_mean(fit, fit_token, audit_token):
    means = {int(t): fit[fit_token == t].float().mean(0)
             for t in torch.unique(fit_token)}
    return torch.stack([means[int(t)] for t in audit_token]).half()


@torch.inference_mode()
def _patched_logps(ckpt, rows, point_rows, point_pos, replacement=None,
                    identity=False, batch=8):
    """Patch selected midpoint positions and return log-probs in point order."""
    unique, inverse = torch.unique(point_rows, sorted=True, return_inverse=True)
    model = load_model(ckpt)
    model.set_seq_len(SEM_LEN)
    block = model.transformer.h[model.config.n_layer // 2]
    answer = torch.empty(len(point_rows), model.config.vocab_size, dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(unique), batch):
            stop = min(start + batch, len(unique))
            mask = (inverse >= start) & (inverse < stop)
            ids = mask.nonzero().flatten()
            local_row = (inverse[ids] - start).cuda()
            local_pos = point_pos[ids].cuda()

            def hook(_module, _inputs, value):
                if identity:
                    return value
                patched = value.clone()
                patched[local_row, local_pos] = replacement[ids].cuda().to(value.dtype)
                return patched

            handle = None
            if replacement is not None or identity:
                handle = block.register_forward_hook(hook)
            try:
                logits = model(rows[unique[start:stop], :-1].cuda())
            finally:
                if handle is not None:
                    handle.remove()
            answer[ids] = F.log_softmax(logits[local_row, local_pos].float(), dim=-1).cpu()

    del model
    torch.cuda.empty_cache()
    return answer


def _point_kl(log_target, log_pred):
    target = F.log_softmax(log_target.float(), dim=-1)
    pred = F.log_softmax(log_pred.float(), dim=-1)
    value = (target.exp() * (target - pred)).sum(-1)
    if not torch.isfinite(value).all() or value.min().item() < -1e-6:
        raise RuntimeError("invalid pointwise KL")
    return value.clamp_min(0)


def _mean_kl(log_target, log_pred):
    return _point_kl(log_target, log_pred).mean().item()


def _reference_gates(ckpt, rows, selection, target, from16, from20, dense, offset):
    point_rows = selection["audit_rows"]
    point_pos = selection["audit_pos"]
    point_tok = selection["audit_tok"]
    width = ckpt["config"]["n_embd"]
    target = target[:, offset:offset + width]
    from16 = from16[:, offset:offset + width]
    from20 = from20[:, offset:offset + width]
    dense = dense[:, offset:offset + width]
    target0 = _token_mean(selection["interface_fit"], selection["fit_tok"], point_tok)
    target0 = target0[:, offset:offset + width]
    dense0 = _token_mean(selection["dense_fit"], selection["fit_tok"], point_tok)
    dense0 = dense0[:, offset:offset + width]

    clean = _patched_logps(ckpt, rows, point_rows, point_pos)
    identity = _patched_logps(ckpt, rows, point_rows, point_pos, identity=True)
    qstar = _patched_logps(ckpt, rows, point_rows, point_pos, target)
    qzero = _patched_logps(ckpt, rows, point_rows, point_pos, target0)
    q16 = _patched_logps(ckpt, rows, point_rows, point_pos, from16)
    q20 = _patched_logps(ckpt, rows, point_rows, point_pos, from20)
    perm = torch.arange(len(target))
    for token in torch.unique(point_tok):
        ids = (point_tok == token).nonzero().flatten()
        perm[ids] = ids.roll(1)
    qshuffle = _patched_logps(ckpt, rows, point_rows, point_pos, target[perm])
    qdense0 = _patched_logps(ckpt, rows, point_rows, point_pos, dense0)

    d0 = _mean_kl(clean, qzero)
    dstar = _mean_kl(clean, qstar)
    d16 = _mean_kl(clean, q16)
    d20 = _mean_kl(clean, q20)
    dshuffle = _mean_kl(clean, qshuffle)
    identity_kl = _mean_kl(clean, identity)
    gates = {
        "identity_kl": identity_kl,
        "clean_mean_gap": d0,
        "closure": 1 - dstar / max(d0, 1e-12),
        "closure_from16": 1 - d16 / max(d0, 1e-12),
        "closure_from20": 1 - d20 / max(d0, 1e-12),
        "aligned_over_shuffled": dshuffle / max(dstar, 1e-12),
        "sparse_denominator": _mean_kl(qstar, qzero),
        "dense_denominator": _mean_kl(clean, qdense0),
    }
    return gates, qstar, clean


def build_semantic_reference(name):
    """Build one frozen TRAIN-only cross-seed, cross-scale semantic interface."""
    if name not in SEM_REFS:
        raise ValueError(f"unknown semantic reference {name}")
    rows = load_all_seqs(paths.TRAIN_FILE, SEM_LEN)
    selection = _semantic_selection(rows)
    path16, path20 = SEM_REFS[name]
    ckpt16 = torch.load(path16, map_location="cpu", weights_only=False)
    ckpt20 = torch.load(path20, map_location="cpu", weights_only=False)

    print(f"capture reference {name} fit activations", flush=True)
    x16 = _semantic_activations(ckpt16, rows[selection["ref_rows"]])
    x20 = _semantic_activations(ckpt20, rows[selection["ref_rows"]])
    state = _train_semantic_crosscoder(x16, x20, seed=4100 + ord(name))
    del x16, x20

    print(f"capture reference {name} interface points", flush=True)
    h16_fit = _semantic_points(ckpt16, rows, selection["fit_rows"], selection["fit_pos"])
    h20_fit = _semantic_points(ckpt20, rows, selection["fit_rows"], selection["fit_pos"])
    h16_audit = _semantic_points(ckpt16, rows, selection["audit_rows"], selection["audit_pos"])
    h20_audit = _semantic_points(ckpt20, rows, selection["audit_rows"], selection["audit_pos"])
    interface_fit, _, _ = _semantic_interface(state, h16_fit, h20_fit)
    interface_audit, from16, from20 = _semantic_interface(state, h16_audit, h20_audit)
    dense_fit = torch.cat((h16_fit, h20_fit), dim=-1)
    dense_audit = torch.cat((h16_audit, h20_audit), dim=-1)
    selection["interface_fit"] = interface_fit
    selection["dense_fit"] = dense_fit

    print(f"audit reference {name} causal fidelity", flush=True)
    gates16, qstar16, qclean16 = _reference_gates(
        ckpt16, rows, selection, interface_audit, from16, from20, dense_audit, 0)
    gates20, qstar20, qclean20 = _reference_gates(
        ckpt20, rows, selection, interface_audit, from16, from20, dense_audit,
        ckpt16["config"]["n_embd"])
    gates = {"L16": gates16, "L20": gates20}
    print(f"reference {name} gates: {gates}", flush=True)

    failed = []
    for size, value in gates.items():
        if value["identity_kl"] > 1e-6:
            failed.append(f"{size} identity")
        if value["clean_mean_gap"] < 1e-4:
            failed.append(f"{size} clean/mean causal gap")
        if min(value["sparse_denominator"], value["dense_denominator"]) < 1e-4:
            failed.append(f"{size} interface denominator")
        if value["closure"] < 0.70:
            failed.append(f"{size} shared closure")
        if min(value["closure_from16"], value["closure_from20"]) < 0.50:
            failed.append(f"{size} one-anchor closure")
        if value["aligned_over_shuffled"] < 2.0:
            failed.append(f"{size} shuffled null")

    artifact = {
        "version": 2, "name": name, "anchors": SEM_REFS[name],
        "anchor_ids": tuple(_file_id(path) for path in SEM_REFS[name]),
        "train_id": _file_id(paths.TRAIN_FILE), "crosscoder": state,
        "config": {"len": SEM_LEN, "width": SEM_WIDTH, "topk": SEM_TOPK,
                   "steps": SEM_REF_STEPS, "batch": SEM_REF_BATCH},
        "selection": {k: v for k, v in selection.items()
                      if k not in ("interface_fit", "dense_fit")},
        "interface_fit": interface_fit, "interface_audit": interface_audit,
        "dense_fit": dense_fit, "dense_audit": dense_audit,
        "qstar": (qstar16, qstar20), "qclean": (qclean16, qclean20),
        "gates": gates,
    }
    out = _semantic_reference_path(name)
    if failed:
        torch.save(artifact, out + ".failed")
        raise RuntimeError(f"reference {name} failed frozen gates: {failed}")
    tmp = out + ".tmp"
    torch.save(artifact, tmp)
    os.replace(tmp, out)
    print(f"wrote {out}", flush=True)


@torch.inference_mode()
def _patched_logps_many(ckpt, rows, point_rows, point_pos, replacements, batch=8):
    unique, inverse = torch.unique(point_rows, sorted=True, return_inverse=True)
    model = load_model(ckpt)
    model.set_seq_len(SEM_LEN)
    block = model.transformer.h[model.config.n_layer // 2]
    answers = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for replacement in replacements:
            answer = torch.empty(len(point_rows), model.config.vocab_size, dtype=torch.float32)
            for start in range(0, len(unique), batch):
                stop = min(start + batch, len(unique))
                mask = (inverse >= start) & (inverse < stop)
                ids = mask.nonzero().flatten()
                local_row = (inverse[ids] - start).cuda()
                local_pos = point_pos[ids].cuda()

                def hook(_module, _inputs, value):
                    patched = value.clone()
                    patched[local_row, local_pos] = replacement[ids].cuda().to(value.dtype)
                    return patched

                handle = block.register_forward_hook(hook)
                try:
                    logits = model(rows[unique[start:stop], :-1].cuda())
                finally:
                    handle.remove()
                answer[ids] = F.log_softmax(
                    logits[local_row, local_pos].float(), dim=-1).cpu()
            answers.append(answer)
    del model
    torch.cuda.empty_cache()
    return answers


@torch.inference_mode()
def _additive_logps_many(ckpt, rows, point_rows, point_pos, additions, batch=8,
                         readout=False):
    """Add residual edits at row-disjoint points and return log-probs in point order."""
    unique, inverse = torch.unique(point_rows, sorted=True, return_inverse=True)
    model = load_model(ckpt)
    model.set_seq_len(SEM_LEN)
    block = model.transformer.h[model.config.n_layer // 2]
    answers = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for addition in additions:
            answer = torch.empty(len(point_rows), model.config.vocab_size, dtype=torch.float32)
            for start in range(0, len(unique), batch):
                stop = min(start + batch, len(unique))
                mask = (inverse >= start) & (inverse < stop)
                ids = mask.nonzero().flatten()
                local_row = (inverse[ids] - start).cuda()
                local_pos = point_pos[ids].cuda()

                def add(value):
                    patched = value.clone()
                    patched[local_row, local_pos] = (
                        patched[local_row, local_pos].float()
                        + addition[ids].cuda().float()).to(value.dtype)
                    return patched

                if readout:
                    handle = model.lm_head.register_forward_pre_hook(
                        lambda _module, inputs: (add(inputs[0]),))
                else:
                    handle = block.register_forward_hook(
                        lambda _module, _inputs, value: add(value))
                try:
                    logits = model(rows[unique[start:stop], :-1].cuda())
                finally:
                    handle.remove()
                answer[ids] = F.log_softmax(
                    logits[local_row, local_pos].float(), dim=-1).cpu()
            answers.append(answer)
    del model
    torch.cuda.empty_cache()
    return answers


def _edit_groups(token, position):
    return token.long() * SEM_LEN + position.long()


def _edit_center(value, groups):
    value = value.cuda().float()
    groups = groups.cuda()
    centered = torch.empty_like(value)
    for group in torch.unique(groups).tolist():
        mask = groups == group
        centered[mask] = value[mask] - value[mask].mean(0)
    return centered


def _edit_rrr_source(value, token, position):
    x = _edit_center(value, _edit_groups(token, position))
    scale = x.square().mean().sqrt().clamp_min(1e-4)
    x = x / scale
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    floor = s[0] * EDIT_SVD_FLOOR
    s = torch.where(s > floor, s, torch.zeros_like(s))
    return {"scale": scale.cpu(), "u": u.cpu(), "s": s.cpu(), "vh": vh.cpu()}


def _edit_config():
    return {
        "fit_pool_rows": EDIT_FIT_POOL_ROWS,
        "audit_pool_rows": EDIT_AUDIT_POOL_ROWS,
        "selection_seed": 8675309,
        "fit_occurrence_seed_base": 3000003,
        "audit_occurrence_seed_base": 5000003,
        "position_fit_min": EDIT_POSITION_FIT_MIN,
        "fit_per_token": EDIT_FIT_PER_TOKEN,
        "train_per_token": EDIT_TRAIN_PER_TOKEN,
        "cal_per_token": EDIT_CAL_PER_TOKEN,
        "cal_pairs_per_token": EDIT_CAL_PAIRS_PER_TOKEN,
        "pairs_per_token": EDIT_PAIRS_PER_TOKEN,
        "strength": EDIT_STRENGTH,
        "ranks": EDIT_RANKS,
        "budgets": EDIT_BUDGETS,
        "ridge_alphas": EDIT_RIDGE_ALPHAS,
        "ridge_lambda": "alpha_times_sum_s_squared_over_2304",
        "source_scale": "scalar_rms",
        "source_svd_floor": EDIT_SVD_FLOOR,
        "globally_unique_rows": True,
        "pairing": "adjacent_bidirectional_xor_1",
        "selection_metric": "calibration_pair_activation_mse",
        "budget_policy": "best_calibration_mse_at_or_below_budget",
    }


def _edit_cross_recovery(edited, clean):
    g0, g1 = edited[0] - clean[0], edited[1] - clean[1]
    cross0 = F.log_softmax(clean[0].float() + g1.float(), dim=-1)
    cross1 = F.log_softmax(clean[1].float() + g0.float(), dim=-1)
    den0 = _point_kl(edited[0], clean[0]).clamp_min(1e-6)
    den1 = _point_kl(edited[1], clean[1]).clamp_min(1e-6)
    recovery = ((1 - _point_kl(edited[0], cross0) / den0)
                + (1 - _point_kl(edited[1], cross1) / den1)) / 2
    return recovery.median().item(), (recovery > 0).float().mean().item()


@torch.inference_mode()
def build_semantic_edits(name):
    """Build TRAIN-only midpoint sources for final-readout semantic edits."""
    reference_path = _semantic_reference_path(name)
    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
    if reference.get("version") != 2 or reference.get("name") != name:
        raise RuntimeError(f"stale semantic reference {reference_path}")
    if reference.get("train_id") != _file_id(paths.TRAIN_FILE):
        raise RuntimeError(f"semantic reference {reference_path} used different TRAIN data")
    if reference.get("anchor_ids") != tuple(_file_id(path) for path in SEM_REFS[name]):
        raise RuntimeError(f"semantic reference {reference_path} used different anchors")
    rows = load_all_seqs(paths.TRAIN_FILE, SEM_LEN)
    selection = _edit_selection(rows, reference["selection"]["token_set"])
    fit_rows = set(selection["fit_rows"].tolist())
    cal_rows = set(selection["cal_rows"].tolist())
    audit_rows = set(selection["audit_rows"].tolist())
    cal_perm, perm = selection["cal_perm"], selection["audit_perm"]
    selection_gates = {
        "unique_fit_rows": len(fit_rows) == len(selection["fit_rows"]),
        "unique_cal_rows": len(cal_rows) == len(selection["cal_rows"]),
        "unique_audit_rows": len(audit_rows) == len(selection["audit_rows"]),
        "fit_cal_disjoint": fit_rows.isdisjoint(cal_rows),
        "fit_audit_disjoint": fit_rows.isdisjoint(audit_rows),
        "cal_audit_disjoint": cal_rows.isdisjoint(audit_rows),
        "cal_paired_involution": (
            torch.equal(cal_perm[cal_perm], torch.arange(len(cal_perm)))
            and (cal_perm != torch.arange(len(cal_perm))).all().item()),
        "audit_paired_involution": (
            torch.equal(perm[perm], torch.arange(len(perm)))
            and (perm != torch.arange(len(perm))).all().item()),
    }
    gates = {"selection": selection_gates}
    failed = []
    if not all(selection_gates.values()):
        failed.append("selection")
    ckpts = [torch.load(path, map_location="cpu", weights_only=False)
             for path in reference["anchors"]]

    values = {}
    for split in ("fit", "cal", "audit"):
        h16 = _semantic_points(ckpts[0], rows, selection[f"{split}_rows"],
                               selection[f"{split}_pos"])
        h20 = _semantic_points(ckpts[1], rows, selection[f"{split}_rows"],
                               selection[f"{split}_pos"])
        sparse, _, _ = _semantic_interface(reference["crosscoder"], h16, h20)
        values[split] = {"sparse": sparse, "dense": torch.cat((h16, h20), dim=-1)}
        del h16, h20

    source = {mode: _edit_rrr_source(values["fit"][mode], selection["fit_tok"],
                                     selection["fit_pos"])
              for mode in ("sparse", "dense")}
    cal_deltas = {mode: values["cal"][mode][cal_perm]
                  - values["cal"][mode] for mode in ("sparse", "dense")}
    deltas = {mode: values["audit"][mode][perm]
              - values["audit"][mode] for mode in ("sparse", "dense")}

    for mode in ("sparse", "dense"):
        tensors = (values["fit"][mode], values["cal"][mode],
                   values["audit"][mode], cal_deltas[mode], deltas[mode])
        finite = (all(torch.isfinite(value).all().item() for value in tensors)
                  and all(torch.isfinite(value).all().item()
                          for value in source[mode].values()))
        cal_antisymmetric = torch.equal(
            cal_deltas[mode][cal_perm], -cal_deltas[mode])
        antisymmetric = torch.equal(deltas[mode][perm], -deltas[mode])
        rank = int((source[mode]["s"] > 0).sum())
        delta_rms = deltas[mode].float().square().mean().sqrt().item()
        gates[mode] = {"finite": finite,
                       "cal_antisymmetric": cal_antisymmetric,
                       "audit_antisymmetric": antisymmetric,
                       "source_rank": rank,
                       "delta_rms": delta_rms}
        if (not finite or not cal_antisymmetric or not antisymmetric
                or rank < max(EDIT_RANKS)
                or not math.isfinite(delta_rms) or delta_rms < 1e-4):
            failed.append(f"{mode} representation")

    clean = [_patched_logps(ckpt, rows, selection["audit_rows"],
                            selection["audit_pos"]) for ckpt in ckpts]
    median, positive = _edit_cross_recovery([value[perm] for value in clean], clean)
    gates["clean_effect"] = {"cross_recovery": median,
                             "cross_positive": positive}
    if median < 0.5 or positive < 0.9:
        failed.append("clean donor effect")
    print(f"reference {name} representation gates: {gates}", flush=True)

    artifact = {
        "version": EDIT_ARTIFACT_VERSION, "name": name,
        "reference_id": _file_id(reference_path),
        "train_id": _file_id(paths.TRAIN_FILE), "anchors": reference["anchors"],
        "anchor_ids": reference["anchor_ids"], "selection": selection,
        "source": source, "delta_cal": cal_deltas,
        "delta_audit": deltas, "gates": gates, "config": _edit_config(),
    }
    out = _semantic_edit_path(name)
    if failed:
        torch.save(artifact, out + ".failed")
        raise RuntimeError(f"reference {name} failed causal edit gates: {failed}")
    tmp = out + ".tmp"
    torch.save(artifact, tmp)
    os.replace(tmp, out)
    print(f"wrote {out}", flush=True)


def _token_center(fit, audit, fit_token, audit_token):
    fit = fit.cuda().float()
    audit = audit.cuda().float()
    fit_token = fit_token.cuda()
    audit_token = audit_token.cuda()
    fit_center = torch.empty_like(fit)
    audit_center = torch.empty_like(audit)
    audit_mean = torch.empty_like(audit)
    for token in torch.unique(fit_token).tolist():
        mean = fit[fit_token == token].mean(0)
        fit_center[fit_token == token] = fit[fit_token == token] - mean
        audit_center[audit_token == token] = audit[audit_token == token] - mean
        audit_mean[audit_token == token] = mean
    return fit_center, audit_center, audit_mean


def _reduced_rank_source(xfit, xaudit, fit_token, audit_token):
    xfit, xaudit, _ = _token_center(xfit, xaudit, fit_token, audit_token)
    scale = xfit.square().mean(0).sqrt().clamp_min(1e-4)
    xfit, xaudit = xfit / scale, xaudit / scale
    u, s, vh = torch.linalg.svd(xfit, full_matrices=False)
    floor = s[0] * 1e-5
    inv_s = torch.where(s > floor, s.reciprocal(), torch.zeros_like(s))
    return xfit, xaudit, u, inv_s, vh


def _reduced_rank_predictions(source, yfit, yaudit, fit_token, audit_token):
    """Closed-form reduced-rank regression, returning audit interfaces by rank."""
    xfit, xaudit, u, inv_s, vh = source
    yfit, _yaudit_center, yaudit_mean = _token_center(
        yfit, yaudit, fit_token, audit_token)
    c = u.T @ yfit
    left_c, sigma, right = torch.linalg.svd(c, full_matrices=False)
    max_rank = min(max(SEM_RANKS), len(sigma))
    left = vh.T @ (inv_s[:, None] * left_c[:, :max_rank])
    left = left * sigma[:max_rank]

    predictions, fit_error = {}, []
    for rank in SEM_RANKS:
        rank = min(rank, max_rank)
        fit_hat = (xfit @ left[:, :rank]) @ right[:rank]
        audit_hat = (xaudit @ left[:, :rank]) @ right[:rank]
        predictions[rank] = (audit_hat + yaudit_mean).cpu().half()
        fit_error.append((fit_hat - yfit).square().mean().item())
    if any(b > a + 1e-7 for a, b in zip(fit_error, fit_error[1:])):
        raise RuntimeError(f"reduced-rank fit error is not monotone: {fit_error}")
    return predictions, fit_error


def _causal_interface_curves(artifact, rows, sparse_predictions, dense_predictions):
    selection = artifact["selection"]
    point_rows, point_pos = selection["audit_rows"], selection["audit_pos"]
    d16 = 1024
    sparse_num = [0.0] * len(SEM_RANKS)
    dense_num = [0.0] * len(SEM_RANKS)
    sparse_den = dense_den = 0.0

    for anchor_index, path in enumerate(artifact["anchors"]):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        width = ckpt["config"]["n_embd"]
        offset = 0 if ckpt["config"]["n_layer"] == 16 else d16
        replacements = [sparse_predictions[r][:, offset:offset + width] for r in SEM_RANKS]
        replacements += [dense_predictions[r][:, offset:offset + width] for r in SEM_RANKS]
        logps = _patched_logps_many(ckpt, rows, point_rows, point_pos, replacements)
        qstar = artifact["qstar"][anchor_index]
        qclean = artifact["qclean"][anchor_index]
        for i in range(len(SEM_RANKS)):
            sparse_num[i] += _mean_kl(qstar, logps[i])
            dense_num[i] += _mean_kl(qclean, logps[i + len(SEM_RANKS)])
        size = "L16" if ckpt["config"]["n_layer"] == 16 else "L20"
        sparse_den += artifact["gates"][size]["sparse_denominator"]
        dense_den += artifact["gates"][size]["dense_denominator"]
        del ckpt, logps

    sparse = [x / max(sparse_den, 1e-12) for x in sparse_num]
    dense = [x / max(dense_den, 1e-12) for x in dense_num]
    return sparse, dense


def _budget_auc(width, curve):
    params = [r * (width + 2304 - r) for r in SEM_RANKS]
    logp = [math.log2(x) for x in params]
    values = []
    for budget in SEM_BUDGETS:
        x = math.log2(budget)
        j = next(i for i in range(len(logp) - 1) if logp[i] <= x <= logp[i + 1])
        t = (x - logp[j]) / (logp[j + 1] - logp[j])
        values.append(curve[j] * (1 - t) + curve[j + 1] * t)
    auc = sum((a + b) / 2 for a, b in zip(values, values[1:])) / (len(values) - 1)
    return auc, values


def _semantic_stats(ckpt):
    key = id(ckpt)
    if key in _SEMANTIC_CACHE:
        return _SEMANTIC_CACHE[key]
    artifacts = []
    for name in SEM_REFS:
        path = _semantic_reference_path(name)
        if not os.path.exists(path):
            raise RuntimeError(f"missing {path}; run python measures.py --build-reference {name}")
        artifact = torch.load(path, map_location="cpu", weights_only=False)
        if artifact.get("version") != 2 or artifact.get("name") != name:
            raise RuntimeError(f"stale semantic reference {path}")
        if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
            raise RuntimeError(f"semantic reference {path} used different TRAIN data")
        if artifact.get("anchor_ids") != tuple(_file_id(p) for p in SEM_REFS[name]):
            raise RuntimeError(f"semantic reference {path} used different anchors")
        artifacts.append(artifact)
    selection = artifacts[0]["selection"]
    for artifact in artifacts[1:]:
        for field in ("fit_rows", "fit_pos", "fit_tok", "audit_rows", "audit_pos", "audit_tok"):
            if not torch.equal(selection[field], artifact["selection"][field]):
                raise RuntimeError("semantic references use different TRAIN contexts")

    all_rows = torch.cat((selection["fit_rows"], selection["audit_rows"]))
    all_pos = torch.cat((selection["fit_pos"], selection["audit_pos"]))
    rows = load_all_seqs(paths.TRAIN_FILE, SEM_LEN)
    source = _semantic_points(ckpt, rows, all_rows, all_pos)
    nfit = len(selection["fit_rows"])
    xfit, xaudit = source[:nfit], source[nfit:]
    width = xfit.size(1)
    regression_source = _reduced_rank_source(
        xfit, xaudit, selection["fit_tok"], selection["audit_tok"])
    sparse_auc, dense_auc = [], []
    curves = []

    for artifact in artifacts:
        sparse_prediction, sparse_error = _reduced_rank_predictions(
            regression_source, artifact["interface_fit"], artifact["interface_audit"],
            selection["fit_tok"], selection["audit_tok"])
        dense_prediction, dense_error = _reduced_rank_predictions(
            regression_source, artifact["dense_fit"], artifact["dense_audit"],
            selection["fit_tok"], selection["audit_tok"])
        sparse_curve, dense_curve = _causal_interface_curves(
            artifact, rows, sparse_prediction, dense_prediction)
        sparse_score, sparse_budget_curve = _budget_auc(width, sparse_curve)
        dense_score, dense_budget_curve = _budget_auc(width, dense_curve)
        if sparse_budget_curve[-1] > 0.80:
            raise RuntimeError(
                f"largest scored semantic budget recovers <20%: {sparse_budget_curve}")
        for name, curve in (("sparse", sparse_curve), ("dense", dense_curve)):
            if any(b > a + 0.05 for a, b in zip(curve, curve[1:])):
                raise RuntimeError(f"large non-monotone {name} causal curve: {curve}")
        sparse_auc.append(sparse_score)
        dense_auc.append(dense_score)
        curves.append({"sparse": sparse_curve, "dense": dense_curve,
                       "sparse_budget": sparse_budget_curve,
                       "dense_budget": dense_budget_curve,
                       "sparse_fit_mse": sparse_error, "dense_fit_mse": dense_error})

    stats = {
        "semantic_interface_deficit": sum(sparse_auc) / len(sparse_auc),
        "semantic_reference_delta": sparse_auc[0] - sparse_auc[1],
        "dense_interface_deficit": sum(dense_auc) / len(dense_auc),
    }
    print(f"semantic curves={curves} stats={stats}", flush=True)
    _SEMANTIC_CACHE[key] = stats
    return stats


def semantic_interface_deficit(ckpt):
    return _semantic_stats(ckpt)["semantic_interface_deficit"]


def semantic_reference_delta(ckpt):
    """Signed A-B score; abs(.) is disagreement and sign recovers each ranking."""
    return _semantic_stats(ckpt)["semantic_reference_delta"]


def dense_interface_deficit(ckpt):
    return _semantic_stats(ckpt)["dense_interface_deficit"]


def _edit_params(width, rank):
    return rank * (2304 + width - rank)


def _edit_predictions(source, candidate_fit, groups, candidate_cal, cal_perm,
                      delta_cal, delta_audit, width, shuffle=False):
    """Select ridge RRR adapters by calibration activation MSE, never audit KL."""
    y = _edit_center(candidate_fit, groups)
    if shuffle:
        perm = torch.arange(len(y), device="cuda")
        groups_gpu = groups.cuda()
        for group in torch.unique(groups_gpu).tolist():
            ids = (groups_gpu == group).nonzero().flatten()
            perm[ids] = ids.roll(1)
        y = y[perm]

    u = source["u"].cuda().float()
    s = source["s"].cuda().float()
    vh = source["vh"].cuda().float()
    c = u.T @ y
    scale = source["scale"].cuda().float()
    xcal = delta_cal.cuda().float() / scale
    xaudit = delta_audit.cuda().float() / scale
    cal_target = (candidate_cal[cal_perm] - candidate_cal).cuda().float()
    max_rank = min(max(EDIT_RANKS), int((s > 0).sum()), width)
    ranks = [rank for rank in EDIT_RANKS if rank <= max_rank]
    ridge_scale = s.square().sum() / 2304
    factors, options = {}, []

    for alpha in EDIT_RIDGE_ALPHAS:
        denominator = (s.square() + alpha * ridge_scale).sqrt()
        inv = torch.where(denominator > 0, denominator.reciprocal(),
                          torch.zeros_like(denominator))
        weighted = (s * inv)[:, None] * c
        left_c, sigma, right = torch.linalg.svd(weighted, full_matrices=False)
        left = vh.T @ (inv[:, None] * left_c[:, :max_rank])
        left = left * sigma[:max_rank]
        right = right[:max_rank]
        factors[alpha] = left, right
        for rank in ranks:
            prediction = (xcal @ left[:, :rank]) @ right[:rank]
            mse = (prediction - cal_target).square().mean().item()
            if not math.isfinite(mse):
                raise RuntimeError("non-finite causal edit calibration MSE")
            options.append((mse, _edit_params(width, rank), alpha, rank))

    chosen = []
    for budget in EDIT_BUDGETS:
        eligible = [option for option in options if option[1] <= budget]
        if not eligible:
            raise RuntimeError(f"no causal edit adapter fits budget {budget}")
        mse, _params, alpha, rank = min(eligible)
        chosen.append((rank, alpha, mse))

    predictions = []
    for rank, alpha, _mse in chosen:
        left, right = factors[alpha]
        predictions.append(((xaudit @ left[:, :rank]) @ right[:rank]).cpu().half())
    diagnostics = [
        {"budget": budget, "rank": rank, "alpha": alpha, "cal_mse": mse}
        for budget, (rank, alpha, mse) in zip(EDIT_BUDGETS, chosen)
    ]
    return predictions, diagnostics


def _edit_curve_auc(curve):
    return sum((a + b) / 2 for a, b in zip(curve, curve[1:])) / (len(curve) - 1)


def _edit_deficit(target, pred, clean, mask=None):
    if mask is not None:
        target, pred, clean = target[mask], pred[mask], clean[mask]
    denominator = _point_kl(target, clean).sum()
    if not math.isfinite(denominator.item()) or denominator.item() / len(target) < 1e-4:
        raise RuntimeError("causal edit target denominator is too small")
    return (_point_kl(target, pred).sum() / denominator).item()


def _load_edit_artifacts():
    artifacts = []
    for name in SEM_REFS:
        reference_path = _semantic_reference_path(name)
        path = _semantic_edit_path(name)
        if not os.path.exists(path):
            raise RuntimeError(f"missing {path}; run python measures.py --build-edits {name}")
        failed = path + ".failed"
        if os.path.exists(failed) and os.path.getmtime(failed) >= os.path.getmtime(path):
            raise RuntimeError(f"newer failed causal edit artifact {failed}")
        artifact = torch.load(path, map_location="cpu", weights_only=False)
        if (artifact.get("version") != EDIT_ARTIFACT_VERSION
                or artifact.get("name") != name):
            raise RuntimeError(f"stale causal edit artifact {path}")
        if artifact.get("reference_id") != _file_id(reference_path):
            raise RuntimeError(f"causal edit artifact {path} used another reference")
        if artifact.get("train_id") != _file_id(paths.TRAIN_FILE):
            raise RuntimeError(f"causal edit artifact {path} used different TRAIN data")
        if artifact.get("anchor_ids") != tuple(_file_id(p) for p in artifact["anchors"]):
            raise RuntimeError(f"causal edit artifact {path} used different anchors")
        if artifact.get("config") != _edit_config():
            raise RuntimeError(f"causal edit artifact {path} used another config")
        artifacts.append(artifact)
    first = artifacts[0]["selection"]
    for artifact in artifacts[1:]:
        for field in first:
            if not torch.equal(first[field], artifact["selection"][field]):
                raise RuntimeError("causal edit references use different TRAIN points")
    return artifacts


@torch.inference_mode()
def _causal_edit_stats(ckpt):
    key = id(ckpt)
    if key in _CAUSAL_EDIT_CACHE:
        return _CAUSAL_EDIT_CACHE[key]
    artifacts = _load_edit_artifacts()
    selection = artifacts[0]["selection"]
    rows = load_all_seqs(paths.TRAIN_FILE, SEM_LEN)
    candidate_fit = _semantic_points(
        ckpt, rows, selection["fit_rows"], selection["fit_pos"],
        readout=True, half=False)
    candidate_cal = _semantic_points(
        ckpt, rows, selection["cal_rows"], selection["cal_pos"],
        readout=True, half=False)
    candidate_audit = _semantic_points(
        ckpt, rows, selection["audit_rows"], selection["audit_pos"],
        readout=True, half=False, batch=8)
    groups = _edit_groups(selection["fit_tok"], selection["fit_pos"])
    clean = _patched_logps(
        ckpt, rows, selection["audit_rows"], selection["audit_pos"])
    target = clean[selection["audit_perm"]]
    native_delta = candidate_audit[selection["audit_perm"]] - candidate_audit
    zero = torch.zeros(len(selection["audit_rows"]), ckpt["config"]["n_embd"])
    identity, native = _additive_logps_many(
        ckpt, rows, selection["audit_rows"], selection["audit_pos"],
        [zero, native_delta], readout=True)
    identity_kl = _mean_kl(clean, identity)
    native_kl = _mean_kl(target, native)
    half_masks = [selection["audit_half"] == half for half in (0, 1)]
    denominators = [_point_kl(target[mask], clean[mask]).mean().item()
                    for mask in half_masks]
    if (not torch.isfinite(candidate_fit).all().item()
            or not torch.isfinite(candidate_cal).all().item()
            or not torch.isfinite(candidate_audit).all().item()
            or not torch.isfinite(native_delta).all().item()):
        raise RuntimeError("non-finite candidate readout state")
    if identity_kl >= 1e-6:
        raise RuntimeError("zero causal edit is not identity")
    if native_kl >= 1e-6:
        raise RuntimeError(
            f"native normalized-readout edit did not reproduce donor: {native_kl:g}")
    if any(not math.isfinite(value) or value < 1e-4 for value in denominators):
        raise RuntimeError(f"causal edit target denominator is too small: {denominators}")

    sparse_auc, dense_auc, excess = [], [], []
    dense_terminal = []
    null_margin = {mode: [] for mode in ("sparse", "dense")}
    reverse_margin = {mode: [] for mode in ("sparse", "dense")}
    diagnostics = []

    for artifact in artifacts:
        additions, layout, selections = [], {}, {}
        for mode in ("sparse", "dense"):
            arguments = (
                artifact["source"][mode], candidate_fit, groups, candidate_cal,
                selection["cal_perm"], artifact["delta_cal"][mode],
                artifact["delta_audit"][mode], ckpt["config"]["n_embd"])
            aligned, aligned_selection = _edit_predictions(*arguments)
            null, null_selection = _edit_predictions(*arguments, shuffle=True)
            start = len(additions)
            additions += [value * EDIT_STRENGTH for value in aligned]
            additions += [null[-1] * EDIT_STRENGTH,
                          -aligned[-1] * EDIT_STRENGTH]
            layout[mode] = start
            selections[mode] = {"aligned": aligned_selection,
                                "null": null_selection}

        answers = _additive_logps_many(
            ckpt, rows, selection["audit_rows"], selection["audit_pos"], additions,
            readout=True)
        ref_auc, ref_curves = {}, {}
        dense_full_curve = None
        for mode in ("sparse", "dense"):
            start = layout[mode]
            curves, aucs = [], []
            for mask in half_masks:
                curve = [_edit_deficit(target, answers[start + i], clean, mask)
                         for i in range(len(EDIT_BUDGETS))]
                curves.append(curve)
                aucs.append(_edit_curve_auc(curve))
            full_curve = [_edit_deficit(target, answers[start + i], clean)
                          for i in range(len(EDIT_BUDGETS))]
            if mode == "dense":
                dense_full_curve = full_curve
            aligned_full = _edit_deficit(
                target, answers[start + len(EDIT_BUDGETS) - 1], clean)
            null_full = _edit_deficit(target, answers[start + len(EDIT_BUDGETS)], clean)
            reverse_full = _edit_deficit(
                target, answers[start + len(EDIT_BUDGETS) + 1], clean)
            null_margin[mode].append(null_full - aligned_full)
            reverse_margin[mode].append(reverse_full - aligned_full)
            ref_auc[mode], ref_curves[mode] = aucs, curves

        for half in (0, 1):
            sparse_auc.append(ref_auc["sparse"][half])
            dense_auc.append(ref_auc["dense"][half])
            excess.append(ref_auc["sparse"][half] - ref_auc["dense"][half])
        dense_terminal.append(dense_full_curve[-1])
        diagnostics.append({"curves": ref_curves, "selections": selections})

    if any(value > 0.50 for value in dense_terminal):
        dense_curves = [value["curves"]["dense"] for value in diagnostics]
        dense_selection = [value["selections"]["dense"] for value in diagnostics]
        raise RuntimeError(
            f"dense edit control recovered <50%: terminal={dense_terminal} "
            f"curves={dense_curves} selection={dense_selection}")
    for mode in ("sparse", "dense"):
        if sum(null_margin[mode]) / len(null_margin[mode]) < 0.10:
            raise RuntimeError(
                f"aligned {mode} edits did not beat shuffled-fit null: {null_margin[mode]}")
        if sum(reverse_margin[mode]) / len(reverse_margin[mode]) < 0.10:
            raise RuntimeError(
                f"aligned {mode} edits did not beat reversed edits: {reverse_margin[mode]}")

    # Ordering is A-half0, A-half1, B-half0, B-half1.
    ref_a, ref_b = sum(excess[:2]) / 2, sum(excess[2:]) / 2
    split_a = (excess[0] + excess[2]) / 2
    split_b = (excess[1] + excess[3]) / 2
    stats = {
        "causal_edit_excess": sum(excess) / 4,
        "causal_edit_sparse_deficit": sum(sparse_auc) / 4,
        "causal_edit_dense_deficit": sum(dense_auc) / 4,
        "causal_edit_reference_delta": ref_a - ref_b,
        "causal_edit_split_delta": split_a - split_b,
    }
    print(f"causal edit diagnostics={diagnostics} gates={{'identity_kl': {identity_kl}, "
          f"'native_kl': {native_kl}, 'target_kl': {denominators}, "
          f"'dense_terminal': {dense_terminal}, 'null_margin': {null_margin}, "
          f"'reverse_margin': {reverse_margin}}} stats={stats}", flush=True)
    _CAUSAL_EDIT_CACHE[key] = stats
    return stats


def causal_edit_excess(ckpt):
    return _causal_edit_stats(ckpt)["causal_edit_excess"]


def causal_edit_sparse_deficit(ckpt):
    return _causal_edit_stats(ckpt)["causal_edit_sparse_deficit"]


def causal_edit_dense_deficit(ckpt):
    return _causal_edit_stats(ckpt)["causal_edit_dense_deficit"]


def causal_edit_reference_delta(ckpt):
    return _causal_edit_stats(ckpt)["causal_edit_reference_delta"]


def causal_edit_split_delta(ckpt):
    return _causal_edit_stats(ckpt)["causal_edit_split_delta"]


MEASURES = {
    "n_params": n_params,
    "weight_norm": weight_norm,
    "distill_xgap": distill_xgap,
    "teaching_codelength": teaching_codelength,
    "teaching_seed_delta": teaching_seed_delta,
    "teaching_fold_delta": teaching_fold_delta,
    "teaching_shuffle_margin": teaching_shuffle_margin,
    "contextual_teaching_codelength": contextual_teaching_codelength,
    "contextual_seed_delta": contextual_seed_delta,
    "contextual_fold_delta": contextual_fold_delta,
    "contextual_derangement_margin": contextual_derangement_margin,
    "contextual_marginal_leakage": contextual_marginal_leakage,
    "contextual_packet_kl": contextual_packet_kl,
    "contextual_total_codelength": contextual_total_codelength,
    "contextual_code_cv": contextual_code_cv,
    "contextual_strongest_null_recovery": contextual_strongest_null_recovery,
    "contextual_source_marginal_drift": contextual_source_marginal_drift,
    "frontier_distortion": frontier_distortion,
    "frontier_seed_delta": frontier_seed_delta,
    "frontier_fold_delta": frontier_fold_delta,
    "frontier_null_margin": frontier_null_margin,
    "frontier_tail_ratio": frontier_tail_ratio,
    "frontier_unavailable_fraction": frontier_unavailable_fraction,
    "frontier_packet_kl": frontier_packet_kl,
    "frontier_trace_kl": frontier_trace_kl,
    "frontier_marginal_leakage": frontier_marginal_leakage,
    "frontier_source_marginal_drift": frontier_source_marginal_drift,
    "frontier_packet_bits": frontier_packet_bits,
    "frontier_tier_2x128": frontier_tier_2x128,
    "frontier_tier_4x256": frontier_tier_4x256,
    "frontier_tier_8x512": frontier_tier_8x512,
    "frontier_tier_12x768": frontier_tier_12x768,
    "spectral_free_energy_ratio": spectral_free_energy_ratio,
    "spectral_epiplexity_ratio": spectral_epiplexity_ratio,
    "spectral_residual_ratio": spectral_residual_ratio,
    "spectral_seed_delta": spectral_seed_delta,
    "spectral_fold_delta": spectral_fold_delta,
    "spectral_null_gain": spectral_null_gain,
    "spectral_dark_room_energy": spectral_dark_room_energy,
    "spectral_stat_mse_error": spectral_stat_mse_error,
    "spectral_packet_bits": spectral_packet_bits,
    "spectral_v2_free_energy_ratio": spectral_v2_free_energy_ratio,
    "spectral_v2_epiplexity_ratio": spectral_v2_epiplexity_ratio,
    "spectral_v2_residual_ratio": spectral_v2_residual_ratio,
    "spectral_v2_seed_delta": spectral_v2_seed_delta,
    "spectral_v2_fold_delta": spectral_v2_fold_delta,
    "spectral_v2_null_gain": spectral_v2_null_gain,
    "spectral_v2_dark_room_energy": spectral_v2_dark_room_energy,
    "spectral_v2_stat_mse_error": spectral_v2_stat_mse_error,
    "spectral_v2_packet_bits": spectral_v2_packet_bits,
    "spectral_v3_matched_margin": spectral_v3_matched_margin,
    "spectral_v3_seed_delta": spectral_v3_seed_delta,
    "spectral_v3_fold_delta": spectral_v3_fold_delta,
    "spectral_v3_source_selected_ratio": spectral_v3_source_selected_ratio,
    "spectral_v3_epiplexity_ratio": spectral_v3_epiplexity_ratio,
    "spectral_v3_residual_ratio": spectral_v3_residual_ratio,
    "spectral_v3_null_gain": spectral_v3_null_gain,
    "spectral_v3_dark_room_energy": spectral_v3_dark_room_energy,
    "spectral_v3_stat_mse_error": spectral_v3_stat_mse_error,
    "spectral_v3_packet_bits": spectral_v3_packet_bits,
    **{f"spectral_v3_width_{width}":
       (lambda ckpt, width=width: spectral_v3_width(ckpt, width))
       for width in SP_WIDTHS},
    "patch_outage_distortion": patch_outage_distortion,
    "patch_seed_delta": patch_seed_delta,
    "patch_fold_delta": patch_fold_delta,
    "patch_null_margin": patch_null_margin,
    "patch_tail_ratio": patch_tail_ratio,
    "patch_codec_replay_error": patch_codec_replay_error,
    "patch_packet_bits": patch_packet_bits,
    "causal_codec": causal_codec,
    "semantic_interface_deficit": semantic_interface_deficit,
    "semantic_reference_delta": semantic_reference_delta,
    "dense_interface_deficit": dense_interface_deficit,
    "causal_edit_excess": causal_edit_excess,
    "causal_edit_sparse_deficit": causal_edit_sparse_deficit,
    "causal_edit_dense_deficit": causal_edit_dense_deficit,
    "causal_edit_reference_delta": causal_edit_reference_delta,
    "causal_edit_split_delta": causal_edit_split_delta,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-reference", choices=SEM_REFS)
    parser.add_argument("--build-edits", choices=SEM_REFS)
    parser.add_argument("--build-teaching-protocol", action="store_true")
    parser.add_argument("--build-contextual-protocol", action="store_true")
    parser.add_argument("--build-fold-contextual-protocol", action="store_true")
    parser.add_argument("--build-frontier-protocol", action="store_true")
    parser.add_argument("--frontier-worker", type=int, default=0)
    parser.add_argument("--frontier-workers", type=int, default=1)
    parser.add_argument("--frontier-traces-only", action="store_true")
    parser.add_argument("--frontier-finalize", action="store_true")
    parser.add_argument("--build-spectral-protocol", action="store_true")
    parser.add_argument("--build-spectral-v2-protocol", action="store_true")
    parser.add_argument("--build-spectral-v3-protocol", action="store_true")
    parser.add_argument("--build-patch-receiver", action="store_true")
    parser.add_argument("--build-patch-protocol", action="store_true")
    parser.add_argument("--patch-worker", type=int, default=0)
    parser.add_argument("--patch-workers", type=int, default=1)
    parser.add_argument("--patch-finalize", action="store_true")
    args = parser.parse_args()
    if args.build_reference:
        build_semantic_reference(args.build_reference)
    elif args.build_edits:
        build_semantic_edits(args.build_edits)
    elif args.build_teaching_protocol:
        build_teaching_protocol()
    elif args.build_contextual_protocol:
        build_contextual_teaching_protocol()
    elif args.build_fold_contextual_protocol:
        build_fold_contextual_teaching_protocol()
    elif args.build_frontier_protocol:
        build_frontier_protocol(args.frontier_worker, args.frontier_workers,
                                args.frontier_traces_only, args.frontier_finalize)
    elif args.build_spectral_protocol:
        build_spectral_protocol()
    elif args.build_spectral_v2_protocol:
        build_spectral_v2_protocol()
    elif args.build_spectral_v3_protocol:
        build_spectral_v3_protocol()
    elif args.build_patch_receiver:
        build_patch_receiver()
    elif args.build_patch_protocol:
        build_patch_protocol(args.patch_worker, args.patch_workers,
                             args.patch_finalize)
    else:
        parser.error("pass a build action")
