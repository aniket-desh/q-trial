"""Standalone byte codec for the functional-patch prototype."""

import hashlib
import struct
import sys

import torch


RANKS = (1, 2, 4, 8, 16, 32, 64)
QBITS = (4, 8, 16)


def canonical_svd(delta, max_rank=64):
    """Return sign-canonical U sqrt(S), sqrt(S) Vh factors."""
    if delta.ndim != 2 or not delta.is_floating_point():
        raise ValueError("delta must be a floating-point matrix")
    rank = min(int(max_rank), *delta.shape)
    if rank < 1:
        raise ValueError("max_rank must be positive")
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    u, s, vh = u[:, :rank], s[:rank], vh[:rank]
    pivot = u.abs().argmax(dim=0)
    sign = torch.sign(u[pivot, torch.arange(rank, device=u.device)])
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    u, vh = u * sign, vh * sign[:, None]
    root = s.clamp_min(0).sqrt()
    return (u * root).contiguous(), (root[:, None] * vh).contiguous()


def factorize(deltas, max_rank=64):
    """Canonicalize a name -> matrix mapping in lexicographic decoder order."""
    specs, factors = [], {}
    for name in sorted(deltas):
        value = deltas[name]
        left, right = canonical_svd(value, max_rank)
        specs.append((name, value.shape[0], value.shape[1]))
        factors[name] = (left, right)
    return tuple(specs), factors


def truncate(left, right, rank):
    rank = min(int(rank), left.shape[0], left.shape[1], right.shape[0], right.shape[1])
    if rank < 1 or left.shape[1] != right.shape[0]:
        raise ValueError("invalid factor shapes or rank")
    return left[:, :rank].contiguous(), right[:rank].contiguous()


def _header(rank, qbits):
    try:
        code = RANKS.index(rank) * len(QBITS) + QBITS.index(qbits)
    except ValueError as exc:
        raise ValueError(f"unsupported rank/precision: {rank}/{qbits}") from exc
    return bytes((code,))


def _decode_header(value):
    if value >= len(RANKS) * len(QBITS):
        raise ValueError(f"reserved codec header: {value}")
    return RANKS[value // len(QBITS)], QBITS[value % len(QBITS)]


def _raw_bytes(value):
    if sys.byteorder != "little":
        raise RuntimeError("codec v1 requires a little-endian host")
    return value.detach().cpu().contiguous().numpy().tobytes(order="C")


def _pack_quantized(value, qbits):
    limit = (1 << (qbits - 1)) - 1
    peak = value.float().abs().max().item()
    scale = peak / limit if peak else 1.0
    scale_raw = struct.pack("<f", scale)
    scale = struct.unpack("<f", scale_raw)[0]
    if not (scale > 0 and scale < float("inf")):
        raise ValueError("non-positive quantization scale")
    symbol = (value.float() / scale).round().clamp(-limit, limit).to(torch.int16)
    code = (symbol + limit).flatten().cpu()
    if qbits == 8:
        packed = _raw_bytes(code.to(torch.uint8))
    elif qbits == 4:
        if code.numel() % 2:
            code = torch.cat((code, torch.zeros(1, dtype=code.dtype)))
        packed = _raw_bytes((code[0::2] | (code[1::2] << 4)).to(torch.uint8))
    else:
        raise ValueError("only 4/8-bit integer quantization is supported here")
    return scale_raw + packed


def _unpack_quantized(raw, offset, count, qbits):
    if offset + 4 > len(raw):
        raise ValueError("truncated quantization scale")
    scale = struct.unpack_from("<f", raw, offset)[0]
    offset += 4
    if not scale > 0:
        raise ValueError("invalid quantization scale")
    size = (count * qbits + 7) // 8
    if offset + size > len(raw):
        raise ValueError("truncated quantized tensor")
    packed = torch.frombuffer(bytearray(raw[offset:offset + size]), dtype=torch.uint8)
    offset += size
    if qbits == 8:
        code = packed.to(torch.int16)[:count]
    else:
        code = torch.empty(2 * len(packed), dtype=torch.int16)
        code[0::2] = packed.to(torch.int16) & 15
        code[1::2] = packed.to(torch.int16) >> 4
        code = code[:count]
    limit = (1 << (qbits - 1)) - 1
    return (code - limit).float() * scale, offset


def encode(factors, specs, rank, qbits):
    """Serialize one public-spec patch and return bytes, exact bits, and hash."""
    payload = bytearray(_header(rank, qbits))
    for name, out_dim, in_dim in specs:
        if name not in factors:
            raise ValueError(f"missing factors for {name}")
        left, right = truncate(*factors[name], min(rank, out_dim, in_dim))
        effective = min(rank, out_dim, in_dim)
        if left.shape != (out_dim, effective) or right.shape != (effective, in_dim):
            raise ValueError(f"factor/spec mismatch for {name}")
        for value in (left, right):
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite factors for {name}")
            if qbits == 16:
                half = value.half()
                if not torch.isfinite(half).all():
                    raise ValueError(f"FP16 overflow in factors for {name}")
                payload.extend(_raw_bytes(half))
            else:
                payload.extend(_pack_quantized(value, qbits))
    payload = bytes(payload)
    return {"payload": payload, "bits": 8 * len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "rank": rank, "qbits": qbits}


def decode(payload, specs):
    """Decode factors and executable deltas using only the public module specs."""
    if sys.byteorder != "little":
        raise RuntimeError("codec v1 requires a little-endian host")
    if not payload:
        raise ValueError("empty patch payload")
    rank, qbits = _decode_header(payload[0])
    offset, factors, deltas = 1, {}, {}
    for name, out_dim, in_dim in specs:
        effective = min(rank, out_dim, in_dim)
        values = []
        for shape in ((out_dim, effective), (effective, in_dim)):
            count = shape[0] * shape[1]
            if qbits == 16:
                size = 2 * count
                if offset + size > len(payload):
                    raise ValueError("truncated FP16 tensor")
                value = torch.frombuffer(
                    bytearray(payload[offset:offset + size]), dtype=torch.float16
                ).clone().reshape(shape).float()
                offset += size
            else:
                value, offset = _unpack_quantized(payload, offset, count, qbits)
                value = value.reshape(shape)
            values.append(value)
        factors[name] = tuple(values)
        deltas[name] = values[0] @ values[1]
    if offset != len(payload):
        raise ValueError(f"trailing patch bytes: {len(payload) - offset}")
    return {"rank": rank, "qbits": qbits, "factors": factors,
            "deltas": deltas, "bits": 8 * len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def control(factors, specs, rank, mode, seed=61003):
    """Make a reverse or public signed-permutation orientation control."""
    if mode not in ("reverse", "orientation", "random_orientation",
                    "signed_permutation"):
        raise ValueError(f"unknown control: {mode}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    answer = {}
    for name, out_dim, in_dim in specs:
        left, right = truncate(*factors[name], min(rank, out_dim, in_dim))
        if mode == "reverse":
            answer[name] = (-left, right)
            continue
        out_order = torch.randperm(out_dim, generator=generator)
        in_order = torch.randperm(in_dim, generator=generator)
        out_sign = 2 * torch.randint(2, (out_dim,), generator=generator) - 1
        in_sign = 2 * torch.randint(2, (in_dim,), generator=generator) - 1
        answer[name] = (
            left.cpu()[out_order] * out_sign[:, None],
            right.cpu()[:, in_order] * in_sign[None, :],
        )
    return answer


def controlled_program(factors, specs, rank, qbits, mode, seed=61003):
    return encode(control(factors, specs, rank, mode, seed), specs, rank, qbits)
