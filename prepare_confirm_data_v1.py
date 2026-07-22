"""Build two TRAIN replicas with document-disjoint A/B/E pools and a sealed holdout."""

import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

from confirm_zoo_v1 import DATA_DIR, PREDECLARED_PRIMARY_MEASURES
from prepare_data import create_sequences, sha256_file, write_datafile


REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
DATASET = "HuggingFaceFW/fineweb"
SUBSET = "sample-10BT"
HMAC_KEY = b"confirm-v1-20260722"
SEQ_SIZE = 2049
ROWS_PER_REPLICA = 7200
POOL_NAMES = ("A", "B", "E")
ROWS_PER_POOL = ROWS_PER_REPLICA // len(POOL_NAMES)
OBSERVER_ROWS = 64
PATCH_ROWS = 128
LATER_TOKENS = 5_000_000
ORIGINAL = (
    ("fineweb_val.pt", 5_000_000, 42,
     "469643aebd5e1813cd39d7963957fe762981f295bc5fe2b971eacc51602db548"),
    ("fineweb_train.pt", 30_000_000, 43,
     "030b9ec00e60e304f2bb7660fa9966751206e2f7e6cb499635b1f121d08a1ac9"),
)


def doc_tokens(doc, enc):
    raw = doc["text"].encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    eot = enc._special_tokens["<|endoftext|>"]
    return digest, [eot] + enc.encode_ordinary(doc["text"])


def take_original(it, enc, n, seen):
    tokens = []
    while len(tokens) < n:
        digest, piece = doc_tokens(next(it), enc)
        seen.add(digest)
        tokens.extend(piece)
    return tokens[:n]


def rows_hash(rows):
    hashes = {hashlib.sha256(row.tobytes()).digest() for row in rows}
    joined = b"".join(sorted(hashes))
    return hashes, hashlib.sha256(joined).hexdigest()


def set_hash(items):
    return hashlib.sha256(b"".join(sorted(items))).hexdigest()


def main():
    if REVISION in ("", "main") or len(REVISION) != 40:
        raise RuntimeError("REVISION must be an immutable FineWeb commit")
    out = Path(DATA_DIR)
    if out.exists():
        raise RuntimeError(f"refusing to overwrite {out}")
    stage = out.with_name(f"{out.name}.staging-{os.getpid()}")
    stage.mkdir(parents=True)

    enc = tiktoken.get_encoding("gpt2")
    stream = load_dataset(DATASET, name=SUBSET, split="train", streaming=True,
                          revision=REVISION)
    it = iter(stream)
    prior_docs = set()
    reproduced = {}
    repro_dir = stage / "reproduced"
    repro_dir.mkdir()

    # This content gate runs before any fresh examples are accepted.
    for name, count, shuffle_seed, expected in ORIGINAL:
        raw = take_original(it, enc, count, prior_docs)
        rows = create_sequences(raw, SEQ_SIZE)
        np.random.seed(shuffle_seed)
        np.random.shuffle(rows)
        path = repro_dir / name
        write_datafile(path, rows, 16)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"original content gate failed for {name}: {actual}")
        reproduced[name] = {"sha256": actual, "rows": len(rows)}
        del raw, rows

    need = ROWS_PER_POOL * SEQ_SIZE
    token_lists = [[[] for _ in POOL_NAMES] for _ in range(2)]
    pool_docs = [[set() for _ in POOL_NAMES] for _ in range(2)]
    assignment = {}
    while min(len(tokens) for replica in token_lists for tokens in replica) < need:
        digest, piece = doc_tokens(next(it), enc)
        if digest in prior_docs:
            continue
        target = assignment.get(digest)
        if target is None:
            code = hmac.new(HMAC_KEY, digest, hashlib.sha256).digest()
            target = (code[0] & 1, code[1] % len(POOL_NAMES))
            assignment[digest] = target
        d, p = target
        if len(token_lists[d][p]) < need:
            pool_docs[d][p].add(digest)
            token_lists[d][p].extend(piece)

    train_docs = [set().union(*replica) for replica in pool_docs]
    if any(not pool_docs[d][i].isdisjoint(pool_docs[d][j])
           for d in range(2) for i in range(3) for j in range(i)):
        raise RuntimeError("duplicate-document group crossed observer pools")

    if not train_docs[0].isdisjoint(train_docs[1]):
        raise RuntimeError("duplicate-document group crossed TRAIN replicas")
    if not prior_docs.isdisjoint(train_docs[0] | train_docs[1]):
        raise RuntimeError("fresh TRAIN replica overlaps the original stream prefix")
    pool_rows = [[np.asarray(tokens[:need], dtype=np.uint16)
                  .reshape(ROWS_PER_POOL, SEQ_SIZE)
                  for tokens in replica] for replica in token_lists]
    train_rows = [np.concatenate(replica, axis=0) for replica in pool_rows]
    pool_row_sets = [[rows_hash(rows)[0] for rows in replica] for replica in pool_rows]
    if any(not pool_row_sets[d][i].isdisjoint(pool_row_sets[d][j])
           for d in range(2) for i in range(3) for j in range(i)):
        raise RuntimeError("token row crossed document-disjoint observer pools")
    row_sets = [rows_hash(rows) for rows in train_rows]
    if not row_sets[0][0].isdisjoint(row_sets[1][0]):
        raise RuntimeError("token row crossed TRAIN replicas")

    shard_info = []
    for d, rows in enumerate(train_rows):
        path = stage / f"train_d{d}.pt"
        write_datafile(path, rows, 16)
        pools = []
        for p, name in enumerate(POOL_NAMES):
            start, stop = p * ROWS_PER_POOL, (p + 1) * ROWS_PER_POOL
            order = np.random.default_rng(75000 + 10 * d + p).permutation(
                np.arange(start, stop))
            pools.append({
                "name": name, "row_start": start, "row_stop": stop,
                "rows": ROWS_PER_POOL,
                "observer_rows": order[:OBSERVER_ROWS].tolist(),
                "patch_rows": order[:PATCH_ROWS].tolist(),
                "document_groups": len(pool_docs[d][p]),
                "document_group_set_sha256": set_hash(pool_docs[d][p]),
            })
        shard_info.append({
            "replica": d, "file": path.name, "sha256": sha256_file(path),
            "rows": len(rows), "sequence_size": SEQ_SIZE,
            "row_set_sha256": row_sets[d][1], "document_groups": len(train_docs[d]),
            "document_group_set_sha256": set_hash(train_docs[d]),
            "measure_pools": pools,
        })

    later, later_docs = [], set()
    forbidden = prior_docs | train_docs[0] | train_docs[1]
    while len(later) < LATER_TOKENS:
        digest, piece = doc_tokens(next(it), enc)
        if digest in forbidden:
            continue
        later_docs.add(digest)
        later.extend(piece)
    if not later_docs.isdisjoint(forbidden):
        raise RuntimeError("later holdout overlaps an earlier document group")
    later_rows = create_sequences(later[:LATER_TOKENS], SEQ_SIZE)
    np.random.seed(44)
    np.random.shuffle(later_rows)
    sealed = stage / "sealed_holdout.pt"
    write_datafile(sealed, later_rows, 16)
    sealed_hash = sha256_file(sealed)
    sealed_size = sealed.stat().st_size
    seal_time = time.time_ns()
    os.utime(sealed, ns=(seal_time, seal_time))
    os.chmod(sealed, 0)
    seal_stat = sealed.stat()

    train_manifest = {
        "version": 1,
        "dataset": {"repo": DATASET, "subset": SUBSET, "revision": REVISION},
        "train_shards": shard_info,
    }
    manifest = {
        **train_manifest,
        "tokenizer": "tiktoken:gpt2", "hmac_key": HMAC_KEY.decode(),
        "original_content_gate": reproduced,
        "disjointness": {
            "document_groups": True, "rows_between_replicas": True,
            "measure_pools_within_replica": True,
            "later_vs_train_and_original_documents": True,
        },
        "sealed_validation": {
            "file": sealed.name, "sha256_at_seal": sealed_hash,
            "bytes": sealed_size, "raw_tokens": LATER_TOKENS,
            "rows": len(later_rows), "sequence_size": SEQ_SIZE,
            "document_groups": len(later_docs),
            "document_group_set_sha256": set_hash(later_docs),
            "mode": "000", "sealed_atime_ns": seal_stat.st_atime_ns,
        },
        "predeclared_primary_measures": list(PREDECLARED_PRIMARY_MEASURES),
    }
    with open(stage / "train_data_manifest.json", "w") as f:
        json.dump(train_manifest, f, indent=2, sort_keys=True)
    with open(stage / "data_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.rename(stage, out)
    print(f"wrote two {ROWS_PER_REPLICA}-row TRAIN replicas; later holdout sealed")


if __name__ == "__main__":
    main()
