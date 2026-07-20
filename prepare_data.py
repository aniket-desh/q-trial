"""
Fetch + pre-tokenize FineWeb with the GPT-2 tokenizer: 30M train tokens, 5M val tokens.

Streams FineWeb from HuggingFace and writes fineweb_train.pt / fineweb_val.pt into
data/ (see paths.py). Val is tokenized first and train continues from the same
iterator, so the two splits share no documents. No-op if the files already exist.

Usage:
    python prepare_data.py            # 30M train + 5M val
    python prepare_data.py --force    # re-tokenize even if the files are there
"""

import os
import hashlib
import argparse
import numpy as np
import torch
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

# -----------------------------------------------------------------------------
# Constants

SEQUENCE_LENGTH = 2048
SEQUENCE_SIZE = SEQUENCE_LENGTH + 1  # input + target
BATCH_SIZE = 16  # device batch size, used for chunking

TRAIN_TOKENS = 30_000_000
VAL_TOKENS = 5_000_000

# Tokenization is deterministic, so these should reproduce exactly. A mismatch means
# the upstream dataset shifted under you.
EXPECTED_HASHES = {
    "fineweb_val.pt": "469643aebd5e1813cd39d7963957fe762981f295bc5fe2b971eacc51602db548",
    "fineweb_train.pt": "030b9ec00e60e304f2bb7660fa9966751206e2f7e6cb499635b1f121d08a1ac9",
}

# -----------------------------------------------------------------------------
# Helpers

def tokenize_documents(dataset_iter, encoder, total_tokens):
    """Tokenize documents from an iterator until we have total_tokens tokens."""
    eot = encoder._special_tokens['<|endoftext|>']
    tokens = []
    pbar = tqdm(total=total_tokens, unit="tok")
    for doc in dataset_iter:
        doc_tokens = [eot] + encoder.encode_ordinary(doc["text"])
        tokens.extend(doc_tokens)
        pbar.update(len(doc_tokens))
        if len(tokens) >= total_tokens:
            tokens = tokens[:total_tokens]
            break
    pbar.close()
    return tokens


def create_sequences(tokens, sequence_size):
    """Split a flat token list into fixed-size sequences, discarding any remainder."""
    tokens = np.array(tokens, dtype=np.uint16)
    num_sequences = len(tokens) // sequence_size
    tokens = tokens[:num_sequences * sequence_size]
    return tokens.reshape(num_sequences, sequence_size)


def write_datafile(filename, sequences, batch_size):
    """
    Write sequences to a chunked .pt file with padding metadata.

    Format:
    {
        'chunks': List[Tensor],       # each chunk is batch_size * sequence_size tokens
        'valid_counts': List[int],     # real (non-padding) sequences per chunk
        'batch_size': int,
        'sequence_size': int,
    }
    """
    if len(sequences) == 0:
        print(f"Warning: no sequences to write to {filename}")
        return

    sequence_size = sequences.shape[1]
    num_sequences = len(sequences)
    num_full_batches = num_sequences // batch_size
    leftover = num_sequences % batch_size

    chunks = []
    valid_counts = []

    for i in range(num_full_batches):
        start = i * batch_size
        chunks.append(sequences[start:start + batch_size].reshape(-1))
        valid_counts.append(batch_size)

    if leftover > 0:
        leftover_data = sequences[num_full_batches * batch_size:]
        padding = np.zeros((batch_size - leftover, sequence_size), dtype=np.uint16)
        chunks.append(np.concatenate([leftover_data, padding], axis=0).reshape(-1))
        valid_counts.append(leftover)

    print(f"Writing {len(chunks):,} chunks to {filename}")
    print(f"  {num_sequences:,} sequences ({num_full_batches} full batches of {batch_size})")
    if leftover > 0:
        print(f"  Last chunk: {leftover}/{batch_size} valid, {batch_size - leftover} padded")

    torch.save({
        'chunks': [torch.from_numpy(chunk.copy()) for chunk in chunks],
        'valid_counts': valid_counts,
        'batch_size': batch_size,
        'sequence_size': sequence_size,
    }, filename)


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(filepath):
    """Check a written file against its expected hash."""
    basename = os.path.basename(filepath)
    actual = sha256_file(filepath)
    expected = EXPECTED_HASHES.get(basename)
    if actual == expected:
        print(f"  Hash OK for {basename}")
    else:
        print(f"  HASH MISMATCH for {basename}!")
        print(f"    expected: {expected}")
        print(f"    actual:   {actual}")


# -----------------------------------------------------------------------------
# Main

def preprocess(train_tokens, val_tokens, local_dir, force=False):
    train_path = os.path.join(local_dir, "fineweb_train.pt")
    val_path = os.path.join(local_dir, "fineweb_val.pt")
    if not force and os.path.exists(train_path) and os.path.exists(val_path):
        print(f"Dataset already present in {local_dir}/ — nothing to do. "
              f"(Pass --force to re-tokenize.)")
        verify_hash(val_path)
        verify_hash(train_path)
        return

    encoder = tiktoken.get_encoding("gpt2")

    print(f"{'='*60}")
    print(f"Preprocessing FineWeb with GPT-2 tokenizer")
    print(f"{'='*60}")
    print(f"Sequence length: {SEQUENCE_LENGTH} (size {SEQUENCE_SIZE})")
    print(f"Val:   {val_tokens:>13,} raw tokens -> {val_tokens // SEQUENCE_SIZE:,} sequences")
    print(f"Train: {train_tokens:>13,} raw tokens -> {train_tokens // SEQUENCE_SIZE:,} sequences")
    print(f"Output: {local_dir}/")
    print(f"{'='*60}")

    os.makedirs(local_dir, exist_ok=True)

    dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    dataset_iter = iter(dataset)

    print(f"\nTokenizing val ({val_tokens:,} tokens)...")
    val_raw = tokenize_documents(dataset_iter, encoder, val_tokens)
    val_sequences = create_sequences(val_raw, SEQUENCE_SIZE)
    np.random.seed(42)
    np.random.shuffle(val_sequences)
    print(f"  {len(val_sequences):,} val sequences ({len(val_sequences) * SEQUENCE_LENGTH:,} trainable tokens)")

    # Train continues from the same iterator, so no document appears in both splits.
    print(f"\nTokenizing train ({train_tokens:,} tokens)...")
    train_raw = tokenize_documents(dataset_iter, encoder, train_tokens)
    train_sequences = create_sequences(train_raw, SEQUENCE_SIZE)
    np.random.seed(43)
    np.random.shuffle(train_sequences)
    print(f"  {len(train_sequences):,} train sequences ({len(train_sequences) * SEQUENCE_LENGTH:,} trainable tokens)")

    print()
    write_datafile(val_path, val_sequences, BATCH_SIZE)
    write_datafile(train_path, train_sequences, BATCH_SIZE)

    print()
    verify_hash(val_path)
    verify_hash(train_path)

    print(f"\nDone! Files saved to {local_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess FineWeb with GPT-2 tokenizer")
    parser.add_argument("--train_tokens", type=int, default=TRAIN_TOKENS)
    parser.add_argument("--val_tokens", type=int, default=VAL_TOKENS)
    parser.add_argument("--local_dir", type=str, default=paths.DATA_DIR,
                        help="Output dir (default: data/).")
    parser.add_argument("--force", action="store_true",
                        help="Re-tokenize even if the output files already exist.")
    args = parser.parse_args()

    preprocess(train_tokens=args.train_tokens, val_tokens=args.val_tokens,
               local_dir=args.local_dir, force=args.force)
