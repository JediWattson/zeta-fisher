"""Streaming BPE token-shard preparation and memmap loader for JAX/TPU LLM training.

Prepares GPT-2 BPE (tiktoken, vocab 50,257 -> uint16) memory-mapped ``train.bin``
and ``val.bin`` files from:
- ``tinystories`` (``roneneldan/TinyStories``) — Tier-0 overnight proof point (~470M tokens)
- ``fineweb_edu`` (``HuggingFaceFW/fineweb-edu``, ``sample-10BT``) — Tier-1 base LLM (2.5B–10B tokens)
- ``wikitext2`` (``Salesforce/wikitext``, ``wikitext-2-raw-v1``) — quick ~2.4M-token test

Usage:
    python -m zgng.jax_fsz.data --dataset tinystories --out_dir data/tinystories
    python -m zgng.jax_fsz.data --dataset fineweb_edu --out_dir data/fineweb_edu_2p5b --max_tokens 2500000000
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Iterator

import numpy as np


EOT_TOKEN = 50256


class TokenMemmap:
    """Zero-copy uint16 memmap (or RAM-resident) token buffer for fast batching."""

    def __init__(self, path: str, *, in_memory: bool = False):
        self.path = path
        if in_memory:
            self.data = np.fromfile(path, dtype=np.uint16)
        else:
            self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.n_tokens = int(len(self.data))

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        hi = self.n_tokens - seq_len - 1
        if hi <= 0:
            raise ValueError(f"dataset too short ({self.n_tokens} tokens) for seq_len={seq_len}")
        starts = rng.integers(0, hi, size=batch_size)
        offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
        chunk = self.data[starts[:, None] + offsets].astype(np.int32)
        return chunk[:, :-1], chunk[:, 1:]

    def eval_batches(
        self,
        batch_size: int,
        seq_len: int,
        max_batches: int = 32,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        stride = batch_size * seq_len
        limit = min(max_batches, (self.n_tokens - 1) // stride)
        for i in range(limit):
            base = i * stride
            raw = self.data[base : base + stride + 1].astype(np.int32)
            x = raw[:-1].reshape(batch_size, seq_len)
            y = raw[1:].reshape(batch_size, seq_len)
            yield x, y


def prepare_dataset(
    dataset_name: str,
    out_dir: str,
    *,
    max_tokens: int | None = None,
    val_tokens: int = 2_000_000,
    flush_chunk: int = 4_000_000,
    overwrite: bool = False,
) -> tuple[str, str]:
    """Stream HF dataset -> GPT-2 BPE uint16 ``val.bin`` and ``train.bin``."""
    import tiktoken
    from datasets import load_dataset

    os.makedirs(out_dir, exist_ok=True)
    val_path = os.path.join(out_dir, "val.bin")
    train_path = os.path.join(out_dir, "train.bin")
    if not overwrite and os.path.exists(train_path) and os.path.getsize(train_path) > 0:
        raise FileExistsError(
            f"{train_path} already exists ({os.path.getsize(train_path):,} bytes); pass --overwrite to replace."
        )
    enc = tiktoken.get_encoding("gpt2")

    if dataset_name == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        text_col = "text"
    elif dataset_name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        text_col = "text"
    elif dataset_name == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
        text_col = "text"
        val_tokens = min(val_tokens, 200_000)
    else:
        raise ValueError(f"unknown dataset: {dataset_name}")

    val_tmp = val_path + ".tmp"
    train_tmp = train_path + ".tmp"

    val_buf: list[int] = []
    train_buf: list[int] = []
    text_batch: list[str] = []
    val_written = 0
    train_written = 0
    t0 = time.time()
    n_threads = min(os.cpu_count() or 4, 32)
    doc_batch_size = 1024

    def _consume_texts(texts: list[str], fv, ft) -> bool:
        nonlocal val_written, train_written
        encoded = enc.encode_ordinary_batch(texts, num_threads=n_threads)
        for toks in encoded:
            toks.append(EOT_TOKEN)
            if val_written + len(val_buf) < val_tokens:
                need = val_tokens - (val_written + len(val_buf))
                val_buf.extend(toks[:need])
                rem = toks[need:]
                if len(val_buf) >= flush_chunk or val_written + len(val_buf) >= val_tokens:
                    np.asarray(val_buf, dtype=np.uint16).tofile(fv)
                    val_written += len(val_buf)
                    val_buf.clear()
                if rem:
                    train_buf.extend(rem)
            else:
                train_buf.extend(toks)

            if len(train_buf) >= flush_chunk:
                if max_tokens is not None and train_written + len(train_buf) > max_tokens:
                    keep = max(max_tokens - train_written, 0)
                    if keep:
                        np.asarray(train_buf[:keep], dtype=np.uint16).tofile(ft)
                        train_written += keep
                    train_buf.clear()
                    return True
                np.asarray(train_buf, dtype=np.uint16).tofile(ft)
                train_written += len(train_buf)
                train_buf.clear()
                elapsed = max(time.time() - t0, 1e-6)
                print(
                    f"[{dataset_name}] train={train_written/1e6:.1f}M tok "
                    f"val={val_written/1e6:.2f}M tok ({(train_written+val_written)/elapsed/1e6:.2f}M tok/s)",
                    flush=True,
                )

            if max_tokens is not None and train_written + len(train_buf) >= max_tokens:
                keep = max(max_tokens - train_written, 0)
                if keep:
                    np.asarray(train_buf[:keep], dtype=np.uint16).tofile(ft)
                    train_written += keep
                train_buf.clear()
                return True
        return False

    with open(val_tmp, "wb") as fv, open(train_tmp, "wb") as ft:
        for row in ds:
            text = row.get(text_col, "")
            if not text:
                continue
            text_batch.append(text)
            if len(text_batch) >= doc_batch_size:
                done = _consume_texts(text_batch, fv, ft)
                text_batch.clear()
                if done:
                    break
        if text_batch:
            _consume_texts(text_batch, fv, ft)
            text_batch.clear()

        if val_buf:
            np.asarray(val_buf, dtype=np.uint16).tofile(fv)
            val_written += len(val_buf)
        if train_buf:
            np.asarray(train_buf, dtype=np.uint16).tofile(ft)
            train_written += len(train_buf)

    os.replace(val_tmp, val_path)
    os.replace(train_tmp, train_path)
    print(
        f"Done: {val_path} ({val_written:,} tokens), {train_path} ({train_written:,} tokens)",
        flush=True,
    )
    return train_path, val_path


def main():
    ap = argparse.ArgumentParser(description="Prepare GPT-2 BPE uint16 memmap shards for JAX/TPU training")
    ap.add_argument("--dataset", required=True, choices=["tinystories", "fineweb_edu", "wikitext2"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_tokens", type=int, default=None, help="Cap train tokens (e.g. 2500000000)")
    ap.add_argument("--val_tokens", type=int, default=2_000_000)
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing train.bin/val.bin")
    args = ap.parse_args()
    prepare_dataset(
        args.dataset,
        args.out_dir,
        max_tokens=args.max_tokens,
        val_tokens=args.val_tokens,
        overwrite=args.overwrite,
    )
    # Exit immediately after flushing so HF streaming background threads cannot hang shutdown.
    os._exit(0)


if __name__ == "__main__":
    main()
