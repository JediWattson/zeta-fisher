"""Byte-level WikiText-2 for MLX smoke training. Vocab = 256 bytes."""

import io
import os
import urllib.request
import zipfile

import mlx.core as mx
import numpy as np

URL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip"
CACHE = os.path.expanduser("~/.cache/zgng/wikitext2")


def load_wikitext2(cache_dir=CACHE):
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for split in ("train", "valid", "test"):
        path = os.path.join(cache_dir, f"{split}.bin")
        if not os.path.exists(path):
            _download(cache_dir)
            break
    for split in ("train", "valid", "test"):
        out[split] = np.fromfile(os.path.join(cache_dir, f"{split}.bin"),
                                 dtype=np.uint8)
    return out


def _download(cache_dir):
    print("downloading wikitext-2-raw...")
    with urllib.request.urlopen(URL) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    base = "wikitext-2-raw/wiki."
    for split, name in (("train", "train"), ("valid", "valid"),
                        ("test", "test")):
        raw = zf.read(f"{base}{name}.raw")
        arr = np.frombuffer(raw, dtype=np.uint8)
        arr.tofile(os.path.join(cache_dir, f"{split}.bin"))


def sample_batch(data, batch_size, seq_len, rng):
    """Random contiguous chunks -> (tokens, targets) int32 arrays."""
    n = len(data)
    starts = rng.integers(0, n - seq_len - 1, size=batch_size)
    xs = np.stack([data[s:s + seq_len] for s in starts]).astype(np.int32)
    ys = np.stack([data[s + 1:s + seq_len + 1] for s in starts]).astype(np.int32)
    return mx.array(xs), mx.array(ys)


def sequential_batches(data, batch_size, seq_len):
    """Non-overlapping evaluation windows."""
    n = (len(data) - 1) // seq_len * seq_len
    xs, ys = [], []
    for s in range(0, n, seq_len):
        xs.append(data[s:s + seq_len])
        ys.append(data[s + 1:s + seq_len + 1])
    xs = np.stack(xs).astype(np.int32)
    ys = np.stack(ys).astype(np.int32)
    for i in range(0, len(xs), batch_size):
        yield mx.array(xs[i:i + batch_size]), mx.array(ys[i:i + batch_size])


def build_word_vocab(train_bytes, vocab_size=16000):
    """WikiText-2 raw is pre-tokenized with whitespace; split directly."""
    text = train_bytes.tobytes().decode("utf-8", errors="ignore")
    counts = {}
    for tok in text.split():
        counts[tok] = counts.get(tok, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:vocab_size - 1]
    vocab = {w: i + 1 for i, (w, _) in enumerate(top)}  # 0 = <unk>
    return vocab


def encode_words(data_bytes, vocab):
    text = data_bytes.tobytes().decode("utf-8", errors="ignore")
    ids = np.array([vocab.get(t, 0) for t in text.split()], dtype=np.int32)
    return ids


def load_wikitext2_words(vocab_size=16000):
    """Word-level encoding. Returns (train, valid, test, vocab_size_actual)."""
    byte_data = load_wikitext2()
    vocab = build_word_vocab(byte_data["train"], vocab_size)
    out = {split: encode_words(byte_data[split], vocab)
           for split in ("train", "valid", "test")}
    return out["train"], out["valid"], out["test"], len(vocab) + 1
