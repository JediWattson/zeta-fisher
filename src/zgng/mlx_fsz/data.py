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


def load_fineweb_bpe4k(vocab_size=4096,
                       cache_dir=os.path.expanduser("~/.cache/zgng/fineweb_bpe4k")):
    """Lossless compact subword vocabulary over FineWeb-Edu GPT-2 BPE tokens.

    Ids ``0..255`` represent raw UTF-8 bytes; ids ``256..vocab_size-1`` are the
    most frequent multi-byte GPT-2 BPE tokens in FineWeb-Edu train. Rare BPE
    tokens fall back cleanly to their UTF-8 bytes so encoding/decoding is 100%
    reversible with no ``<unk>`` token.
    """
    import json
    import tiktoken
    from .moe import load_fineweb_tokens

    os.makedirs(cache_dir, exist_ok=True)
    tr_path = os.path.join(cache_dir, f"train_v{vocab_size}.bin")
    va_path = os.path.join(cache_dir, f"val_v{vocab_size}.bin")
    meta_path = os.path.join(cache_dir, f"vocab_v{vocab_size}.json")
    enc = tiktoken.get_encoding("gpt2")

    if os.path.exists(tr_path) and os.path.exists(va_path) and os.path.exists(meta_path):
        top_tokens = json.load(open(meta_path))
        tr_arr = np.fromfile(tr_path, dtype=np.uint16)
        va_arr = np.fromfile(va_path, dtype=np.uint16)
    else:
        tr_bpe, va_bpe = load_fineweb_tokens()
        counts = np.bincount(tr_bpe, minlength=50257)
        top_tokens = []
        for tid in np.argsort(-counts):
            tid_i = int(tid)
            if tid_i == 50256:
                continue
            if len(enc.decode_single_token_bytes(tid_i)) > 1:
                top_tokens.append(tid_i)
                if len(top_tokens) == vocab_size - 256:
                    break
        compact_map = {tid: (256 + idx,) for idx, tid in enumerate(top_tokens)}
        lut = [None] * 50257
        for tid in range(50257):
            if tid in compact_map:
                lut[tid] = compact_map[tid]
            elif tid == 50256:
                lut[tid] = (10, 10)
            else:
                lut[tid] = tuple(enc.decode_single_token_bytes(tid))

        def _convert(arr):
            out = []
            for tid in arr.tolist():
                out.extend(lut[tid])
            return np.asarray(out, dtype=np.uint16)

        tr_arr = _convert(tr_bpe)
        va_arr = _convert(va_bpe)
        tr_arr.tofile(tr_path)
        va_arr.tofile(va_path)
        with open(meta_path, "w") as f:
            json.dump(top_tokens, f)

    compact_map = {tid: 256 + idx for idx, tid in enumerate(top_tokens)}
    id_to_bytes = [bytes([i]) for i in range(256)] + [
        enc.decode_single_token_bytes(tid) for tid in top_tokens
    ]

    def encode_text(text):
        out = []
        for tid in enc.encode_ordinary(text):
            cid = compact_map.get(tid)
            if cid is not None:
                out.append(cid)
            else:
                out.extend(enc.decode_single_token_bytes(tid))
        return np.asarray(out, dtype=np.int32)

    def decode_ids(ids):
        return b"".join(
            id_to_bytes[int(i)] for i in ids if 0 <= int(i) < vocab_size
        ).decode("utf-8", errors="replace")

    return tr_arr, va_arr, vocab_size, encode_text, decode_ids
