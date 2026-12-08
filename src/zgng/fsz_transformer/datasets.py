"""Synthetic redundant/independent sequence dataset and small language-modeling dataset."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class FSZDatasetSplit:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    vocab_size: int
    num_classes: int
    seq_len: int
    task_mode: str  # "classify" or "lm"
    metadata: dict


def make_redundant_independent_dataset(
    *,
    n_train: int = 2400,
    n_val: int = 600,
    n_test: int = 1000,
    seed: int = 0,
) -> FSZDatasetSplit:
    """Synthetic sequence task with 2 independent signals + explicit redundant copies.

    Sequence layout (length 18, vocab 32):
      - pos 0:      parity bit A in {0, 1}
      - pos 1:      redundant exact copy of parity bit A
      - pos 2..9:   4 key-value pairs (keys in {2..9}, values in {10..13})
      - pos 10..13: redundant mirrored copy of 2 of the key-value pairs
      - pos 14:     parity bit B in {0, 1}
      - pos 15:     redundant copy of parity bit B
      - pos 16:     QUERY token (14)
      - pos 17:     query key k_q chosen from the 4 pairs

    Target (8 classes): ``(v_q - 10) + 4 * (parity_A XOR parity_B)``.

    This structure creates both genuinely independent information pathways
    (lookup vs. long-range XOR) and explicit redundancy (duplicated tokens) so
    head-ablation and Fisher-coupling analyses can be compared against known
    ground-truth structure.
    """
    g = torch.Generator().manual_seed(int(seed) + 4101)
    total = n_train + n_val + n_test
    seq_len = 18
    vocab_size = 16
    seqs = torch.empty((total, seq_len), dtype=torch.long)
    targets = torch.empty(total, dtype=torch.long)

    for i in range(total):
        pa = int(torch.randint(0, 2, (1,), generator=g).item())
        pb = int(torch.randint(0, 2, (1,), generator=g).item())
        keys = torch.randperm(8, generator=g)[:4] + 2  # in {2..9}
        vals = torch.randint(0, 4, (4,), generator=g)  # 0..3 -> tokens 10..13

        seqs[i, 0] = pa
        seqs[i, 1] = pa  # redundant copy
        for j in range(4):
            seqs[i, 2 + 2 * j] = keys[j]
            seqs[i, 3 + 2 * j] = 10 + vals[j]
        # Redundant copies of first 2 key-value pairs
        seqs[i, 10] = keys[0]
        seqs[i, 11] = 10 + vals[0]
        seqs[i, 12] = keys[1]
        seqs[i, 13] = 10 + vals[1]
        seqs[i, 14] = pb
        seqs[i, 15] = pb  # redundant copy
        seqs[i, 16] = 14  # QUERY
        q_idx = int(torch.randint(0, 4, (1,), generator=g).item())
        seqs[i, 17] = keys[q_idx]
        targets[i] = int(vals[q_idx].item()) + 4 * (pa ^ pb)

    return FSZDatasetSplit(
        seqs[:n_train],
        targets[:n_train],
        seqs[n_train : n_train + n_val],
        targets[n_train : n_train + n_val],
        seqs[n_train + n_val :],
        targets[n_train + n_val :],
        vocab_size=vocab_size,
        num_classes=8,
        seq_len=seq_len,
        task_mode="classify",
        metadata={"task": "redundant_independent_seq", "independent_signals": 2, "redundant_slots": 6},
    )


def make_tiny_lm_dataset(
    *,
    n_train: int = 2000,
    n_val: int = 400,
    n_test: int = 600,
    seq_len: int = 24,
    seed: int = 0,
) -> FSZDatasetSplit:
    """Small synthetic language-modeling corpus with local syntax + long-range dependencies.

    Vocab size 48:
      - 0..3:   4 topic/genre openers (determines valid vocabulary bank & closing token)
      - 4..7:   4 opening brackets; 8..11: matching closing brackets
      - 12..43: 32 content tokens partitioned into 4 topic banks of 8 tokens,
                generated with structured Markov transitions inside each bank
      - 44..47: 4 closing summary tokens uniquely determined by the opening topic

    Each sequence has length ``seq_len + 1``; inputs are ``seq[:, :-1]`` and
    next-token targets are ``seq[:, 1:]``.  Requires both local Markov heads
    and long-range topic/bracket matching heads.
    """
    g = torch.Generator().manual_seed(int(seed) + 4202)
    total = n_train + n_val + n_test
    vocab_size = 48
    full_len = seq_len + 1
    data = torch.empty((total, full_len), dtype=torch.long)

    # Structured Markov transition probabilities within each 8-token bank
    trans = torch.zeros(8, 8)
    for r in range(8):
        trans[r, (r + 1) % 8] = 0.45
        trans[r, (r + 2) % 8] = 0.25
        trans[r, (r + 3) % 8] = 0.15
        trans[r, (r + 5) % 8] = 0.10
        trans[r, r] = 0.05

    for i in range(total):
        topic = int(torch.randint(0, 4, (1,), generator=g).item())
        bracket = int(torch.randint(0, 4, (1,), generator=g).item())
        bank_offset = 12 + topic * 8
        data[i, 0] = topic
        data[i, 1] = 4 + bracket  # open bracket at pos 1
        cur = int(torch.randint(0, 8, (1,), generator=g).item())
        close_pos = int(torch.randint(seq_len // 2, seq_len - 2, (1,), generator=g).item())
        # Place an inner nested/echo token at pos 2 repeated near the end
        echo_tok = bank_offset + cur
        data[i, 2] = echo_tok
        for t in range(3, full_len - 2):
            if t == close_pos:
                data[i, t] = 8 + bracket  # matching close bracket (long-range!)
            else:
                cur = int(torch.multinomial(trans[cur], 1, generator=g).item())
                data[i, t] = bank_offset + cur
        data[i, full_len - 2] = echo_tok  # long-range recall of pos 2
        data[i, full_len - 1] = 44 + topic  # long-range recall of topic at pos 0

    x = data[:, :-1]
    y = data[:, 1:]
    return FSZDatasetSplit(
        x[:n_train],
        y[:n_train],
        x[n_train : n_train + n_val],
        y[n_train : n_train + n_val],
        x[n_train + n_val :],
        y[n_train + n_val :],
        vocab_size=vocab_size,
        num_classes=vocab_size,
        seq_len=seq_len,
        task_mode="lm",
        metadata={"task": "tiny_lm", "vocab_size": vocab_size, "seq_len": seq_len},
    )
