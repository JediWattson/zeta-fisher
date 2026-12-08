"""Small interpretable benchmark datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import torch


@dataclass
class DatasetSplit:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    input_dim: int
    output_dim: int
    metadata: dict = field(default_factory=dict)
    x_val: torch.Tensor | None = None
    y_val: torch.Tensor | None = None


def _pm_one(bits: torch.Tensor) -> torch.Tensor:
    return bits.float() * 2.0 - 1.0


def stratified_train_test_indices(
    labels: torch.Tensor,
    train_fraction: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Class-stratified train/test split with at least one test example per class."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0,1)")
    generator = torch.Generator().manual_seed(int(seed))
    train_parts = []
    test_parts = []
    for cls in torch.unique(labels):
        indices = torch.nonzero(labels == cls, as_tuple=False).flatten()
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        if indices.numel() == 1:
            n_train = 1
        else:
            n_train = int(round(indices.numel() * train_fraction))
            n_train = min(max(1, n_train), indices.numel() - 1)
        train_parts.append(indices[:n_train])
        test_parts.append(indices[n_train:])
    train = torch.cat(train_parts)
    test = torch.cat(test_parts)
    train = train[torch.randperm(train.numel(), generator=generator)]
    test = test[torch.randperm(test.numel(), generator=generator)]
    return train, test


def xor_dataset() -> DatasetSplit:
    bits = torch.tensor(list(product([0, 1], repeat=2)), dtype=torch.long)
    x = _pm_one(bits)
    y = (bits[:, 0] != bits[:, 1]).long()
    return DatasetSplit(x, y, x.clone(), y.clone(), 2, 2, {"task": "xor", "exhaustive": True})


def compositional_boolean_dataset(
    *,
    n_bits: int = 4,
    train_fraction: float = 0.75,
    seed: int = 0,
) -> DatasetSplit:
    """A compositional Boolean target with reusable XOR-like subfeatures.

    For four bits the target is ``xor(x0,x1) AND xor(x2,x3)``.  This is small
    enough for exact enumeration but has nontrivial feature composition.  A
    random holdout tests interpolation to unseen input combinations.
    """
    if n_bits != 4:
        raise ValueError("the initial compositional Boolean benchmark is defined for n_bits=4")
    bits = torch.tensor(list(product([0, 1], repeat=n_bits)), dtype=torch.long)
    x = _pm_one(bits)
    left = (bits[:, 0] != bits[:, 1]).long()
    right = (bits[:, 2] != bits[:, 3]).long()
    y = (left & right).long()
    train, test = stratified_train_test_indices(y, train_fraction, seed)
    return DatasetSplit(
        x[train],
        y[train],
        x[test],
        y[test],
        n_bits,
        2,
        {"task": "compositional_boolean", "n_bits": n_bits, "train_fraction": train_fraction},
    )


def modular_addition_dataset(
    *,
    modulus: int = 6,
    train_fraction: float = 0.7,
    seed: int = 0,
) -> DatasetSplit:
    """One-hot modular addition dataset.

    Each input is the concatenation of one-hot encodings of ``a`` and ``b``;
    the target is ``(a+b) mod modulus``.  Moduli with multiple prime factors
    (for example 6=2*3) are useful because the task has real compositional
    structure, though that does not imply prime-coded neurons should help.
    """
    if modulus < 2:
        raise ValueError("modulus must be at least two")
    pairs = torch.tensor(list(product(range(modulus), repeat=2)), dtype=torch.long)
    x = torch.zeros(pairs.shape[0], 2 * modulus)
    x[torch.arange(pairs.shape[0]), pairs[:, 0]] = 1.0
    x[torch.arange(pairs.shape[0]), modulus + pairs[:, 1]] = 1.0
    y = (pairs[:, 0] + pairs[:, 1]) % modulus
    train, test = stratified_train_test_indices(y, train_fraction, seed)
    return DatasetSplit(
        x[train],
        y[train],
        x[test],
        y[test],
        2 * modulus,
        modulus,
        {"task": "modular_addition", "modulus": modulus, "train_fraction": train_fraction},
    )


def synthetic_latent_dataset(
    *,
    n_bits: int = 5,
    train_fraction: float = 0.75,
    seed: int = 0,
) -> DatasetSplit:
    """Synthetic data with known reusable latent Boolean features.

    The target is XOR of three latent features: parity of bits 0/1, conjunction
    of bits 2/3, and bit 4.  The feature definitions are stored in metadata so
    representation analyses can test reuse rather than inventing post-hoc
    interpretations.
    """
    bits = torch.tensor(list(product([0, 1], repeat=n_bits)), dtype=torch.long)
    x = _pm_one(bits)
    z1 = (bits[:, 0] != bits[:, 1]).long()
    z2 = (bits[:, 2] & bits[:, 3]).long()
    z3 = bits[:, 4].long()
    y = (z1 ^ z2 ^ z3).long()
    train, test = stratified_train_test_indices(y, train_fraction, seed)
    return DatasetSplit(
        x[train],
        y[train],
        x[test],
        y[test],
        n_bits,
        2,
        {
            "task": "synthetic_latent",
            "n_bits": n_bits,
            "latent_features": ["xor(x0,x1)", "and(x2,x3)", "x4"],
        },
    )


def prime_factor_probe_dataset(
    *,
    max_integer: int = 30,
    train_fraction: float = 0.7,
    seed: int = 0,
    probe_target: str = "xor23",
) -> DatasetSplit:
    """One-hot divisibility probe with externally meaningful prime structure.

    Inputs are one-hot encodings of integers ``1..max_integer``.  The target is
    XOR of divisibility by 2 and divisibility by 3, so the task requires two
    reusable compositional features.  Because inputs are one-hot, the network
    cannot generalize through ordinary weight sharing; factor-aligned gates have
    a mechanism by which they could help.  This is a positive control for the
    gating mechanism, not evidence that prime labels themselves are necessary.
    """
    if max_integer < 6:
        raise ValueError("max_integer must be at least 6")
    values = torch.arange(1, max_integer + 1, dtype=torch.long)
    x = torch.zeros(max_integer, max_integer)
    x[torch.arange(max_integer), values - 1] = 1.0
    divisible2 = (values % 2 == 0).long()
    divisible3 = (values % 3 == 0).long()
    if probe_target == "xor23":
        y = (divisible2 ^ divisible3).long()
    elif probe_target == "divisible2":
        y = divisible2
    elif probe_target == "divisible3":
        y = divisible3
    elif probe_target == "divisible6":
        y = (divisible2 & divisible3).long()
    else:
        raise ValueError(f"unknown probe target: {probe_target}")
    train, test = stratified_train_test_indices(y, train_fraction, seed)
    return DatasetSplit(
        x[train],
        y[train],
        x[test],
        y[test],
        max_integer,
        2,
        {
            "task": "prime_factor_probe",
            "max_integer": max_integer,
            "train_fraction": train_fraction,
            "probe_target": probe_target,
            "input_integer_values": values.tolist(),
        },
    )


def prime_factor_features_dataset(
    *,
    max_integer: int = 30,
    num_primes: int = 7,
    max_exponent: int = 2,
    train_fraction: float = 0.7,
    seed: int = 0,
    probe_target: str = "xor23",
) -> DatasetSplit:
    """Feature-matched divisibility dataset where ALL methods get prime-factor inputs.

    Unlike ``prime_factor_probe`` (one-hot inputs + privileged structured prime
    codes), every baseline and ZGNG variant here sees the exact same capped
    prime-exponent vector for integers ``1..max_integer``.  This removes the
    asymmetric information leak and tests whether ZGNG's geometry/gating helps
    beyond having access to factorized features.
    """
    from .prime_encoding import prime_factor_encoding

    if max_integer < 6:
        raise ValueError("max_integer must be at least 6")
    values = torch.arange(1, max_integer + 1, dtype=torch.long)
    x = prime_factor_encoding(values.tolist(), num_primes, max_exponent=max_exponent)
    divisible2 = (values % 2 == 0).long()
    divisible3 = (values % 3 == 0).long()
    if probe_target == "xor23":
        y = (divisible2 ^ divisible3).long()
    elif probe_target == "divisible2":
        y = divisible2
    elif probe_target == "divisible3":
        y = divisible3
    elif probe_target == "divisible6":
        y = (divisible2 & divisible3).long()
    else:
        raise ValueError(f"unknown probe target: {probe_target}")
    train, test = stratified_train_test_indices(y, train_fraction, seed)
    return DatasetSplit(
        x[train],
        y[train],
        x[test],
        y[test],
        num_primes,
        2,
        {
            "task": "prime_factor_features",
            "max_integer": max_integer,
            "num_primes": num_primes,
            "train_fraction": train_fraction,
            "probe_target": probe_target,
        },
    )


def sequential_boolean_datasets() -> tuple[DatasetSplit, DatasetSplit]:
    """Two simultaneously realizable Boolean tasks on disjoint 5-bit domains.

    Bit 4 selects the task domain:
    - Task A (``x4 = -1``): ``xor(x0, x1)`` (16 examples)
    - Task B (``x4 = +1``): ``xor(x2, x3)`` (16 examples)

    Because both tasks live on disjoint subsets of the input space, a single
    network can achieve 100% accuracy on both simultaneously.  Training on Task A
    followed by Task B directly measures catastrophic forgetting and gradient
    interference.
    """
    bits = torch.tensor(list(product([0, 1], repeat=4)), dtype=torch.long)
    x4 = _pm_one(bits)
    neg_flag = torch.full((x4.shape[0], 1), -1.0)
    pos_flag = torch.full((x4.shape[0], 1), 1.0)
    xa = torch.cat([x4, neg_flag], dim=1)
    ya = (bits[:, 0] != bits[:, 1]).long()
    xb = torch.cat([x4, pos_flag], dim=1)
    yb = (bits[:, 2] != bits[:, 3]).long()
    task_a = DatasetSplit(xa, ya, xa.clone(), ya.clone(), 5, 2, {"task": "sequential_task_a"})
    task_b = DatasetSplit(xb, yb, xb.clone(), yb.clone(), 5, 2, {"task": "sequential_task_b"})
    return task_a, task_b


def make_dataset(name: str, *, seed: int = 0, train_fraction: float | None = None, modulus: int = 6, probe_target: str = "xor23") -> DatasetSplit:
    if name == "xor":
        return xor_dataset()
    if name == "compositional_boolean":
        return compositional_boolean_dataset(train_fraction=0.75 if train_fraction is None else train_fraction, seed=seed)
    if name == "modular_addition":
        return modular_addition_dataset(
            modulus=modulus,
            train_fraction=0.7 if train_fraction is None else train_fraction,
            seed=seed,
        )
    if name == "synthetic_latent":
        return synthetic_latent_dataset(train_fraction=0.75 if train_fraction is None else train_fraction, seed=seed)
    if name == "prime_factor_probe":
        return prime_factor_probe_dataset(train_fraction=0.7 if train_fraction is None else train_fraction, seed=seed, probe_target=probe_target)
    if name == "prime_factor_features":
        return prime_factor_features_dataset(train_fraction=0.7 if train_fraction is None else train_fraction, seed=seed, probe_target=probe_target)
    raise ValueError(f"unknown dataset: {name}")
