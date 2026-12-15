"""Reproducible, document-level train/val/test splits with leakage checks.

Splits are defined on *document ids*, never on tables or cells, so two tables from the same page
cannot straddle splits. For synthetic data the document id is derived from the seed, and seed
ranges are disjoint by construction.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Mapping, Sequence

SPLIT_NAMES = ("train", "val", "test")


def split_ids(ids: Sequence[str], ratios=(0.8, 0.1, 0.1), seed: int = 0) -> dict[str, list[str]]:
    """Shuffle (seeded) then cut. Identical ids in the input are rejected, not silently merged."""
    if abs(sum(ratios) - 1.0) > 1e-9 or any(r < 0 for r in ratios):
        raise ValueError("ratios must be non-negative and sum to 1")
    if len(set(ids)) != len(ids):
        raise ValueError("document ids must be unique")
    order = sorted(ids)  # sort first: the result must not depend on input order
    random.Random(seed).shuffle(order)  # nosec B311 - seeded, reproducible shuffle
    n_train = round(len(order) * ratios[0])
    n_val = round(len(order) * ratios[1])
    return {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }


def synthetic_seed_splits(
    n_train: int, n_val: int, n_test: int, base_seed: int = 1_000
) -> dict[str, list[int]]:
    """Disjoint contiguous seed ranges: train < val < test."""
    a, b = base_seed, base_seed + n_train
    c = b + n_val
    return {
        "train": list(range(a, b)),
        "val": list(range(b, c)),
        "test": list(range(c, c + n_test)),
    }


def assert_no_leakage(splits: Mapping[str, Iterable]) -> None:
    """Raise if any document id appears in more than one split."""
    seen: dict[object, str] = {}
    for name, ids in splits.items():
        for i in ids:
            if i in seen:
                raise AssertionError(
                    f"Data leakage: document {i!r} is in both '{seen[i]}' and '{name}'"
                )
            seen[i] = name


def content_fingerprint(data: bytes) -> str:
    """Hash for exact-duplicate detection across splits (e.g. the same PDF under two ids)."""
    return hashlib.sha256(data).hexdigest()


def assert_no_duplicate_content(fingerprints: dict[str, Iterable[str]]) -> None:
    assert_no_leakage({k: list(v) for k, v in fingerprints.items()})
