import pytest

from ml.datasets.splits import (
    assert_no_duplicate_content,
    assert_no_leakage,
    content_fingerprint,
    split_ids,
    synthetic_seed_splits,
)


def test_split_is_deterministic_and_order_independent():
    ids = [f"doc{i}" for i in range(50)]
    a = split_ids(ids, seed=1)
    assert a == split_ids(list(reversed(ids)), seed=1)
    assert a != split_ids(ids, seed=2)
    assert [len(a[k]) for k in ("train", "val", "test")] == [40, 5, 5]
    assert sorted(sum(a.values(), [])) == sorted(ids), "every document lands in exactly one split"


def test_split_validation():
    with pytest.raises(ValueError):
        split_ids(["a", "a"])
    with pytest.raises(ValueError):
        split_ids(["a"], ratios=(0.5, 0.5, 0.5))


def test_leakage_detected():
    assert_no_leakage({"train": [1, 2], "test": [3]})
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage({"train": [1, 2], "test": [2]})


def test_synthetic_seed_ranges_are_disjoint_and_ordered():
    s = synthetic_seed_splits(100, 10, 20)
    assert_no_leakage(s)
    assert max(s["train"]) < min(s["val"]) < max(s["val"]) < min(s["test"])
    assert len(s["test"]) == 20


def test_duplicate_content_across_splits_is_caught():
    f = content_fingerprint
    assert_no_duplicate_content({"train": [f(b"a")], "test": [f(b"b")]})
    with pytest.raises(AssertionError):
        assert_no_duplicate_content({"train": [f(b"a")], "test": [f(b"a")]})
