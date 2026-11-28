"""Check deterministic proportional sampling and registry integrity."""

import json
from collections import Counter

import pytest

from vca.eval.subset import load_registry, sample_subset, write_registry


def test_sample_subset_largest_remainder_and_exclusions():
    instances = [
        {"repo": repo, "instance_id": f"{repo}-{i}"}
        for repo, size in [("a", 6), ("b", 3), ("c", 1)]
        for i in range(size)
    ]
    excluded = {"a-0"}
    sampled = sample_subset(instances, 5, seed=42, exclude_ids=excluded)
    assert sample_subset(list(reversed(instances)), 5, seed=42, exclude_ids=excluded) == sampled
    assert sampled == sorted(sampled)
    assert not excluded.intersection(sampled)
    assert Counter(i.split("-")[0] for i in sampled) == {"a": 3, "b": 2}
    assert sample_subset(instances, 0, seed=42) == []
    with pytest.raises(ValueError):
        sample_subset(instances, 10, seed=42, exclude_ids=excluded)


def test_registry_detects_modified_ids(tmp_path):
    path = tmp_path / "registries" / "subset.json"
    registry = write_registry(path, ["b", "a"], dataset="verified", split="test", seed=42)
    assert load_registry(path) == ["a", "b"]
    assert registry["n"] == 2
    registry["ids"][0] = "tampered"
    path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_registry(path)
