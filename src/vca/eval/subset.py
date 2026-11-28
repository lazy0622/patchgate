"""Sample repository strata and record the exact IDs used in an experiment."""

import hashlib
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path


def sample_subset(
    instances: list[dict], n: int, seed: int, exclude_ids: set[str] = frozenset()
) -> list[str]:
    by_repo = defaultdict(list)
    for instance in instances:
        if instance["instance_id"] not in exclude_ids:
            by_repo[instance["repo"]].append(instance["instance_id"])

    total = sum(map(len, by_repo.values()))
    if not 0 <= n <= total:
        raise ValueError(f"Cannot sample {n} instances from {total} eligible instances")
    if n == 0:
        return []

    quotas = {repo: divmod(n * len(ids), total) for repo, ids in by_repo.items()}
    remaining = n - sum(count for count, _ in quotas.values())
    by_remainder = sorted(quotas, key=lambda repo: (-quotas[repo][1], repo))
    bonuses = set(by_remainder[:remaining])

    rng = random.Random(seed)
    sampled = [
        instance_id
        for repo in sorted(by_repo)
        for instance_id in rng.sample(sorted(by_repo[repo]), quotas[repo][0] + (repo in bonuses))
    ]
    return sorted(sampled)


def _checksum(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def write_registry(
    path: Path, ids: list[str], *, dataset: str, split: str, seed: int, note: str = ""
) -> dict:
    if len(set(ids)) != len(ids) or any(not instance_id or "\n" in instance_id for instance_id in ids):
        raise ValueError("Registry IDs must be unique, nonempty and single-line")
    registry = {
        "dataset": dataset,
        "split": split,
        "seed": seed,
        "n": len(ids),
        "ids": sorted(ids),
        "sha256": _checksum(ids),
        "created_at": datetime.now(UTC).isoformat(),
        "note": note,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return registry


def _read_registry(path: Path) -> dict:
    registry = json.loads(path.read_text(encoding="utf-8"))
    ids = registry.get("ids")
    if (
        not isinstance(ids, list)
        or not all(isinstance(i, str) and i and "\n" not in i for i in ids)
        or len(set(ids)) != len(ids)
        or registry.get("n") != len(ids)
        or registry.get("sha256") != _checksum(ids)
    ):
        raise ValueError(f"Invalid IDs, count or sha256 in registry {path}")
    return registry


def load_registry(path: Path) -> list[str]:
    return _read_registry(path)["ids"]
