"""Compare scored visibility experiments and their historical controls."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import yaml

from vca.eval.metrics import summarize


RUNS = {
    "base": "local_qwen_base30",
    "base_r2": "local_qwen_base30_r2",
    "budget": "local_qwen_budget30",
    "budget_r2": "local_qwen_budget30_r2",
    "compress": "local_qwen_budget_compress30",
    "vis_rule": "local_qwen_vis_rule30",
    "vis_jev": "local_qwen_vis_jev30",
    "full": "local_qwen_full30",
    "budget_check": "local_qwen_budget_check30",
}
PAIRS = (
    ("budget", "vis_jev"), ("budget", "vis_rule"), ("budget", "budget_r2"),
    ("base", "base_r2"), ("base", "budget"), ("base_r2", "budget_r2"),
    ("budget", "full"), ("base", "full"), ("budget", "budget_check"), ("budget_check", "full"),
)


def _paired(before, after):
    gains, losses = [], []
    before, after = before["per_instance"], after["per_instance"]
    if set(before) != set(after) or any(row["resolved"] is None for row in (*before.values(), *after.values())):
        raise ValueError("Paired comparison requires the same complete graded registry")
    for instance_id, row in sorted(before.items()):
        outcome = after[instance_id]["resolved"]
        if row["resolved"] != outcome:
            (gains if outcome else losses).append(instance_id)
    discordant = len(gains) + len(losses)
    tail = sum(math.comb(discordant, n) for n in range(min(len(gains), len(losses)) + 1))
    return {
        "paired": len(before), "gains": gains, "losses": losses,
        "mcnemar_exact_p": min(1.0, 2 * tail / (2**discordant)),
        "pairs_with_grading_error": [
            instance_id for instance_id, row in sorted(before.items())
            if "error" in (row["grade_status"], after[instance_id]["grade_status"])
        ],
    }


def _attribution(path):
    return {
        label: int(count)
        for label, count in re.findall(r"^\| (\S+) \| (\d+) \|$", path.read_text(encoding="utf-8"), re.M)
        if label.isupper()
    }


def _malformed_submissions(path):
    predictions = json.loads(path.read_text(encoding="utf-8"))
    invalid = []
    for instance_id, item in sorted(predictions.items()):
        patch = item.get("model_patch") or ""
        if not patch.strip():
            continue
        result = subprocess.run(
            ["git", "apply", "--numstat", "-z", "-"], input=patch.encode(),
            capture_output=True, timeout=10,
        )
        if result.returncode or not result.stdout:
            invalid.append(instance_id)
    return invalid


def comparison(root, prices, baseline_cache_log):
    runs = {}
    for label, name in RUNS.items():
        path = root / name
        if not (path / "attribution.md").is_file():
            continue
        summary = summarize(path, input_prices=prices)
        if len(summary["per_instance"]) != summary["n"] or any(
            row["resolved"] is None for row in summary["per_instance"].values()
        ):
            continue
        prefix = summary["vllm_prefix_cache"]
        if summary["input_cache_source"] == "request_usage":
            hit_rate = summary["cache_hit_rate"]
        else:
            hit_rate = prefix["hit_rate"] if prefix else None
        if label == "base" and hit_rate is None and baseline_cache_log.is_file():
            rates = re.findall(
                r"Prefix cache hit rate: ([\d.]+)%", baseline_cache_log.read_text(encoding="utf-8"),
            )
            if rates:
                hit_rate = float(rates[-1]) / 100
                tokens = summary["prompt_tokens"] / summary["n"]
                summary["input_cache_source"] = "rounded_vllm_log"
                summary["mean_uncached_prompt_tokens"] = tokens * (1 - hit_rate)
                summary["mean_estimated_input_cost_usd"] = (
                    tokens * (hit_rate * prices["cached_per_million"] + (1 - hit_rate) * prices["uncached_per_million"])
                    / 1_000_000
                )
        runs[label] = {
            **summary,
            "reported_cache_hit_rate": hit_rate,
            "attribution": _attribution(path / "attribution.md"),
            "malformed_submission_ids": _malformed_submissions(path / "preds.json"),
        }
    return {
        "runs": runs,
        "pairs": {f"{a} -> {b}": _paired(runs[a], runs[b]) for a, b in PAIRS if a in runs and b in runs},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--prices", type=Path, default=Path("configs/input_prices.yaml"))
    parser.add_argument("--baseline-cache-log", type=Path)
    args = parser.parse_args()
    prices = yaml.safe_load(args.prices.read_text(encoding="utf-8"))
    cache_log = args.baseline_cache_log or args.runs / "budget_compress_20261127/baseline_vllm_cache.log"
    print(json.dumps(comparison(args.runs, prices, cache_log), indent=2))


if __name__ == "__main__":
    main()
