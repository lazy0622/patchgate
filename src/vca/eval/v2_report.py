"""Aggregate the three-round v2 comparison from scored run artifacts."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import yaml

from vca.eval.metrics import summarize
from vca.eval.visibility_report import _attribution
from vca.truncation import output_was_truncated


RUNS = {
    "base": ("local_qwen_base30", "local_qwen_base30_r2", "local_qwen_base30_r3"),
    "budget_check": ("local_qwen_budget_check30", "local_qwen_budget_check30_r2", "local_qwen_budget_check30_r3"),
    "gate": tuple(f"local_qwen_gate30_r{round_}" for round_ in (1, 2, 3)),
    "full_v2": tuple(f"local_qwen_full_v230_r{round_}" for round_ in (1, 2, 3)),
}
PAIRS = (
    ("gate", "budget_check"), ("full_v2", "gate"), ("full_v2", "base"), ("budget_check", "base"),
)
MEANS = (
    "mean_calls", "mean_input", "mean_uncached", "cache_hit_rate", "mean_input_usd", "mean_elapsed_s",
)
TRUNCATION_COUNTS = (
    "truncated_tool_calls", "first_truncated_steps", "truncation_retries", "retry_truncated_steps",
)


def paired_sign(scores, a, b):
    before, after = scores[a], scores[b]
    if set(before) != set(after):
        raise ValueError("Paired sign test requires matching instance IDs")
    differences = {instance: after[instance] - before[instance] for instance in sorted(before)}
    wins = sum(d > 0 for d in differences.values())
    losses = sum(d < 0 for d in differences.values())
    tail = sum(math.comb(wins + losses, n) for n in range(min(wins, losses) + 1))
    return {
        "wins": wins, "ties": len(differences) - wins - losses, "losses": losses,
        "two_sided_p": min(1.0, 2 * tail / 2 ** (wins + losses)),
        "differences": differences,
    }


def _gate_and_compaction(run, per_instance):
    checks, rejections, bypasses, folds = Counter(), Counter(), Counter(), Counter()
    attempts = rejected_instances = rejected_resolved = 0
    truncation = dict.fromkeys(TRUNCATION_COUNTS, 0)
    gate_time = tracking_time = total_time = 0.0
    for instance, result in per_instance.items():
        path = run / instance / (instance + ".traj.json")
        trajectory = json.loads(path.read_text(encoding="utf-8"))
        info = trajectory["info"]
        config = info.get("config") or {}
        limit = (config.get("agent") or {}).get("step_output_tokens")
        if limit is None:
            limit = ((config.get("model") or {}).get("model_kwargs") or {}).get("max_tokens")
        for message in trajectory["messages"]:
            extra = message.get("extra") or {}
            marked = bool(extra.get("truncated_tool_call"))
            truncation["truncated_tool_calls"] += marked
            if retry := extra.get("truncation_retry"):
                truncation["first_truncated_steps"] += 1
                truncation["truncation_retries"] += 1
                truncation["retry_truncated_steps"] += retry["retry_truncated"] is True
            elif marked or output_was_truncated(extra.get("response"), limit):
                truncation["first_truncated_steps"] += 1
        if "compaction_v2" in info:
            folds[len(info["compaction_v2"])] += 1
        if gate := info.get("submit_gate"):
            events = gate["events"]
            attempts += len(events)
            for event in events:
                for name, check in event["checks"].items():
                    checks[f"{name}:{check['status']}"] += 1
                rejections.update(event["reasons"])
                if event["bypass"]:
                    bypasses[event["bypass"]] += 1
            rejected = any(event["decision"] == "rejected" for event in events)
            rejected_instances += rejected
            rejected_resolved += rejected and result["resolved"] is True
            gate_time += sum(event["elapsed_s"] for event in events)
            tracking_time += gate["fingerprint_elapsed_s"] - sum(event["fingerprint_elapsed_s"] for event in events)
            total_time += info.get("elapsed_s") or 0.0
    return {
        "gate_attempts": attempts, "check_status": dict(checks), "gate_rejections": dict(rejections),
        "gate_bypasses": dict(bypasses), "rejected_instances": rejected_instances,
        "rejected_and_resolved": rejected_resolved, "gate_check_s": gate_time,
        "fingerprint_outside_gate_s": tracking_time, "instances_elapsed_s": total_time,
        "gate_elapsed_fraction": (gate_time + tracking_time) / total_time if total_time else None,
        "fold_count_histogram": dict(sorted(folds.items())), **truncation,
    }


def _run(run, prices, historical):
    report = summarize(run, input_prices=prices)
    attribution = run / "attribution.md"
    if report["resolved"] is None or not attribution.exists():
        return None
    previous = historical.get(run.name, {})
    hit_rate = report["cache_hit_rate"] if report["input_cache_source"] == "request_usage" else (
        (report["vllm_prefix_cache"] or {}).get("hit_rate") or previous.get("reported_cache_hit_rate")
    )
    per_instance = report["per_instance"]
    outputs = {
        "n": report["n"], "graded": report["graded"], "grade_errors": report["grade_errors"],
        "resolved": report["resolved"], "exit_status": report["exit_status"],
        "attribution": _attribution(attribution),
        "mean_calls": report["api_calls"]["mean"],
        "mean_input": report["prompt_tokens"] / report["n"],
        "mean_uncached": report["mean_uncached_prompt_tokens"] if report["mean_uncached_prompt_tokens"] is not None
        else previous.get("mean_uncached_prompt_tokens"),
        "cache_hit_rate": hit_rate,
        "mean_input_usd": report["mean_estimated_input_cost_usd"]
        if report["mean_estimated_input_cost_usd"] is not None else previous.get("mean_estimated_input_cost_usd"),
        "mean_elapsed_s": report["mean_elapsed_s"]
        if report["mean_elapsed_s"] is not None else report["mean_observed_span_s"],
        "duration_source": "elapsed" if report["mean_elapsed_s"] is not None else "observed_span",
        "grade_error_ids": [i for i, row in per_instance.items() if row["grade_status"] == "error"],
        "scores": {i: int(row["resolved"] is True) for i, row in sorted(per_instance.items())},
        **_gate_and_compaction(run, per_instance),
    }
    return outputs


def _aggregate(rows):
    totals = [row["resolved"] for row in rows]
    report = {
        "replicates": len(rows), "resolved_each": totals,
        "resolved_mean": mean(totals), "resolved_sample_sd": stdev(totals) if len(rows) >= 2 else None,
    }
    for name in MEANS:
        values = [row[name] for row in rows if row[name] is not None]
        report[name] = mean(values) if values else None
    for name in ("exit_status", "attribution", "check_status", "gate_rejections", "fold_count_histogram"):
        totals = Counter()
        for row in rows:
            totals.update(row[name])
        report[name] = dict(totals)
    for name in ("gate_attempts", "rejected_instances", "rejected_and_resolved", *TRUNCATION_COUNTS):
        report[name] = sum(row[name] for row in rows)
    elapsed = sum(row["instances_elapsed_s"] for row in rows)
    report["gate_elapsed_fraction"] = (
        sum(row["gate_check_s"] + row["fingerprint_outside_gate_s"] for row in rows) / elapsed if elapsed else None
    )
    return report


def compare(root, prices, previous):
    historical = {
        name: previous[label] for label, name in (
            ("base", "local_qwen_base30"), ("base_r2", "local_qwen_base30_r2"),
            ("budget_check", "local_qwen_budget_check30"),
        ) if label in previous
    }
    runs, aggregates, scores = {}, {}, {}
    for config, names in RUNS.items():
        rows = {}
        score = Counter()
        complete = True
        ids = None
        for name in names:
            row = _run(root / name, prices, historical)
            if row is None:
                complete = False
                continue
            rows[name] = row
            current = set(row["scores"])
            if ids is not None and ids != current:
                raise ValueError(f"Registry differs between repetitions for {config}")
            ids = current
            score.update(row["scores"])
            complete &= len(current) == row["n"] and row["graded"] + row["grade_errors"] == row["n"]
        runs[config] = rows
        if rows:
            aggregates[config] = _aggregate(list(rows.values()))
        if complete:
            scores[config] = score
    pairs = {f"{a} vs {b}": paired_sign(scores, b, a) for a, b in PAIRS if a in scores and b in scores}
    conclusion = None
    if "full_v2" in scores and "budget_check" in scores:
        full, control = (aggregates[name] for name in ("full_v2", "budget_check"))
        conclusion = {
            "resolved_not_lower": full["resolved_mean"] >= control["resolved_mean"],
            "input_lower": full["mean_input"] < control["mean_input"],
            "uncached_not_higher": full["mean_uncached"] <= control["mean_uncached"]
            if full["mean_uncached"] is not None and control["mean_uncached"] is not None else None,
        }
    return {
        "runs": runs, "aggregates": aggregates, "paired_sign_test_by_instance": pairs,
        "conclusion": conclusion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--prices", type=Path, default=Path("configs/input_prices.yaml"))
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    prices = yaml.safe_load(args.prices.read_text(encoding="utf-8"))
    previous = json.loads(args.previous.read_text(encoding="utf-8"))["runs"] if args.previous else {}
    print(json.dumps(compare(args.runs, prices, previous), indent=2))


if __name__ == "__main__":
    main()
