"""Summarize official scores, exit statuses, token usage and costs from run artifacts."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

import yaml

from vca.eval.grade import patch_digest
from vca.truncation import request_usages

UNCACHED_INPUT_PRICE = 1.32e-6
CACHED_INPUT_PRICE = 4.4e-8
OUTPUT_PRICE = 3.96e-6


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _prefix_cache(run_dir: Path) -> dict | None:
    samples = []
    for label in ("before", "after"):
        path = run_dir / f"vllm_metrics_{label}.txt"
        if not path.exists():
            return None
        counters = Counter()
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(
                r"vllm:prefix_cache_(queries|hits)_total(?:\{[^}]*\})?\s+(\S+)(?:\s+\S+)?", line,
            )
            if match:
                counters[match[1]] += int(float(match[2]))
        if counters.keys() != {"queries", "hits"}:
            return None
        samples.append(counters)
    queries, hits = (samples[1][key] - samples[0][key] for key in ("queries", "hits"))
    if not 0 <= hits <= queries or not queries:
        return None
    return {"queries": queries, "hits": hits, "hit_rate": hits / queries}


def _input_cost(cached, uncached, prices):
    if prices is None or cached is None or uncached is None:
        return None
    return (cached * prices["cached_per_million"] + uncached * prices["uncached_per_million"]) / 1_000_000


def summarize(run_dir: Path, *, input_prices: dict | None = None) -> dict:
    preds = _load(run_dir / "preds.json") or {}
    meta = _load(run_dir / "run_meta.json") or {}
    # 分母固定为登记的题数；没跑完或没评分的题按未解决计，并单独报覆盖情况
    registered = meta.get("registry_ids")
    ids = set(registered) if registered is not None else set(preds)
    if not ids and registered is None:  # 没有登记表也没有 preds.json 的旧目录：按轨迹目录计
        ids = {path.parent.name for path in run_dir.glob("*/*.traj.json")}

    raw_grades = _load(run_dir / "grade.json")
    grades = None
    if raw_grades is not None:
        # 只采信补丁摘要和当前预测一致的成绩；重跑后补丁变了，旧成绩作废
        grades = {
            i: g for i, g in raw_grades.items()
            if i in ids and i in preds and g.get("patch_sha256") == patch_digest(preds[i].get("model_patch"))
        }

    exits = Counter()
    calls = []
    prompt_tokens = cached_tokens = completion_tokens = 0
    cost_litellm = 0.0
    recounted = (_load(run_dir / "prompt_token_recount.json") or {}).get("instances", {})
    per_instance = {}
    usage_calls = cache_details_calls = 0
    levels, sources = Counter(), Counter()
    judge_calls = judge_failures = judge_tokens = judge_peak = 0
    judge_elapsed = 0.0
    judge_devices = {}
    for path in sorted(run_dir.glob("*/*.traj.json")):
        if path.parent.name not in ids:
            continue
        trajectory = path.read_bytes()
        traj = json.loads(trajectory)
        info = traj.get("info") or {}
        stats = info.get("model_stats") or {}
        exit_status = info.get("exit_status") or "Unknown"
        exits[exit_status] += 1
        n_calls = stats.get("api_calls", info.get("api_calls")) or 0
        calls.append(n_calls)
        cost_litellm += stats.get("instance_cost", info.get("instance_cost")) or 0
        input_tokens = output_tokens = 0
        instance_cached = instance_usage_calls = instance_cache_calls = 0
        timestamps = []
        for message in traj.get("messages", []):
            extra = message.get("extra") or {}
            if isinstance(extra.get("timestamp"), (int, float)):
                timestamps.append(extra["timestamp"])
            for usage in request_usages(message):
                if usage.get("prompt_tokens") is not None:
                    usage_calls += 1
                    instance_usage_calls += 1
                input_tokens += usage.get("prompt_tokens") or 0
                output_tokens += usage.get("completion_tokens") or 0
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cache_details_calls += 1
                    instance_cache_calls += 1
                instance_cached += details.get("cached_tokens") or 0
        cached_tokens += instance_cached
        cache_known = instance_usage_calls == instance_cache_calls == n_calls
        instance_uncached = input_tokens - instance_cached if cache_known else None
        visibility = info.get("visibility") or {}
        levels.update(visibility.get("levels", {}))
        sources.update(visibility.get("sources", {}))
        judge_calls += visibility.get("judge_calls", 0)
        judge_failures += visibility.get("judge_failures", 0)
        judge_tokens += visibility.get("judge_input_tokens", 0)
        judge_elapsed += visibility.get("judge_total_elapsed_s", 0)
        judge_peak = max(judge_peak, visibility.get("judge_peak_gpu_mib", 0))
        for device, stats in visibility.get("judge_devices", {}).items():
            total = judge_devices.setdefault(device, {
                "calls": 0, "failures": 0, "total_elapsed_s": 0.0, "input_tokens": 0, "peak_gpu_mib": 0,
            })
            for key in ("calls", "failures", "total_elapsed_s", "input_tokens"):
                total[key] += stats[key]
            total["peak_gpu_mib"] = max(total["peak_gpu_mib"], stats["peak_gpu_mib"])

        reported = info.get("prompt_token_counts")
        replay = recounted.get(path.parent.name)
        if replay and replay["trajectory_sha256"] == hashlib.sha256(trajectory).hexdigest():
            reported = replay["counts"]
        if reported is None:
            before, after = input_tokens, input_tokens
        else:
            before, after = [
                sum(row[key] for row in reported)
                if len(reported) == n_calls and all(row.get(key) is not None for row in reported) else None
                for key in ("before", "after")
            ]
        final = grades.get(path.parent.name) if grades is not None else None
        elapsed = info.get("elapsed_s")
        per_instance[path.parent.name] = {
            "exit_status": exit_status, "api_calls": n_calls,
            "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
            "cached_prompt_tokens": instance_cached if cache_known else None,
            "uncached_prompt_tokens": instance_uncached,
            "estimated_input_cost_usd": _input_cost(
                instance_cached if cache_known else None, instance_uncached, input_prices,
            ),
            "visibility": visibility or None,
            "prompt_tokens_before_compression": before, "prompt_tokens_after_compression": after,
            "elapsed_s": elapsed,
            "observed_span_s": max(timestamps) - min(timestamps) if len(timestamps) >= 2 else None,
            "fallback_submit": bool(info.get("fallback_submit")),
            "fallback_reason": info.get("fallback_reason"),
            "submit_repaired": bool(info.get("submit_repaired")),
            "submit_repair_reason": info.get("submit_repair_reason"),
            "submit_check_reason": info.get("submit_check_reason"),
            "submit_check_error": info.get("submit_check_error"),
            "resolved": bool(final.get("resolved")) if final is not None else None,
            "grade_status": final.get("status") if final is not None else None,
        }
        prompt_tokens += input_tokens
        completion_tokens += output_tokens

    n = len(ids)
    if n > len(calls):
        exits["NotRun"] += n - len(calls)
    resolved = sum(bool(item.get("resolved")) for item in grades.values()) if grades is not None else None
    # 评分出错的题不算“已评”，单独计数；它们在分母里按未解决计
    grade_errors = sum(g.get("status") == "error" for g in grades.values()) if grades is not None else 0
    graded = (len(grades) - grade_errors) if grades is not None else 0
    durations = [row["elapsed_s"] for row in per_instance.values() if row["elapsed_s"] is not None]
    spans = [row["observed_span_s"] for row in per_instance.values() if row["observed_span_s"] is not None]
    fallbacks = [row for row in per_instance.values() if row["fallback_submit"]]
    repaired = [row for row in per_instance.values() if row["submit_repaired"]]
    prefix = _prefix_cache(run_dir)
    if all(row["cached_prompt_tokens"] is not None for row in per_instance.values()) and per_instance:
        price_cached, price_uncached = cached_tokens, prompt_tokens - cached_tokens
        cache_source = "request_usage"
    elif prefix:
        price_cached, price_uncached = prefix["hits"], prefix["queries"] - prefix["hits"]
        cache_source = "vllm_counters"
    else:
        price_cached = price_uncached = cache_source = None
    estimated = _input_cost(price_cached, price_uncached, input_prices)
    for stats in judge_devices.values():
        stats["mean_elapsed_s"] = stats["total_elapsed_s"] / stats["calls"]
    return {
        "n": n,
        "graded": graded,
        "grade_errors": grade_errors,
        "partial": graded < n,
        "resolved": resolved,
        "resolve_rate": (resolved / n if n else 0.0) if resolved is not None else None,
        "exit_status": dict(sorted(exits.items())),
        "api_calls": {"mean": mean(calls) if calls else 0.0, "median": median(calls) if calls else 0.0},
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "cache_hit_rate": cached_tokens / prompt_tokens if prompt_tokens else 0.0,
        "usage_calls": usage_calls,
        "cache_details_calls": cache_details_calls,
        "vllm_prefix_cache": prefix,
        "input_cache_source": cache_source,
        "mean_uncached_prompt_tokens": price_uncached / n if n and price_uncached is not None else None,
        "mean_estimated_input_cost_usd": estimated / n if n and estimated is not None else None,
        "visibility": {
            "levels": dict(levels), "sources": dict(sources),
            "judge_calls": judge_calls, "judge_failures": judge_failures,
            "judge_mean_elapsed_s": judge_elapsed / judge_calls if judge_calls else None,
            "judge_input_tokens": judge_tokens, "judge_peak_gpu_mib": judge_peak,
            "judge_devices": judge_devices,
        },
        "mean_elapsed_s": mean(durations) if durations else None,
        "mean_observed_span_s": mean(spans) if spans else None,
        "fallback_submissions": len(fallbacks),
        "fallback_resolved": sum(row["resolved"] is True for row in fallbacks),
        "submit_repairs": len(repaired),
        "submit_repairs_resolved": sum(row["resolved"] is True for row in repaired),
        "per_instance": per_instance,
        "cost_litellm": cost_litellm,
        "cost_list_price": (
            (prompt_tokens - cached_tokens) * UNCACHED_INPUT_PRICE
            + cached_tokens * CACHED_INPUT_PRICE
            + completion_tokens * OUTPUT_PRICE
        ),
    }


def _format_row(summary: dict) -> list[str]:
    calls = summary["api_calls"]
    resolved, rate = summary["resolved"], summary["resolve_rate"]
    exits = ", ".join(f"{status} {count}" for status, count in summary["exit_status"].items())
    prefix = summary["vllm_prefix_cache"]
    return [
        str(summary["n"]),
        "未评分" if resolved is None else f"{resolved}（已评 {summary['graded']}/{summary['n']}，评分出错 {summary['grade_errors']}）",
        "未评分" if rate is None else f"{rate:.1%}",
        exits or "—",
        f"{calls['mean']:.1f} / {calls['median']:.1f}",
        f"{summary['prompt_tokens']:,}",
        f"{summary['cached_tokens']:,}",
        f"{summary['completion_tokens']:,}",
        f"{prefix['hit_rate']:.1%}" if prefix else (
            f"{summary['cache_hit_rate']:.1%}" if summary["cache_details_calls"] else "未记录"
        ),
        f"${summary['cost_litellm']:.6f}",
        f"${summary['cost_list_price']:.6f}",
    ]


def compare(run_dirs: list[Path]) -> str:
    metrics = (
        "题数", "解决数", "解决率", "退出状态", "调用次数（均值 / 中位数）",
        "输入 token", "缓存 token", "输出 token", "缓存命中率", "LiteLLM 费用", "固定单价费用",
    )
    columns = [_format_row(summarize(path)) for path in run_dirs]
    table = [
        ["指标", *(str(path).replace("|", r"\|") for path in run_dirs)],
        ["---", *(["---:"] * len(run_dirs))],
        *([metric, *values] for metric, values in zip(metrics, zip(*columns))),
    ]
    return "\n".join("| " + " | ".join(row) + " |" for row in table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--input-prices", type=Path)
    args = parser.parse_args()
    if args.markdown:
        print(compare(args.run_dirs))
    else:
        prices = yaml.safe_load(args.input_prices.read_text(encoding="utf-8")) if args.input_prices else None
        summaries = {str(path): summarize(path, input_prices=prices) for path in args.run_dirs}
        print(json.dumps(next(iter(summaries.values())) if len(summaries) == 1 else summaries, indent=2))


if __name__ == "__main__":
    main()
