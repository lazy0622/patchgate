"""Replay saved Qwen chat prompts and estimate adjacent-request prefix reuse."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean

from vca.truncation import request_usages
from vca.visibility import (
    WatermarkCompaction, _observations, first_line, is_verification, render_frozen_compaction,
)


BLOCK_SIZE = 1056
HIGH_WATERMARKS = (16000, 24000, 32000, 48000)
RECENT_ROUNDS = (6, 8, 12)
OUTPUT_LIMITS = (1024, 1536, 2048, 3072)


def prefix_hits(previous, current, block_size=BLOCK_SIZE):
    # vLLM needs the final prompt token even on a complete prefix hit.
    limit = min(len(previous), max(0, len(current) - 1))
    for index in range(0, limit - block_size + 1, block_size):
        end = index + block_size
        if previous[index:end] != current[index:end]:
            return index
    return limit // block_size * block_size


def _tokenizer(model_path, tools):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def tokenize(messages, template_options):
        conversation = []
        for message in messages:
            clean = {key: value for key, value in message.items() if key != "extra" and value is not None}
            if clean.get("reasoning_content"):
                clean["reasoning"] = clean["reasoning_content"]
            if clean.get("tool_calls"):
                clean["tool_calls"] = [
                    {**call, "function": {
                        **call["function"], "arguments": json.loads(call["function"]["arguments"]),
                    }}
                    if isinstance(call["function"]["arguments"], str) else call
                    for call in clean["tool_calls"]
                ]
            conversation.append(clean)
        return tokenizer.apply_chat_template(
            conversation, tools=tools, add_generation_prompt=True,
            tokenize=True, return_dict=False, **template_options,
        )

    return tokenize


def _requests(trajectory):
    messages = trajectory["messages"]
    step = 0
    for index, message in enumerate(messages):
        if usages := tuple(request_usages(message)):
            step += 1
            yield step, messages[:index], usages


def _legacy_prompt(messages, config):
    if config.get("visibility_ladder"):
        starts, observations = _observations(messages)
        batch = config["visibility_batch_rounds"]
        count = max(0, len(starts) - config["recent_rounds"]) // batch * batch
        if count:
            messages = messages.copy()
            for obs in observations:
                decision = obs.message["extra"].get("visibility")
                if obs.index < starts[count] and decision is not None:
                    messages[obs.index] = {**obs.message, "content": decision["content"]}
    if config.get("task_state") and messages[-1]["role"] == "tool":
        # The historical trajectory lacks the per-request transient footer.
        # Its first line marks where the mutable suffix starts losing reuse.
        messages = [
            *messages[:-1],
            {**messages[-1], "content": messages[-1]["content"] + "\nTask state | remaining steps: ?"},
        ]
    return messages


def _replayed_state(messages, config, step):
    _, observations = _observations(messages)
    last = next((obs for obs in reversed(observations) if is_verification(obs.command)), None)
    verification = "none recorded"
    if last is not None:
        tail = next((line.strip() for line in reversed(last.output.splitlines()) if line.strip()), "")
        verification = f"exit={last.returncode}; {first_line(last.command)}\n{tail}"
    steps = config.get("step_limit", 0)
    remaining = max(0, steps - step + 1) if steps else "unlimited"
    state = (
        f"\nTask state | remaining steps: {remaining}\nModified tracked files: unavailable"
        f"\nLatest verification: {verification}"
    )
    return (), state[:config.get("task_state_max_chars", 800)]


def replay(trajectory, tokenize, candidate=None):
    config = trajectory["info"]["config"]
    agent = config["agent"]
    options = config["model"].get("model_kwargs", {}).get("chat_template_kwargs", {})
    compaction = WatermarkCompaction(*candidate, agent.get("visibility_long_chars", 3000)) if candidate else None
    rows, previous = [], []
    for step, messages, usages in _requests(trajectory):
        if compaction is not None:
            rendered = compaction.render(
                messages, len(previous), step, lambda: _replayed_state(messages, agent, step),
            )
        elif agent.get("context_compaction_v2"):
            rendered = render_frozen_compaction(messages, step)
        else:
            rendered = _legacy_prompt(messages, agent)
        tokens = tokenize(rendered, options)
        for usage in usages:
            hits = prefix_hits(previous, tokens)
            actual_hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            rows.append({
                "step": step, "simulated_prompt": len(tokens), "simulated_hits": hits,
                "simulated_misses": len(tokens) - hits,
                "actual_prompt": usage.get("prompt_tokens"), "actual_hits": actual_hits,
                "completion": usage.get("completion_tokens"),
            })
            previous = tokens
    return {"requests": rows, "folds": len(compaction.events) if compaction is not None else None}


def summarize_replay(per_instance):
    rows = [row for instance in per_instance.values() for row in instance["requests"]]
    measured = [row for row in rows if row["actual_hits"] is not None and row["actual_prompt"] is not None]
    result = {
        "instances": len(per_instance), "requests": len(rows), "measured_requests": len(measured),
        **{key: sum(row[key] for row in rows) for key in ("simulated_prompt", "simulated_hits", "simulated_misses")},
    }
    if measured:
        actual_misses = sum(row["actual_prompt"] - row["actual_hits"] for row in measured)
        # Keep actual prompt lengths fixed to isolate cache-prediction error.
        predicted_misses = sum(row["actual_prompt"] - row["simulated_hits"] for row in measured)
        result.update(
            exact_prompt_requests=sum(row["simulated_prompt"] == row["actual_prompt"] for row in measured),
            mean_absolute_prompt_error=mean(abs(row["simulated_prompt"] - row["actual_prompt"]) for row in measured),
            exact_hit_requests=sum(row["simulated_hits"] == row["actual_hits"] for row in measured),
            mean_absolute_hit_error=mean(abs(row["simulated_hits"] - row["actual_hits"]) for row in measured),
            actual_misses=actual_misses, predicted_misses_at_actual_prompt_size=predicted_misses,
            relative_miss_error=(predicted_misses - actual_misses) / actual_misses if actual_misses else None,
        )
    return result


def simulate_run(run, tokenize, candidate=None):
    instances = {}
    for path in sorted(run.glob("*/*.traj.json")):
        trajectory = json.loads(path.read_text(encoding="utf-8"))
        if not trajectory["messages"] or "config" not in trajectory["info"]:
            continue
        instances[path.parent.name] = replay(trajectory, tokenize, candidate)
    if not instances:
        raise ValueError(f"No usable trajectories in {run}")
    return {"summary": summarize_replay(instances), "per_instance": instances}


def tune(run, tokenize):
    control = simulate_run(run, tokenize)
    baseline = control["summary"]
    if not baseline["measured_requests"] or baseline["instances"] < 1:
        raise ValueError("Development control needs actual cache usage before tuning")
    completions = sorted(
        row["completion"] for instance in control["per_instance"].values()
        for row in instance["requests"] if row["completion"] is not None
    )
    p95 = completions[math.ceil(len(completions) * 0.95) - 1]
    candidates = []
    for watermark, recent in product(HIGH_WATERMARKS, RECENT_ROUNDS):
        result = simulate_run(run, tokenize, (watermark, recent))
        row = {key: result["summary"][key] for key in ("simulated_prompt", "simulated_misses")}
        row.update(high_watermark=watermark, recent_rounds=recent,
                   folds=sum(item["folds"] for item in result["per_instance"].values()))
        candidates.append(row)
    eligible = [
        row for row in candidates if row["simulated_misses"] <= baseline["simulated_misses"]
        and row["simulated_prompt"] < baseline["simulated_prompt"]
    ]
    if eligible:
        best = min(eligible, key=lambda row: (row["simulated_prompt"], row["simulated_misses"], -row["recent_rounds"]))
    else:
        best = min(candidates, key=lambda row: (row["simulated_misses"], row["simulated_prompt"], -row["recent_rounds"]))
    return {
        "block_size": BLOCK_SIZE, "control": baseline, "candidates": candidates,
        "selection": "lowest input under control misses" if eligible else "lowest misses across candidates",
        "selected": best, "output_cap_candidates": OUTPUT_LIMITS, "development_completion_p95": p95,
        "step_output_tokens": next((cap for cap in OUTPUT_LIMITS if cap >= p95), OUTPUT_LIMITS[-1]),
        "gate_smoke_timeout_s": 60,
        "replay_limitations": "Fixed model decisions; transient v1 task state and development file lists approximated.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--tool-schema", type=Path, help="Use an exported tools JSON list in a tokenizer-only environment")
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    if args.tune and len(args.runs) != 1:
        parser.error("--tune requires one development control run")
    if args.tool_schema:
        tools = json.loads(args.tool_schema.read_text(encoding="utf-8"))
    else:
        from minisweagent.models.utils.actions_toolcall import BASH_TOOL

        tools = [BASH_TOOL]
    tokenize = _tokenizer(args.model_path, tools)
    result = tune(args.runs[0], tokenize) if args.tune else {
        run.name: simulate_run(run, tokenize) for run in args.runs
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
