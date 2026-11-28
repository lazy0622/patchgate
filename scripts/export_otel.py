"""Convert one recorded agent trajectory to an OTLP/JSON trace."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


MODEL = "qwen3.6-35b-a3b"
GATE_CHECKS = ("worktree_diff", "test_edits", "verification", "smoke")


def recorded_steps(trajectory):
    """Group model replies (including format interrupts) and their tool observations."""
    steps = []
    for message in trajectory["messages"]:
        extra = message.get("extra") or {}
        role = message["role"]
        if role == "assistant" or extra.get("response") or extra.get("truncation_retry"):
            steps.append((message, []))
        elif role == "tool" and steps:
            steps[-1][1].append(message)
    return steps


def requests(message):
    extra = message.get("extra") or {}
    retry = extra.get("truncation_retry") or {}
    result = []
    if retry:
        result.append((retry["first_usage"], "first"))
    response = extra.get("response") or {}
    if response:
        result.append((response.get("usage") or {}, "retry" if retry else None))
    return result


def _attribute(key, value):
    if isinstance(value, bool):
        field = "boolValue"
    elif isinstance(value, int):
        field, value = "intValue", str(value)
    else:
        field = "stringValue"
    return {"key": key, "value": {field: value}}


def _nanoseconds(seconds):
    return round(seconds * 1_000_000_000)


def build_otlp(trajectory, recording):
    """Build one trace per recorded instance and configuration/round."""
    info = trajectory["info"]
    instance = trajectory["instance_id"]
    trace_id = hashlib.sha256(f"{recording}/{instance}".encode()).hexdigest()[:32]
    gates = defaultdict(list)
    for event in (info.get("submit_gate") or {}).get("events", []):
        gates[event["step"]].append(event)
    compactions = {event["step"]: event for event in info.get("compaction_v2", [])}
    steps = recorded_steps(trajectory)
    spans = []

    def span(name, start, end, attributes, kind=1):
        span_id = f"{len(spans) + 1:016x}"
        row = {
            "traceId": trace_id, "spanId": span_id, "name": name, "kind": kind,
            "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
            "attributes": [_attribute("gen_ai.operation.name", name), *(
                _attribute(key, value) for key, value in attributes.items() if value is not None
            )],
        }
        if spans:
            row["parentSpanId"] = spans[0]["spanId"]
        spans.append(row)

    times = [
        _nanoseconds(timestamp)
        for message in trajectory["messages"]
        if (timestamp := (message.get("extra") or {}).get("timestamp")) is not None
    ]
    if not times:
        raise ValueError("Trajectory has no recorded timestamps")
    root = min(times)
    span("invoke_agent", root, max(times), {
        "vca.instance_id": instance,
        "vca.recording": recording,
        "vca.timing": "Point spans represent operations with only one recorded timestamp.",
    })

    last_end = root
    for step, (message, observations) in enumerate(steps, 1):
        extra = message["extra"]
        retry = extra.get("truncation_retry") or {}
        end = _nanoseconds(extra["timestamp"]) if extra.get("timestamp") is not None else last_end
        recorded_requests = requests(message)
        for attempt_index, (usage, attempt) in enumerate(recorded_requests):
            request_end = end
            duration = 0
            if attempt:
                duration = _nanoseconds(retry.get(f"{attempt}_elapsed_s") or 0)
                if attempt == "first":
                    request_end -= _nanoseconds(retry.get("retry_elapsed_s") or 0)
            request_start = request_end - duration
            event = compactions.get(step) if attempt_index == 0 else None
            span("chat", request_start, request_end, {
                "gen_ai.request.model": MODEL,
                "gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
                "gen_ai.usage.output_tokens": usage.get("completion_tokens"),
                "gen_ai.usage.cache_read.input_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "vca.step": step,
                "vca.compaction": True if event else None,
                "vca.compaction.saved_chars": event["saved_chars"] if event else None,
                "vca.truncation_retry": True if attempt else None,
                "vca.truncation_retry.attempt": attempt,
                "vca.truncation_retry.retry_truncated": retry.get("retry_truncated") if attempt == "retry" else None,
            }, kind=3)
        last_end = end
        for observation in observations:
            tool = observation["extra"]
            if tool.get("exception_info") == "action was not executed":
                continue
            at = _nanoseconds(tool["timestamp"]) if tool.get("timestamp") is not None else last_end
            span("execute_tool", at, at, {
                "gen_ai.tool.name": "bash", "vca.step": step, "vca.tool.returncode": tool.get("returncode"),
            })
            last_end = at

        # A successful submit raises an exit instead of producing a tool observation.
        actions = extra.get("actions") or []
        if step == len(steps) and info.get("exit_status") == "Submitted" and len(actions) > len(observations):
            span("execute_tool", last_end, last_end, {"gen_ai.tool.name": "bash", "vca.step": step})
        for gate in gates[step]:
            span("execute_tool", last_end, last_end, {
                "gen_ai.tool.name": "submit_gate",
                "vca.step": step,
                "vca.gate": gate["decision"],
                "vca.gate.reasons": ",".join(reason for reason in gate["reasons"] if reason in GATE_CHECKS),
                "vca.gate.bypass": gate.get("bypass"),
                **{f"vca.gate.{name}": gate["checks"][name]["status"] for name in GATE_CHECKS if name in gate["checks"]},
            })

    spans[0]["startTimeUnixNano"] = min((s["startTimeUnixNano"] for s in spans), key=int)
    spans[0]["endTimeUnixNano"] = max((s["endTimeUnixNano"] for s in spans), key=int)
    return {"resourceSpans": [{
        "resource": {"attributes": [_attribute("service.name", "verified-coding-agent")]},
        "scopeSpans": [{"scope": {"name": "vca.recorded_trace"}, "spans": spans}],
    }]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trajectory = json.loads(args.trajectory.read_bytes())
    trajectory.setdefault("instance_id", args.trajectory.parent.name)
    payload = build_otlp(trajectory, args.trajectory.parent.parent.name)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
