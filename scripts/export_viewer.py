"""Export the graded eval30 recordings as a size-limited public replay."""

import argparse
import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from check_public import has_known_key, load_known_keys
from export_otel import GATE_CHECKS, build_otlp, recorded_steps, requests


ROOT = Path(__file__).resolve().parents[1]
MAX_DATA_BYTES = 5_000_000
MAX_DIFF_BYTES = 6 * 1024
CONFIGS = {
    "base": ("无控制层基线 Agent", ("base30", "base30_r2", "base30_r3")),
    "budget_check": ("加入预算提醒、到期兜底提交和 diff 校验修复。", (
        "budget_check30", "budget_check30_r2", "budget_check30_r3",
    )),
    "gate": ("在 budget_check 上加入提交门控、输出限长与截断提示。", (
        "gate30_r1", "gate30_r2", "gate30_r3",
    )),
    "full_v2": ("在 gate 基础上，输入超过 48k token 时自动折叠历史观察（长上下文压缩）。", (
        "full_v230_r1", "full_v230_r2", "full_v230_r3",
    )),
    "gate_v3": ("在 gate 上加入一次最多 4096 token 的截断重试。", (
        "gate_v330_r1", "gate_v330_r2", "gate_v330_r3",
    )),
}
INSTANCE = r"[\w.-]+__[\w.-]+-\d+"
ATTRIBUTION_ROW = re.compile(rf"^\| ({INSTANCE}) \| ([A-Z_]+) \|", re.M)
PUBLIC_PATTERNS = {
    "server path": re.compile(r"""(?i)(?<![\w/])(?:(?:[a-z]:[\\/]|\\\\|/(?:storage|home|root|run/user|mnt|srv|var|tmp|private|users|app|workspace|workspaces|opt|usr|etc|dev|proc|sys)/)[^\s"'<>,;)\]}]+)"""),
    "server user or host": re.compile(r"(?i)\bwang[-_]daiyuan\b"),
    "network address": re.compile(r"""(?i)(?:\b[a-z][a-z0-9+.-]*://|\b[\w.-]+@)(?!<server>)[\w.-]+(?::\d+)?|\b(?:\d{1,3}\.){3}\d{1,3}\b|\b[\w.-]+\.(?:internal|local|lan|cluster\.local)\b"""),
    "environment file": re.compile(r"(?i)(?<![\w-])\.env(?:\.[\w.-]+|rc)?(?![\w-])"),
    "secret assignment": re.compile(
        r"""(?ix)\b[\w-]*(?:api[_-]?key|access[_-]?key|secret|token|password|passwd|credential|private[_-]?key|database[_-]?url|authorization|cookie)[\w-]*["']?\s*[:=]\s*(?!<redacted>)(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}\])]+)"""
    ),
    "credential literal": re.compile(
        r"(?i)\b(?:sk-[\w-]{12,}|(?:gh[pousr]_|github_pat_|hf_|glpat-|xox[baprs]-)[\w-]{12,}|"
        r"(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[\w-]+\.[\w-]+\.[\w-]+)\b"
        r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:Bearer|Basic) [a-z0-9+/=_-]{8,}"
    ),
}
ENV_COMMAND = re.compile(
    r"(?im)(?:^|[;&|(])\s*(?:(?:sudo|command|builtin)\s+)*(?:[\w./-]+/)?"
    r"(?:(?:printenv|env|set|export|hostname(?:ctl)?|whoami)\b|uname\s+-[an]\b)"
    r"|/(?:proc/\S+/environ|\.ssh/|\.aws/)|\.(?:netrc|npmrc|pypirc|git-credentials)\b|\bcredentials\b"
    r"|\$(?:\{)?[a-z_0-9]*(?:key|token|secret|password|credential)[a-z_0-9]*"
    r"|\b(?:os\.environ|process\.env|Get-ChildItem\s+Env:)\b"
)
PRIVATE_BLOCK = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)")
REDACTED = "<redacted>"
OMITTED_OBSERVATION = "已省略（可能含环境变量）"


def sanitize(value, marker=None):
    """Redact before taking excerpts, including credentials that cross excerpt boundaries."""
    value = PRIVATE_BLOCK.sub(marker or REDACTED, value)
    for key, pattern in PUBLIC_PATTERNS.items():
        replacement = "<server>" if key in ("server path", "server user or host", "network address") else REDACTED
        value = pattern.sub(marker or replacement, value)
    return value


def scan_public(value, known_keys=()):
    """Inspect unpacked JSON strings, including every OTLP attribute."""
    if isinstance(value, dict):
        for key, item in value.items():
            scan_public(key, known_keys)
            scan_public(item, known_keys)
    elif isinstance(value, list):
        for item in value:
            scan_public(item, known_keys)
    elif isinstance(value, str):
        if has_known_key(value, known_keys):
            raise ValueError("Public export contains a known credential")
        for name, pattern in PUBLIC_PATTERNS.items():
            if pattern.search(value):
                raise ValueError(f"Public export contains a {name} pattern")


def _excerpt(value):
    return value if len(value) <= 800 else f"{value[:400]}\n…（中间已省略）…\n{value[-400:]}"


def _diff(value):
    chunks = re.split(r"(?m)(?=^diff --git )", value or "")
    clean = sanitize("".join(
        "[已隐去环境或凭据文件的补丁]\n"
        if chunk and (PUBLIC_PATTERNS["environment file"].search(chunk.partition("\n")[0])
                      or ENV_COMMAND.search(chunk.partition("\n")[0]))
        else chunk for chunk in chunks
    )).encode()
    if len(clean) <= MAX_DIFF_BYTES:
        return clean.decode()
    marker = "\n…（补丁已截短）…"
    return sanitize(clean[:MAX_DIFF_BYTES - len(marker.encode())].decode(errors="ignore"), "…") + marker


def _tool(command, observation):
    extra = observation.get("extra") or {}
    output = extra.get("raw_output", observation.get("content") or "")
    command = command or ""
    if ENV_COMMAND.search(command) or PUBLIC_PATTERNS["environment file"].search(command):
        command, output = REDACTED, OMITTED_OBSERVATION
    clean = sanitize(command)
    visibility = (extra.get("compaction_v2") or extra.get("visibility") or {})
    result = {
        "command": sanitize(clean[:299], "…") + "…" if len(clean) > 300 else clean,
        "observation": sanitize(_excerpt(sanitize(output or "")), "…"),
    }
    if observation:
        result["visibility"] = visibility.get("level", "full")
        if visibility.get("step") is not None:
            result["foldedAt"] = visibility["step"]
    return result


def _usage(values, attempt):
    prompt = values.get("prompt_tokens")
    cached = (values.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "prompt": prompt, "cached": cached,
        "missed": prompt - cached if prompt is not None and cached is not None else None,
        **({"attempt": attempt} if attempt else {}),
    }


def compact_trace(trajectory, grade, attribution):
    info = trajectory["info"]
    events = defaultdict(list)
    for event in (info.get("submit_gate") or {}).get("events", []):
        events[event["step"]].append({
            "kind": "gate", "decision": event["decision"], "bypass": sanitize(event.get("bypass") or ""),
            "reasons": [reason for reason in event["reasons"] if reason in GATE_CHECKS],
            "checks": {
                key: sanitize(check["status"]) for key, check in event["checks"].items() if key in GATE_CHECKS
            },
        })
    for event in info.get("compaction_v2", []):
        events[event["step"]].append({
            "kind": "compaction", "savedChars": event["saved_chars"],
            "rewritten": event["rewritten_observations"],
        })

    rows = []
    for step, (message, observations) in enumerate(recorded_steps(trajectory), 1):
        extra = message["extra"]
        actions = extra.get("actions") or []
        row_events = events[step]
        footer = next((
            obs["extra"]["budget_footer"].strip() for obs in observations
            if "Verify your changes now" in obs["extra"].get("budget_footer", "")
        ), None)
        if footer:
            row_events.append({"kind": "budget", "detail": sanitize(footer)})
        if retry := extra.get("truncation_retry"):
            row_events.append({"kind": "truncation_retry", "truncated": retry.get("retry_truncated")})
        rows.append({
            "tools": [
                _tool(actions[i].get("command") if i < len(actions) else "", observations[i] if i < len(observations) else {})
                for i in range(max(len(actions), len(observations)))
            ],
            "events": row_events,
            "requests": [_usage(usage, attempt) for usage, attempt in requests(message)],
        })

    final_events = []
    for flag, kind, reason in (
        ("fallback_submit", "fallback", "fallback_reason"),
        ("submit_repaired", "diff_repair", "submit_repair_reason"),
    ):
        if info.get(flag):
            final_events.append({"kind": kind, "reason": sanitize(info.get(reason) or "")})
    if rows:
        rows[-1]["events"].extend(final_events)
    return {
        "steps": rows,
        "exit": sanitize(info.get("exit_status") or "Unknown"),
        "diff": _diff(info.get("submission")),
        "grade": {
            "resolved": grade["resolved"], "status": sanitize(grade["status"]),
            "reason": sanitize(grade.get("failure_reason") or ""),
            **{key: [sanitize(test) for test in grade.get(key, [])] for key in ("f2p_failed", "p2p_failed")},
        },
        "attribution": attribution,
    }


def _read(path):
    return json.loads(path.read_bytes())


def _payload(value, compress=False, known_keys=()):
    scan_public(value, known_keys)
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return gzip.compress(data, mtime=0) if compress else data


def _dates(trajectory):
    tz = timezone(timedelta(hours=8))
    return {
        datetime.fromtimestamp(timestamp, tz).date().isoformat()
        for message in trajectory["messages"]
        if (timestamp := (message.get("extra") or {}).get("timestamp")) is not None
    }


def _events(trace, kind):
    return [event for step in trace["steps"] for event in step["events"] if event["kind"] == kind]


def _featured(traces):
    examples = (
        ("门控驳回后修对", "sphinx-doc__sphinx-8551", "base-r3", "gate-r3"),
        ("无效 diff 经校验修复", "django__django-13109", "base-r2", "budget_check-r2"),
        ("步数耗尽与预算提醒", "pydata__xarray-6721", "base-r2", "budget_check-r2"),
        ("触发观察折叠", "sphinx-doc__sphinx-9591", "base-r2", "full_v2-r2"),
        ("门控通过但官方判错", "django__django-14631", "base-r2", "gate-r2"),
    )
    featured = []
    for label, instance, left, right in examples:
        base, other = traces[instance][left], traces[instance][right]
        gates = _events(other, "gate")
        first_pass = next((i for i, e in enumerate(gates) if e["decision"] == "allowed" and not e["bypass"]), None)
        checks = {
            "门控驳回后修对": (
                other["grade"]["resolved"] and first_pass is not None
                and any(e["decision"] == "rejected" for e in gates[:first_pass])
            ),
            "无效 diff 经校验修复": (
                base["attribution"] == "INVALID_PATCH" and base["grade"]["reason"] == "patch_apply_failed"
                and other["grade"]["resolved"] and bool(_events(other, "diff_repair"))
            ),
            "步数耗尽与预算提醒": (
                base["exit"] == "LimitsExceeded" and not base["diff"] and other["exit"] == "Submitted"
                and other["grade"]["resolved"] and bool(_events(other, "budget"))
            ),
            "触发观察折叠": bool(_events(other, "compaction")),
            "门控通过但官方判错": (
                first_pass is not None and not other["grade"]["resolved"] and bool(other["grade"]["f2p_failed"])
            ),
        }
        if not checks[label]:
            raise ValueError(f"Recording no longer demonstrates: {label}")
        featured.append({"label": label, "instance": instance, "left": left, "right": right})

    candidates = [
        (instance, key, trace) for instance, variants in traces.items() for key, trace in variants.items()
        if key.startswith("gate_v3-") and _events(trace, "truncation_retry")
    ]
    if candidates:
        def outcome(item):
            trace = item[2]
            return any(e["truncated"] is False for e in _events(trace, "truncation_retry")), trace["grade"]["resolved"]

        instance, key, _ = max(candidates, key=outcome)
        featured.append({"label": "截断后重试", "instance": instance, "left": "base-r2", "right": key})
    return featured


def export(root, output):
    known_keys = load_known_keys()
    instances = _read(root / "benchmarks/eval30.json")["ids"]
    if len(set(instances)) != 30 or any(not re.fullmatch(INSTANCE, i) for i in instances):
        raise ValueError("Expected the 30 registered eval30 instances")
    runs = root / "runs"
    traces = {i: {} for i in instances}
    otlp = {i: {} for i in instances}
    groups = {}
    dates = set()
    for config, (description, names) in CONFIGS.items():
        parent = runs / "gatev3_20261128" if config == "gate_v3" else runs
        directories = [parent / f"local_qwen_{name}" for name in names]
        if config == "gate_v3" and not all(
            all((d / filename).is_file() for filename in ("grade.json", "attribution.md"))
            and all((d / i / f"{i}.traj.json").is_file() for i in instances)
            for d in directories
        ):
            continue
        counts, failures, format_reassigned = [], Counter(), Counter()
        for round_, directory in enumerate(directories, 1):
            grades = _read(directory / "grade.json")
            labels = dict(ATTRIBUTION_ROW.findall((directory / "attribution.md").read_text(encoding="utf-8")))
            counts.append(sum(grades[i]["resolved"] is True for i in instances))
            for instance in instances:
                trajectory = _read(directory / instance / f"{instance}.traj.json")
                trajectory["instance_id"] = instance
                dates.update(_dates(trajectory))
                grade = grades[instance]
                label = labels[instance]
                if trajectory["info"]["exit_status"] == "RepeatedFormatError" and not grade["resolved"] and label not in ("FORMAT_ERROR", "UNCLASSIFIED"):
                    format_reassigned[label] += 1
                    label = "FORMAT_ERROR"
                if not grade["resolved"]:
                    failures[label] += 1
                if config == "base" and round_ == 1:
                    continue
                key = f"{config}-r{round_}"
                traces[instance][key] = compact_trace(trajectory, grade, label)
                otlp[instance][key] = build_otlp(trajectory, key)
        groups[config] = {
            "description": description, "counts": counts, "mean": round(statistics.mean(counts), 2),
            "sd": round(statistics.stdev(counts), 2), "failures": dict(failures),
            "formatReassigned": dict(format_reassigned),
        }

    files = {"index.json": _payload({
        "instances": instances, "groups": groups, "dates": sorted(dates), "featured": _featured(traces),
    }, known_keys=known_keys)}
    for instance in instances:
        files[f"traces/{instance}.json.gz"] = _payload(traces[instance], compress=True, known_keys=known_keys)
        files[f"otel/{instance}.json.gz"] = _payload(otlp[instance], compress=True, known_keys=known_keys)
    total = sum(map(len, files.values()))
    if total > MAX_DATA_BYTES:
        raise ValueError(f"Public export is {total:,} bytes; limit is {MAX_DATA_BYTES:,}")

    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "docs/data"
    size = export(args.root, output)
    print(f"Viewer data: {size:,} bytes. Redaction scan passed.")


if __name__ == "__main__":
    main()
