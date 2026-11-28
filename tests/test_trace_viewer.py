import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import check_public
    import export_otel
    import export_viewer
finally:
    sys.path.pop(0)


DATA = ROOT / "docs/data"


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def test_public_payloads_fit_and_pass_redaction_scan():
    files = list(DATA.rglob("*.*"))
    index = load(DATA / "index.json")
    assert len(index["instances"]) == 30
    assert len(files) == 1 + 2 * len(index["instances"])
    assert sum(path.stat().st_size for path in files) <= export_viewer.MAX_DATA_BYTES
    expected = {
        f"{name}-r{round_}"
        for name in index["groups"] for round_ in (1, 2, 3)
        if (name, round_) != ("base", 1)
    }
    for path in files:
        export_viewer.scan_public(load(path))
    for instance in index["instances"]:
        traces = load(DATA / "traces" / f"{instance}.json.gz")
        otlp = load(DATA / "otel" / f"{instance}.json.gz")
        assert traces.keys() == otlp.keys() == expected
        for key, trace in traces.items():
            assert len(trace["diff"].encode()) <= export_viewer.MAX_DIFF_BYTES
            chats = [s for s in spans(otlp[key]) if s["name"] == "chat"]
            step_requests = [req for step in trace["steps"] for req in step["requests"]]
            assert len(chats) == len(step_requests)
            for step in trace["steps"]:
                for tool in step["tools"]:
                    assert len(tool["command"]) <= 300
                    assert len(tool["observation"]) <= 800 + len("\n…（中间已省略）…\n")
                for req in step["requests"]:
                    if req["cached"] is not None:
                        assert req["prompt"] == req["cached"] + req["missed"]
                        assert req["missed"] >= 0
            if key.startswith("base-"):
                assert step_requests and all(req["cached"] is not None for req in step_requests)



def test_featured_cases_and_optional_retry_selection():
    index = load(DATA / "index.json")
    traces = {
        instance: load(DATA / "traces" / f"{instance}.json.gz")
        for instance in index["instances"]
    }
    assert export_viewer._featured(traces) == index["featured"]

    # Exercise the optional path even before the server results are copied locally.
    for variants in traces.values():
        for key in list(variants):
            if key.startswith("gate_v3-"):
                del variants[key]
    instance = "sphinx-doc__sphinx-8551"
    traces[instance]["gate_v3-r1"] = {
        "grade": {"resolved": True},
        "steps": [{"events": [{"kind": "truncation_retry", "truncated": False}]}],
    }
    assert export_viewer._featured(traces)[-1] == {
        "label": "截断后重试", "instance": instance, "left": "base-r2", "right": "gate_v3-r1",
    }


@pytest.mark.parametrize("unsafe", [
    "/storage/" "users/example/work/run.log",
    "https://private-host.example:8000",
    "wang_" "daiyuan",
    "192.0.2.15",
    "cat .env.production",
    'ACCESS_TOKEN="phrase split across spaces"',
    "sk-" "example-key-000000000000",
    "-----BEGIN PRIVATE KEY-----\nprivate-data\n-----END PRIVATE KEY-----",
])
def test_scan_rejects_sensitive_patterns(unsafe):
    with pytest.raises(ValueError):
        export_viewer.scan_public({"observation": unsafe})
    export_viewer.scan_public(export_viewer.sanitize(unsafe))


def test_redaction_covers_sensitive_file_contents_and_tool_output():
    arbitrary_value = "value-with-no-credential-signature"
    observation = {"extra": {"raw_output": arbitrary_value}}
    for command in (
        "cat .env", "printenv", "cat /root/.aws/credentials", "env -0", "set",
        "export", "echo $SERVICE_KEY", "cat .netrc", "cat ~/credentials",
    ):
        tool = export_viewer._tool(command, observation)
        assert arbitrary_value not in tool["observation"]
        assert tool["observation"] == "已省略（可能含环境变量）"
        export_viewer.scan_public(tool)

    patch = (
        "diff --git a/.env b/.env\n+CUSTOM_SETTING=" + arbitrary_value +
        "\ndiff --git a/main.py b/main.py\n+ACCESS_TOKEN = 'secret with spaces'\n+x = 1\n"
    )
    diff = export_viewer._diff(patch)
    assert arbitrary_value not in diff
    assert "secret with spaces" not in diff
    assert "+x = 1" in diff
    export_viewer.scan_public(diff)


def test_known_credential_match_applies_to_export_and_gzip_scan(tmp_path, monkeypatch):
    value = "opaque-fixture-with-no-signature"
    key_file = tmp_path / "fixture.env"
    key_file.write_text(f'SERVICE_KEY="{value}"\n', encoding="utf-8")
    monkeypatch.setenv("VCA_KEY_FILE", str(key_file))
    keys = check_public.load_known_keys()
    assert keys == (value,)
    tool = export_viewer._tool("cat output.txt", {"content": value})
    with pytest.raises(ValueError, match="known credential") as error:
        export_viewer._payload({"tools": [tool]}, compress=True, known_keys=keys)
    assert value not in str(error.value)

    (tmp_path / "docs").mkdir()
    recording = Path("docs/sample.json.gz")
    (tmp_path / recording).write_bytes(gzip.compress(f"\n{value}".encode()))
    assert list(check_public.scan_path(tmp_path, recording, keys)) == [
        ("docs/sample.json.gz", 2, "known credential")
    ]


def test_public_overview_matches_official_three_round_report():
    groups = load(DATA / "index.json")["groups"]
    report_path = ROOT / "docs/results/RESULTS.md"
    report = report_path.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\w+) \| (\d+ / \d+ / \d+) \| ([\d.]+) ± ([\d.]+) \|", report, re.M)
    assert len(rows) == 4
    for config, counts, mean, sd in rows:
        actual = groups[config]
        assert actual["counts"] == [int(n) for n in counts.split(" / ")]
        assert actual["mean"] == float(mean)
        assert actual["sd"] == float(sd)
        assert sum(actual["failures"].values()) == 90 - sum(actual["counts"])

    history = report.split("### 三轮汇总", 1)[1].split("### 每次运行", 1)[0]
    for config, _, distribution in re.findall(r"^\| (\w+) \| ([^|\n]+) \| ([^|\n]+) \|", history, re.M):
        if config not in groups:
            continue
        historical = Counter({
            name: int(count) for name, count in re.findall(r"([A-Z_]+) × (\d+)", distribution)
            if name != "RESOLVED"
        })
        current = groups[config]
        seen = Counter(current["failures"])
        for name, amount in current["formatReassigned"].items():
            seen["FORMAT_ERROR"] -= amount
            seen[name] += amount
        assert historical == seen
    assert groups["gate"]["failures"]["FORMAT_ERROR"] > 0


def spans(payload):
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def attrs(span):
    return {item["key"]: next(iter(item["value"].values())) for item in span["attributes"]}


def test_otlp_structure_timing_and_attributes():
    reply = {
        "role": "assistant", "extra": {
            "timestamp": 1_800_000_002.0,
            "actions": [{"command": "never-copy-a-command"}],
            "response": {"usage": {"prompt_tokens": 60, "completion_tokens": 14}},
            "truncation_retry": {
                "first_usage": {"prompt_tokens": 60, "completion_tokens": 12},
                "first_elapsed_s": 0.5, "retry_elapsed_s": 1.0, "retry_truncated": False,
            },
        },
    }
    trajectory = {
        "instance_id": "example__example-1",
        "info": {
            "submit_gate": {"events": [{
                "step": 1, "decision": "rejected", "reasons": ["verification"],
                "checks": {"verification": {"status": "failed"}},
            }]},
            "compaction_v2": [{"step": 1, "saved_chars": 1234}],
        },
        "messages": [reply, {"role": "tool", "extra": {"timestamp": 1_800_000_003.0, "returncode": 1}}],
    }
    payload = export_otel.build_otlp(trajectory, "gate_v3-r1")
    root, first, retry, bash, gate = spans(payload)
    assert root["name"] == "invoke_agent" and "parentSpanId" not in root
    assert re.fullmatch(r"[0-9a-f]{32}", root["traceId"])
    assert len({s["spanId"] for s in spans(payload)}) == 5
    for child in (first, retry, bash, gate):
        assert child["traceId"] == root["traceId"]
        assert child["parentSpanId"] == root["spanId"]
        assert re.fullmatch(r"[0-9a-f]{16}", child["spanId"])
        assert int(root["startTimeUnixNano"]) <= int(child["startTimeUnixNano"]) <= (
            int(child["endTimeUnixNano"])
        ) <= int(root["endTimeUnixNano"])
        assert attrs(child)["gen_ai.operation.name"] == child["name"]
    assert isinstance(root["startTimeUnixNano"], str) and len(root["startTimeUnixNano"]) == 19
    assert attrs(first)["gen_ai.request.model"] == export_otel.MODEL
    assert attrs(first)["gen_ai.usage.output_tokens"] == "12"
    assert attrs(first)["vca.compaction"] is True
    assert attrs(first)["vca.truncation_retry.attempt"] == "first"
    assert attrs(retry)["gen_ai.usage.input_tokens"] == "60"
    assert attrs(retry)["gen_ai.usage.output_tokens"] == "14"
    assert attrs(retry)["vca.truncation_retry.retry_truncated"] is False
    assert attrs(bash)["gen_ai.tool.name"] == "bash"
    assert attrs(gate)["gen_ai.tool.name"] == "submit_gate"
    assert attrs(gate)["vca.gate"] == "rejected"
    assert attrs(gate)["vca.gate.reasons"] == "verification"
    assert "never-copy-a-command" not in json.dumps(payload)
