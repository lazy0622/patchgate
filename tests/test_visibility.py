"""Exercise the visibility decisions on deterministic tool transcripts."""

import json

import pytest
import requests

from vca.visibility import Observation, Visibility, _observations, _render, _rules, summarize_visibility


def messages():
    return [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]


def add_round(history, command, output, returncode=0):
    call_id = str(len(history))
    history.extend([
        {"role": "assistant", "reasoning_content": "Inspect the tests.",
         "extra": {"actions": [{"command": command, "tool_call_id": call_id}]}},
        {"role": "tool", "content": output, "tool_call_id": call_id,
         "extra": {"raw_output": output, "returncode": returncode}},
    ])


def api_bytes(history):
    return [json.dumps({k: v for k, v in m.items() if k != "extra"}).encode() for m in history]


def test_visibility_batches_freeze_prefix_and_decisions():
    history = messages()
    calls = []

    class Judge:
        device = "cuda:1"

        def choose(self, goal, observation):
            calls.append((goal, observation.command))
            level = "hide" if len(calls) % 2 else "short"
            return {"level": level, "input_tokens": 108}

    visibility = Visibility(batch_rounds=3, recent_rounds=2, long_chars=30, judge=Judge())
    snapshots = []
    for index in range(10):
        add_round(history, f"unclassified {index}", "original output\nmore detail")
        snapshots.append(api_bytes(visibility.render(history, lambda: (), "Fix issue")))
    assert snapshots[4][:3] == snapshots[3][:3]
    assert snapshots[4][3] != snapshots[3][3]
    assert snapshots[5][:len(snapshots[4])] == snapshots[4]
    assert snapshots[6][:len(snapshots[5])] == snapshots[5]
    assert snapshots[7][:9] == snapshots[6][:9]
    assert snapshots[7][9] != snapshots[6][9]
    assert snapshots[9][:len(snapshots[8])] == snapshots[8]
    assert [command for _, command in calls] == [f"unclassified {index}" for index in range(6)]
    assert all("Fix issue" in goal and "Inspect the tests" in goal for goal, _ in calls)
    assert summarize_visibility(history)["judge_devices"]["cuda:1"]["calls"] == 6


@pytest.mark.parametrize(("level", "expected"), [
    ("hide", "Earlier tool result: command='cat file.py', exit=1"),
    ("short", "Earlier tool result: command='cat file.py', exit=1, first line='first'"),
    ("long", "Earlier tool result: command='cat file.py', exit=1\nfirst\n[... 11 characters omitted ...]\n\nlast"),
    ("full", "ORIGINAL"),
])
def test_render_visibility_levels(level, expected):
    obs = Observation(3, "cat file.py", {
        "content": "ORIGINAL", "extra": {"raw_output": "first\n0123456789\nlast", "returncode": 1},
    })
    assert _render(obs, level, 10) == expected


def test_rules_keep_revision_evidence_and_hide_superseded_reads():
    history = messages()
    add_round(history, "sed -n '1,20p' /testbed/src/file.py", "old source")
    add_round(history, "cd /testbed && python /tmp/repro.py", "Before the fix", 1)
    add_round(history, "sed -n '1,20p' /testbed/src/file.py", "new source")
    add_round(history, "git diff -- src/file.py", "diff --git\n" + "x" * 42)
    add_round(history, "cd /testbed && python /tmp/repro.py", "Success")
    add_round(history, "build | tail", "Traceback (most recent call last):\nbroken")
    add_round(history, "ls", "listing")
    _, observations = _observations(history)
    assert _rules(observations, ["src/file.py"], 30) == {
        3: "hide", 5: "full", 7: "full", 9: "long", 11: "full", 13: "long",
    }


def test_failed_judge_falls_back_once():
    history = messages()
    add_round(history, "ls", "first line\nsecond line")
    add_round(history, "pwd", "active")

    class Judge:
        device = "cpu"

        def choose(self, *args):
            raise requests.Timeout("judge stalled")

    visibility = Visibility(1, 1, 30, Judge())
    for _ in range(2):
        assert "first line='first line'" in visibility.render(history, lambda: (), "task")[3]["content"]
    stats = summarize_visibility(history)
    assert stats["levels"] == {"short": 1}
    assert stats["sources"] == {"fallback": 1}
    assert stats["judge_calls"] == stats["judge_failures"] == 1
    assert stats["judge_devices"]["cpu"]["failures"] == 1


def test_rule_only_defaults_to_short():
    history = messages()
    add_round(history, "ls", "first line\nsecond line")
    add_round(history, "pwd", "active")
    rendered = Visibility(1, 1, 30).render(history, lambda: (), "task")
    assert "first line='first line'" in rendered[3]["content"]
    assert summarize_visibility(history)["sources"] == {"default": 1}
