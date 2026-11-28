"""Validate gate flow, prompt stability, and the real clean-tree smoke check."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from minisweagent.exceptions import Submitted
from minisweagent.models.litellm_model import LitellmModel

from vca.eval.metrics import summarize
from vca.eval.runner import ProgressAgent
from vca.submit_gate import CHANGES, DIFF, FINGERPRINT, TREE, SubmitGate, select_tests
from vca.visibility import WatermarkCompaction


PATCH = "diff --git a/api.py b/api.py\n"


def _result(output="", returncode=0):
    return {"output": output, "returncode": returncode, "exception_info": ""}


def _agent(execute, *, cost_limit=0, **config):
    model = LitellmModel(model_name="openai/qwen", cost_tracking="ignore_errors")
    env = SimpleNamespace(execute=execute, serialize=lambda: {}, get_template_vars=lambda: {})
    return ProgressAgent(
        model, env, progress_manager=SimpleNamespace(update_instance_status=lambda *args: None),
        system_template="system", instance_template="{{task}}", cost_limit=cost_limit,
        **config,
    )


@pytest.mark.parametrize("parallel", [False, True])
def test_rejected_submission_pairs_every_tool_call_and_continues(monkeypatch, parallel):
    calls = []
    commands = []
    returns = ["inspect", "submit", "skipped"] if parallel else ["submit"]

    def execute(action, **kwargs):
        command = action["command"]
        if command == FINGERPRINT:
            return _result("unchanged  -")
        if command == CHANGES:
            return _result()
        commands.append(command)
        if command == "submit":
            raise Submitted({
                "role": "exit", "content": PATCH, "extra": {"exit_status": "Submitted", "submission": PATCH},
            })
        return _result("first output")

    agent = _agent(execute, submit_gate=True)

    def query(messages):
        calls.append(messages.copy())
        return {"role": "assistant", "extra": {"actions": [
            {"command": command, "tool_call_id": f"call-{index}"}
            for index, command in enumerate(returns)
        ]}}

    monkeypatch.setattr(agent.model, "query", query)
    assert agent.run("task")["exit_status"] == "Submitted"
    assert len(calls) == 3
    for request in calls[1:]:
        tool_results = [m for m in request if m["role"] == "tool"][-len(returns):]
        assert [m["tool_call_id"] for m in tool_results] == [f"call-{i}" for i in range(len(returns))]
        assert "Submission rejected" in tool_results[returns.index("submit")]["content"]
        if parallel:
            assert tool_results[-1]["extra"]["returncode"] == -1
            assert "first output" in tool_results[0]["content"]
    assert "skipped" not in commands
    assert [e["bypass"] for e in agent.serialize()["info"]["submit_gate"]["events"]] == [
        None, None, "rejection_limit",
    ]


@pytest.mark.parametrize(("steps", "seconds", "bypass"), [
    (2, 90, "step_budget"), (3, 89.999, "time_budget"), (3, 90, None), (None, None, None),
])
def test_gate_budgets_are_strict(steps, seconds, bypass):
    gate = SubmitGate(SimpleNamespace(execute=lambda *_args, **_kwargs: _result()), 60)
    assert gate.check(steps, seconds)["bypass"] == bypass


def test_test_edits_rejected_once_and_source_verification_must_be_current():
    fingerprint = "before"
    test_change = "M\0tests/test_api.py\0"

    def execute(action, **kwargs):
        if action["command"] == FINGERPRINT:
            return _result(f"{fingerprint}  -")
        if action["command"] == CHANGES:
            return _result("M\0api.py\0" + test_change)
        if action["command"] == TREE:
            return _result("api.py\0")
        raise AssertionError(action)

    gate = SubmitGate(SimpleNamespace(execute=execute), 60)
    gate.track()
    fingerprint = "modified"
    gate.track("python edit.py", 0)
    gate.track("pytest -q", 0)
    first = gate.check(8, 90)
    assert first["reasons"] == ["test_edits"]
    assert first["checks"]["verification"]["status"] == "passed"
    assert first["checks"]["smoke"]["status"] == "no_matching_tests"
    fingerprint = "modified-again"
    gate.track("sed -i ...", 0)
    gate.track("pytest -q", 1)
    second = gate.check(8, 90)
    assert second["reasons"] == ["verification"]
    assert second["checks"]["test_edits"]["status"] == "waived"
    assert gate.fingerprint_calls == 7 and gate.fingerprint_elapsed_s >= 0


@pytest.mark.parametrize(("candidate_broken", "expected"), [(False, "preexisting"), (True, "failed")])
def test_real_smoke_classifies_regressions_without_touching_original(tmp_path, candidate_broken, expected):
    git_executable = Path(shutil.which("git"))
    if sys.platform == "win32":
        bash = git_executable.parents[1] / "bin" / "bash.exe"
    else:
        bash = shutil.which("bash")
    command_env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}

    def git(*args, input=None):
        return subprocess.run(
            [git_executable, "-c", "user.name=Gate Test", "-c", "user.email=gate@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True, input=input, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    source = tmp_path / "api.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    test = tmp_path / "test_api.py"
    test.write_text(
        "from pathlib import Path\nfrom api import VALUE\n"
        "def test_preexisting():\n    Path('test-side-effect').touch()\n    assert False\n"
        "def test_new():\n    assert VALUE == 1\n",
        encoding="utf-8",
    )
    git("add", ".")
    commit = git("commit-tree", git("write-tree"), input="baseline\n")
    git("update-ref", "HEAD", commit)
    source.write_text(f"VALUE = {2 if candidate_broken else 1}\n# Change\n", encoding="utf-8")
    git("add", "api.py")
    (tmp_path / "untracked-repro.py").write_text("# untouched\n", encoding="utf-8")
    before = git("status", "--porcelain=v1"), git("diff", "HEAD"), (tmp_path / ".git/index").read_bytes()

    def execute(action, timeout):
        result = subprocess.run(
            [bash, "-c", action["command"]], cwd=tmp_path, capture_output=True, text=True,
            env=command_env, timeout=timeout,
        )
        return _result(result.stdout + result.stderr, result.returncode)

    gate = SubmitGate(SimpleNamespace(execute=execute), 60)
    gate.track()
    gate.track("pytest -q", 0)
    event = gate.check(5, 100)
    smoke = event["checks"]["smoke"]
    assert smoke["status"] == expected, smoke
    assert ("smoke" in event["reasons"]) is candidate_broken
    assert smoke["baseline_failures"] == ["test_api.py::test_preexisting"]
    assert smoke["new_failures"] == (["test_api.py::test_new"] if candidate_broken else [])
    assert before == (git("status", "--porcelain=v1"), git("diff", "HEAD"), (tmp_path / ".git/index").read_bytes())


def test_django_test_selection_uses_public_runner():
    files = {"django/__init__.py", "tests/runtests.py", "tests/admin_tests/test_options.py",
             "tests/admin_tests/test_forms.py", "tests/admin_tests/test_other.py"}
    paths, command, django = select_tests(["django/contrib/admin/options.py"], files)
    assert django and paths == ["tests/admin_tests/test_options.py", "tests/admin_tests/test_forms.py"]
    assert command == "python tests/runtests.py --parallel 1 admin_tests.test_options admin_tests.test_forms"


def test_active_gate_emits_the_checked_worktree_then_runs_submit_check():
    commands = []

    def execute(action, **kwargs):
        command = action["command"]
        commands.append(command)
        if command == "submit":
            raise Submitted({
                "role": "exit", "content": "original",
                "extra": {"exit_status": "Submitted", "submission": "original"},
            })
        return _result({
            CHANGES: "M\0api.py\0", DIFF: PATCH, FINGERPRINT: "unchanged  -", TREE: "api.py\0",
        }.get(command, ""))

    agent = _agent(execute, submit_gate=True, submit_check=True)
    calls = iter(("pytest -q", "submit"))
    agent.model.query = lambda _: {"role": "assistant", "extra": {"actions": [
        {"command": next(calls), "tool_call_id": "call"},
    ]}}
    assert agent.run("task")["submission"] == PATCH
    assert "git apply --check --cached" in commands[-1]
    assert agent.gate.events[0]["normalized"]


def _round(messages, name, raw, command="cat tmp.txt", returncode=0):
    messages.extend([
        {"role": "assistant", "extra": {"actions": [{"tool_call_id": name, "command": command}]}},
        {"role": "tool", "tool_call_id": name, "content": raw,
         "extra": {"raw_output": raw, "returncode": returncode}},
    ])


def test_watermark_fold_freezes_all_older_rounds_and_leaves_short_results():
    compaction = WatermarkCompaction(20000, 1, 3000)
    messages = [{"role": "system"}, {"role": "user"}]
    _round(messages, "long", "large first line\n" + "z" * 2400)
    _round(messages, "short", "a" * 600)
    _round(messages, "small_saving", "short result\n" + "z" * 599, "pytest -q", 1)
    _round(messages, "recent", "tiny")
    state = "\nTask state\nModified tracked files: src/api.py\nLatest verification: pytest -q"
    reads = []

    def read_state():
        reads.append(1)
        return ["src/api.py"], state

    before = compaction.render(messages, 20000, 5, read_state)
    assert before == messages and not reads
    folded = compaction.render(messages, 20001, 6, read_state)
    assert state in folded[3]["content"]
    assert folded[5]["content"] == messages[5]["content"]
    assert folded[7]["content"] == messages[7]["content"]
    assert "compaction_v2" not in messages[-1]["extra"]
    prefix = [m.get("content") for m in folded]
    _round(messages, "one_more", "a" * 1500)
    stable = compaction.render(messages, 21000, 7, read_state)
    assert [m.get("content") for m in stable[:len(prefix)]] == prefix
    assert len(compaction.events) == 1 and len(reads) == 1


@pytest.mark.parametrize(("finish_reason", "tokens", "hint"), [
    ("length", 1400, True), ("stop", 1400, False), ("stop", 1536, True),
])
def test_output_limit_is_sent_and_length_error_has_short_hint(monkeypatch, finish_reason, tokens, hint):
    agent = _agent(lambda *_args, **_kwargs: _result(), step_output_tokens=1536, step_limit=1,
                   truncation_retry_tokens=None)
    kwargs = {}

    def completion(**options):
        assert not kwargs
        kwargs.update(options)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "analysis"}, "finish_reason": finish_reason}],
            usage={"prompt_tokens": 25000, "completion_tokens": tokens, "total_tokens": 25000 + tokens},
        )

    monkeypatch.setattr(litellm, "completion", completion)
    assert agent.run("task")["exit_status"] == "LimitsExceeded"
    assert kwargs["max_tokens"] == 1536
    assert agent.prior_prompt_tokens == 25000
    message = agent.messages[-2]
    assert bool(message["extra"].get("truncated_tool_call")) is hint
    assert ("Execute the next command directly" in message["content"]) is hint
    assert "truncation_retry" not in message["extra"]
    assert "truncation_retry_tokens" not in agent.serialize()["info"]["config"]["agent"]


def _completion(finish_reason, tokens, arguments=None, *, content=None, cached=0, prompt=1200):
    message = {"role": "assistant", "content": content}
    if arguments is not None:
        message["tool_calls"] = [{
            "id": "call", "type": "function", "function": {"name": "bash", "arguments": arguments},
        }]
    return litellm.ModelResponse(
        choices=[{"message": message, "finish_reason": finish_reason}],
        usage={
            "prompt_tokens": prompt, "completion_tokens": tokens, "total_tokens": prompt + tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    )


@pytest.mark.parametrize(("first_reason", "first_tokens", "arguments"), [
    ("length", 900, None),
    ("tool_calls", 1024, "{}"),
    ("tool_calls", 1024, '{"command":"discard this command"}'),
])
def test_truncation_retry_preserves_prefix_and_accounts_for_both_calls(
    monkeypatch, tmp_path, first_reason, first_tokens, arguments,
):
    calls, commands = [], []

    def execute(action):
        commands.append(action["command"])
        return _result()

    agent = _agent(execute, step_output_tokens=1024, truncation_retry_tokens=4096, step_limit=1)
    responses = iter((
        _completion(first_reason, first_tokens, arguments, content="discard this response"),
        _completion("tool_calls", 1500, '{"command":"inspect"}', cached=1056),
    ))

    def completion(**options):
        calls.append(options)
        return next(responses)

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(agent.model, "_calculate_cost", lambda response: {"cost": 0.25})
    assert agent.run("task")["exit_status"] == "LimitsExceeded"
    assert [call["max_tokens"] for call in calls] == [1024, 4096]
    assert calls[0]["messages"] == calls[1]["messages"]
    assert agent.model.config.model_kwargs["max_tokens"] == 1024
    assert commands == ["inspect"]
    assert agent.n_calls == 1 and agent.n_consecutive_format_errors == 0
    data = agent.serialize()
    assert "discard this" not in json.dumps(data["messages"])
    assert [message["role"] for message in agent.messages] == ["system", "user", "assistant", "tool", "exit"]
    retry = agent.messages[2]["extra"]["truncation_retry"]
    assert retry["first_completion_tokens"] == first_tokens
    assert retry["retry_completion_tokens"] == 1500
    assert retry["retry_truncated"] is False
    assert retry["first_elapsed_s"] >= 0 and retry["retry_elapsed_s"] >= 0
    assert data["info"]["elapsed_s"] >= 0

    path = tmp_path / "repo__repo-1" / "repo__repo-1.traj.json"
    path.parent.mkdir()
    path.write_text(json.dumps(data), encoding="utf-8")
    summary = summarize(tmp_path)
    assert summary["api_calls"]["mean"] == 2
    assert summary["usage_calls"] == 2
    assert summary["prompt_tokens"] == 2400
    assert summary["cached_tokens"] == 1056
    assert summary["completion_tokens"] == first_tokens + 1500
    assert summary["cost_litellm"] == 0.5


@pytest.mark.parametrize(("cost_limit", "wall_limit", "exit_status"), [
    (0.25, 0, "LimitsExceeded"),
    (0, 10, "TimeExceeded"),
])
def test_truncation_retry_stops_at_budget(monkeypatch, cost_limit, wall_limit, exit_status):
    agent = _agent(lambda *_args: pytest.fail("Truncated commands must not execute"),
                   step_output_tokens=1024, truncation_retry_tokens=4096,
                   cost_limit=cost_limit, wall_time_limit_seconds=wall_limit)
    calls = []

    def completion(**options):
        calls.append(options["max_tokens"])
        monkeypatch.setattr(time, "time", lambda: agent._start_time + wall_limit)
        return _completion("tool_calls", 1024, '{"command":"discard this command"}')

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(agent.model, "_calculate_cost", lambda response: {"cost": 0.25})
    assert agent.run("task")["exit_status"] == exit_status
    assert calls == [1024]
    assert agent.cost == 0.25 and agent.n_consecutive_format_errors == 1
    feedback = agent.messages[-2]
    assert feedback["extra"]["truncated_tool_call"] is True
    assert "truncation_retry" not in feedback["extra"]
    assert feedback["content"] == "Stop repeating analysis. Execute the next command directly with the bash tool."


@pytest.mark.parametrize(("prompt", "retry_limit"), [(61504, 3968), (64448, None)])
def test_truncation_retry_respects_remaining_context(monkeypatch, prompt, retry_limit):
    agent = _agent(lambda *_args: _result(), step_limit=1, step_output_tokens=1024,
                   truncation_retry_tokens=4096, model_context_tokens=65536)
    responses = iter((
        _completion("length", 1024, prompt=prompt),
        _completion("tool_calls", 2000, '{"command":"inspect"}', prompt=prompt),
    ))
    calls = []

    def completion(**options):
        calls.append(options["max_tokens"])
        return next(responses)

    monkeypatch.setattr(litellm, "completion", completion)
    assert agent.run("task")["exit_status"] == "LimitsExceeded"
    if retry_limit is None:
        assert calls == [1024] and agent.n_consecutive_format_errors == 1
        assert agent.messages[-2]["extra"]["truncated_tool_call"] is True
    else:
        assert calls == [1024, retry_limit] and agent.n_consecutive_format_errors == 0


@pytest.mark.parametrize("arguments", ["{}", '{"command":"discard this command"}'])
def test_retry_still_truncated_counts_once_and_keeps_short_hint(monkeypatch, arguments):
    agent = _agent(lambda *_args: pytest.fail("Truncated commands must not execute"), step_output_tokens=1024,
                   truncation_retry_tokens=4096, step_limit=1, max_consecutive_format_errors=1)
    responses = iter((_completion("length", 1024), _completion("tool_calls", 4096, arguments)))
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: next(responses))
    monkeypatch.setattr(agent.model, "_calculate_cost", lambda response: {"cost": 0.25})
    assert agent.run("task")["exit_status"] == "RepeatedFormatError"
    assert agent.n_calls == agent.n_consecutive_format_errors == 1
    assert agent.cost == 0.5
    assert len(agent.messages) == 4
    feedback = agent.messages[-2]
    assert feedback["role"] == "user"
    assert feedback["content"] == "Stop repeating analysis. Execute the next command directly with the bash tool."
    assert feedback["extra"]["truncated_tool_call"] is True
    assert feedback["extra"]["truncation_retry"]["retry_truncated"] is True


@pytest.mark.parametrize(("steps", "seconds", "remind"), [
    (6, 181, True), (7, 180, True), (7, 181, False), (0, 180, True),
])
def test_budget_reminder_uses_either_limit(monkeypatch, steps, seconds, remind):
    agent = _agent(lambda *_args, **_kwargs: _result(), time_budget_reminder=True,
                   step_limit=steps, wall_time_limit_seconds=seconds)
    monkeypatch.setattr(time, "time", lambda: agent._start_time)
    message, = agent.add_messages({"role": "tool", "content": "output", "extra": {}})
    assert ("Verify your changes now" in message["content"]) is remind


def test_v2_switches_default_off():
    agent = _agent(lambda *_args, **_kwargs: pytest.fail("Unexpected environment call"))
    assert agent.gate is None and agent.compaction is None
    assert agent.config.step_output_tokens is None and agent.config.truncation_retry_tokens is None
    assert not agent.config.time_budget_reminder
    assert "max_tokens" not in agent.model.config.model_kwargs
    assert not {"submit_gate", "compaction_v2"}.intersection(agent.serialize()["info"])
