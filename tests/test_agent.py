"""Exercise the opt-in agent paths without a container or a model server."""

import json
import time
from types import SimpleNamespace

import pytest
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.litellm_model import LitellmModel

from vca.attribution.classifier import classify_trajectory
from vca.eval import runner
from vca.eval.metrics import summarize


PATCH = "diff --git a/example.py b/example.py\n-old\n+new\n"


def _agent(monkeypatch, *, patch=PATCH, **config):
    model = LitellmModel(model_name="openai/qwen", cost_tracking="ignore_errors")
    commands = []
    api_inputs = []
    agent = None

    def execute(action, **kwargs):
        command = action["command"]
        commands.append(command)
        if command.startswith("git diff"):
            return {"output": patch, "returncode": 0, "exception_info": ""}
        if config.get("wall_time_limit_seconds"):
            agent._start_time = time.time() - 1201
        return {"output": "first\n" + "x" * 12000 + "\nlast", "returncode": 0, "exception_info": ""}

    def query(messages):
        api_inputs.append(messages.copy())
        index = len(api_inputs)
        return {"role": "assistant", "extra": {
            "actions": [{"command": f"command {index}", "tool_call_id": f"call-{index}"}],
            "response": {"usage": {"prompt_tokens": 50, "completion_tokens": 10}},
        }}

    env = SimpleNamespace(
        execute=execute, serialize=lambda: {}, get_template_vars=lambda: {},
        cleanup=lambda: commands.append("cleanup"),
    )
    monkeypatch.setattr(model, "query", query)
    agent = runner.ProgressAgent(
        model, env, progress_manager=SimpleNamespace(update_instance_status=lambda *args: None),
        system_template="system", instance_template="{{task}}", step_limit=config.pop("step_limit", 1),
        cost_limit=0, **config,
    )
    return agent, commands, api_inputs


@pytest.mark.parametrize(("options", "status", "reason"), [
    ({}, "LimitsExceeded", "step_limit"),
    ({"step_limit": 80, "wall_time_limit_seconds": 1200}, "TimeExceeded", "TimeExceeded"),
    ({"max_consecutive_format_errors": 1}, "RepeatedFormatError", "RepeatedFormatError"),
])
def test_fallback_is_saved_before_cleanup(monkeypatch, tmp_path, options, status, reason):
    agent, commands, _ = _agent(monkeypatch, budget_fallback=True, **options)
    if status == "RepeatedFormatError":
        def invalid_format(_):
            raise FormatError({"role": "user", "extra": {"interrupt_type": "FormatError"}})

        monkeypatch.setattr(agent.model, "query", invalid_format)
    progress = SimpleNamespace(
        on_instance_start=lambda *args: None,
        update_instance_status=lambda *args: None,
        on_instance_end=lambda *args: None,
    )
    monkeypatch.setattr(runner, "get_model", lambda **_: agent.model)
    monkeypatch.setattr(runner, "get_sb_environment", lambda *args: agent.env)
    monkeypatch.setattr(runner, "get_swebench_docker_image_name", lambda _: "repo")
    monkeypatch.setattr(runner, "remove_from_preds_file", lambda *args: None)
    predictions = []
    monkeypatch.setattr(runner, "update_preds_file", lambda *args: predictions.append(args[-1]))
    class ReturnAgent:
        def __new__(cls, *args, **kwargs):
            return agent

    instance = {"instance_id": "repo__repo-1", "problem_statement": "task"}
    config = {"model": {"model_name": "qwen"}, "agent": {}, "environment": {}}
    runner._run_instance(instance, tmp_path, config, progress, ReturnAgent)
    assert commands[-2:] == ["git diff --no-ext-diff --no-color --binary HEAD --", "cleanup"]
    assert predictions == [PATCH]
    trajectory = json.loads(next(tmp_path.glob("*/*.traj.json")).read_text(encoding="utf-8"))
    assert trajectory["info"]["exit_status"] == status
    assert trajectory["info"]["fallback_submit"] is True
    assert trajectory["info"]["fallback_reason"] == reason
    for resolved in (False, True):
        attributed = classify_trajectory(trajectory, {"resolved": resolved})
        assert attributed.resolved is resolved and attributed.fallback_submit


@pytest.mark.parametrize(("enabled", "patch"), [(True, ""), (False, PATCH)])
def test_no_fallback_without_enabled_nonempty_patch(monkeypatch, enabled, patch):
    agent, commands, _ = _agent(monkeypatch, patch=patch, budget_fallback=enabled)
    result = agent.run("task")
    assert result["submission"] == "" and "fallback_submit" not in result
    assert any(command.startswith("git diff") for command in commands) is enabled
    footer = agent.messages[3]["content"]
    assert ("Remaining steps: 0" in footer and "verify before submitting" in footer) is enabled


def test_compression_only_changes_api_prompt_and_counts_tokens(monkeypatch, tmp_path):
    agent, _, api_inputs = _agent(
        monkeypatch, budget_fallback=True, context_compression=True, recent_rounds=1, output_chars=20, step_limit=3,
    )

    def tokenize(messages):
        return 80 if any("x" * 100 in message.get("content", "") for message in messages) else 50

    monkeypatch.setattr(agent, "_tokenize", tokenize)
    agent.run("issue")
    assert [message["content"] for message in api_inputs[-1][:2]] == ["system", "issue"]
    old, recent = (message for message in api_inputs[-1] if message.get("role") == "tool")
    assert "command 1" in old["content"] and "exit=0" in old["content"] and "first line='first'" in old["content"]
    assert "11991 characters omitted" in recent["content"] and "last" in recent["content"]
    assert recent["tool_call_id"] == "call-2" and "Remaining steps: 1" in recent["content"]
    assert "x" * 100 in agent.messages[3]["content"]

    path = tmp_path / "repo__repo-1" / "repo__repo-1.traj.json"
    agent.save(path)
    summary = summarize(tmp_path)
    row = summary["per_instance"]["repo__repo-1"]
    assert (row["prompt_tokens_before_compression"], row["prompt_tokens_after_compression"]) == (210, 150)
    assert summary["mean_elapsed_s"] >= 0


def test_tokenize_sends_reasoning_alias_without_mutating_trajectory(monkeypatch):
    agent, _, _ = _agent(monkeypatch)
    agent.model.config.model_kwargs = {"api_base": "http://127.0.0.1:8000/v1", "api_key": "local"}
    original = {"role": "assistant", "reasoning_content": "reasoning"}
    captured = {}

    def post(url, **options):
        captured.update(url=url, **options)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"count": 12})

    monkeypatch.setattr("vca.agent.requests.post", post)
    assert agent._tokenize([original]) == 12
    assert captured["json"]["messages"][0]["reasoning"] == "reasoning"
    assert "reasoning" not in original


def test_metrics_distinguishes_missing_api_details_and_server_prefix_hits(tmp_path):
    path = tmp_path / "repo__repo-1" / "repo__repo-1.traj.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"messages": [{
        "role": "user", "extra": {"interrupt_type": "FormatError", "response": {
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        }},
    }]}), encoding="utf-8")
    for label, queries, hits in (("before", 10, 5), ("after", 110, 80)):
        (tmp_path / f"vllm_metrics_{label}.txt").write_text(
            f'vllm:prefix_cache_queries_total{{engine="0"}} {queries}\n'
            f'vllm:prefix_cache_hits_total{{engine="0"}} {hits}\n', encoding="utf-8",
        )
    summary = summarize(tmp_path)
    assert summary["prompt_tokens"] == 10 and summary["cache_details_calls"] == 0
    assert summary["vllm_prefix_cache"] == {"queries": 100, "hits": 75, "hit_rate": 0.75}


def test_task_state_only_on_latest_observation_and_bounded(monkeypatch):
    agent, commands, inputs = _agent(monkeypatch, task_state=True, task_state_max_chars=190, step_limit=3)
    execute = agent.env.execute

    def handle(action, **kwargs):
        if action["command"] == "git diff --name-only -z HEAD --":
            commands.append(action["command"])
            return {"output": "\0".join(f"src/module_{index}.py" for index in range(40)), "returncode": 0}
        return execute(action, **kwargs)

    monkeypatch.setattr(agent.env, "execute", handle)
    query = agent.model.query

    def with_verification(messages):
        reply = query(messages)
        reply["extra"]["actions"][0]["command"] = "python /tmp/repro.py"
        return reply

    monkeypatch.setattr(agent.model, "query", with_verification)
    agent.run("task")
    for request in inputs[1:]:
        recent = request[-1]["content"].split("\nTask state", 1)[1]
        assert len("\nTask state" + recent) <= 190
        assert "Modified tracked files:" in recent
        assert "Latest verification: exit=0; python /tmp/repro.py" in recent
        assert all("Task state" not in m.get("content", "") for m in request[:-1])
    assert "remaining steps: 2" in inputs[1][-1]["content"]
    assert inputs[1][:-1] == inputs[2][:len(inputs[1]) - 1]
    assert commands.count("git diff --name-only -z HEAD --") == 3
    assert all("Task state" not in m.get("content", "") for m in agent.messages)


def test_new_features_are_disabled_by_default(monkeypatch):
    agent, commands, inputs = _agent(monkeypatch, step_limit=4, recent_rounds=1, visibility_batch_rounds=1)
    agent.run("task")
    assert not agent.config.visibility_ladder and not agent.config.task_state
    assert commands == ["command 1", "command 2", "command 3", "command 4"]
    assert all(any("x" * 100 in m.get("content", "") for m in prompt) for prompt in inputs[1:])
    assert "visibility" not in agent.serialize()["info"]


@pytest.mark.parametrize(("enabled", "check_code", "diff", "expected_repair"), [
    (False, 2, PATCH, False),
    (True, 0, PATCH, False),
    (True, 2, PATCH, True),
    (True, 3, PATCH, True),
    (True, 2, "", False),
    (True, 70, PATCH, False),
])
def test_check_model_submission(monkeypatch, enabled, check_code, diff, expected_repair):
    agent, _, _ = _agent(monkeypatch, submit_check=enabled)
    original = "the model's original submission"
    commands = []

    def execute(action, **kwargs):
        command = action["command"]
        commands.append(command)
        if command == "command 1":
            raise Submitted({"role": "exit", "content": original, "extra": {
                "exit_status": "Submitted", "submission": original,
            }})
        if "git apply --check --cached" in command:
            assert "git read-tree HEAD" in command
            return {"output": "checker result", "returncode": check_code}
        assert command == "git diff --no-ext-diff --no-color --binary HEAD --"
        return {"output": diff, "returncode": 0}

    monkeypatch.setattr(agent.env, "execute", execute)
    result = agent.run("task")
    assert (len(commands) > 1) is enabled
    assert (len(commands) == 3) is (enabled and check_code in {2, 3})
    assert result["submission"] == (PATCH if expected_repair else original)
    trajectory = {**agent.serialize(), "instance_id": "repo__repo-1"}
    assert bool(trajectory["info"].get("submit_repaired")) is expected_repair
    if expected_repair:
        reason = "invalid_diff" if check_code == 2 else "apply_check_failed"
        assert trajectory["info"]["submit_repair_reason"] == reason
        for solved in (True, False):
            grade = {"resolved": solved, "status": "resolved" if solved else "unresolved"}
            outcome = classify_trajectory(trajectory, grade)
            assert outcome.submit_repaired and outcome.resolved is solved
    if enabled and check_code == 70:
        assert trajectory["info"]["submit_check_error"] == "checker result"
