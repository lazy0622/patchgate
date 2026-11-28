"""Exercise prefetch, agent selection and resuming without Docker or model calls."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from minisweagent.environments.docker import DockerEnvironment

from vca.env import WindowsSafeDockerEnv
from vca.eval import runner
from vca.eval.subset import write_registry

INSTANCE = "test__repo-1"
ROOT = Path(__file__).resolve().parents[1]


class FakeAgent:
    def __init__(self, model, env, *, step_limit, **kwargs):
        assert isinstance(env, WindowsSafeDockerEnv)
        assert env.config.image == "registered-image"
        assert step_limit == 12
        assert "progress_manager" not in kwargs

    def run(self, task):
        assert task == "Example issue"
        return {"exit_status": "Submitted", "submission": "example patch"}

    def save(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")


def test_runner_prefetch_config_and_resume(tmp_path, monkeypatch):
    registry = tmp_path / "registry.json"
    output = tmp_path / "run"
    override = tmp_path / "override.yaml"
    override.write_text("agent:\n  step_limit: 12\nenvironment:\n  environment_class: local\n", encoding="utf-8")
    registry_data = write_registry(registry, [INSTANCE], dataset="verified", split="test", seed=1)
    model_requests = []
    commands = []

    def fake_dataset(dataset, *, split):
        assert dataset == runner.DATASET_MAPPING["verified"] and split == "test"
        return [
            {"instance_id": INSTANCE, "problem_statement": "Example issue", "docker_image": "registered-image",
             "FAIL_TO_PASS": "hidden", "PASS_TO_PASS": "hidden", "test_patch": "hidden", "patch": "hidden"},
            {"instance_id": "other__repo-2", "docker_image": "unregistered-image"},
        ]

    def fake_model(*, config):
        model_requests.append(config)
        return SimpleNamespace(config=SimpleNamespace(model_name=config["model_name"]))

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        return subprocess.CompletedProcess(command, int(command[1:3] == ["image", "inspect"] and len(commands) == 1))

    seen_instances = []
    real_get_env = runner.get_sb_environment

    def spy_get_env(config, instance):
        seen_instances.append(dict(instance))
        # 第一个 worker 启动时，run_meta.json 必须已经落盘
        assert (output / "run_meta.json").is_file()
        return real_get_env(config, instance)

    def fake_start(env):
        env.container_id = "agent-container"

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_dataset))
    monkeypatch.setattr(runner, "get_model", fake_model)
    monkeypatch.setattr(runner, "get_sb_environment", spy_get_env)
    monkeypatch.setattr(DockerEnvironment, "_start_container", fake_start)
    monkeypatch.setattr(subprocess, "run", fake_run)

    args = [
        "--registry", str(registry), "--config", str(ROOT / "configs" / "base.yaml"),
        "--config", str(override), "--output", str(output), "--run-label", "offline",
        "--agent-class", f"{__name__}.FakeAgent",
    ]
    runner.main([*args, "--prefetch-only"])
    assert [cmd for cmd, _ in commands] == [
        ["docker", "image", "inspect", "registered-image"], ["docker", "pull", "registered-image"],
    ]
    assert commands[-1][1] == {"timeout": 900, "check": True}
    assert not model_requests

    runner.main(args)
    runner.main(args)
    assert len(model_requests) == 1
    assert commands[3][0] == ["docker", "rm", "-f", "agent-container"]
    assert (output / INSTANCE / f"{INSTANCE}.traj.json").is_file()
    assert json.loads((output / "preds.json").read_text(encoding="utf-8"))[INSTANCE]["model_patch"] == "example patch"
    meta = json.loads((output / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["registry_sha256"] == registry_data["sha256"]
    assert meta["config"]["environment"]["environment_class"] == "vca.env.WindowsSafeDockerEnv"
    assert meta["config"]["agent"]["step_limit"] == 12
    assert meta["config"]["agent"]["cost_limit"] == 0.8
    assert meta["run_label"] == "offline" and meta["started_at"] <= meta["finished_at"]

    runner.main([*args, "--redo-existing"])
    assert len(model_requests) == 2
    # 隐藏测试信息不能进入 Agent 或环境
    hidden = {"FAIL_TO_PASS", "PASS_TO_PASS", "test_patch", "patch"}
    assert seen_instances and all(not hidden & item.keys() for item in seen_instances)

    # 有预测但没有元数据：来源不明，拒绝续跑
    (output / "run_meta.json").unlink()
    with pytest.raises(SystemExit):
        runner.main(args)
