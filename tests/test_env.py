"""Check Docker cleanup without starting a real container."""

import subprocess
from types import SimpleNamespace

from vca.env import WindowsSafeDockerEnv


def test_cleanup_is_idempotent_even_when_docker_times_out(monkeypatch):
    calls = []

    def fake_run(command, *, timeout):
        calls.append((command, timeout))
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    env = WindowsSafeDockerEnv.__new__(WindowsSafeDockerEnv)
    env.config = SimpleNamespace(executable="docker")
    env.container_id = "test-id"
    env.cleanup()
    env.cleanup()
    assert calls == [(["docker", "rm", "-f", "test-id"], 60)]
