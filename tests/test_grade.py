"""Check official report parsing and platform-specific grading commands offline."""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vca.eval.grade import grade, gold_check, patch_digest
from vca.eval.subset import write_registry

FIXTURES = Path(__file__).with_name("fixtures")
INSTANCE = "psf__requests-2317"
MODEL = "deepseek/deepseek-v4-pro"


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("gold", [False, True])
def test_grade_parses_official_reports_and_cleans_only_its_run(tmp_path, monkeypatch, gold, system):
    run_id = "test"
    model_dir = "gold" if gold else "deepseek__deepseek-v4-pro"
    other_ids = ["test__repo-1", "test__repo-2", "test__repo-3"]
    ids = [INSTANCE, *other_ids]
    if not gold:
        preds = {i: {"instance_id": i, "model_name_or_path": MODEL, "model_patch": "diff"} for i in ids}
        (tmp_path / "preds.json").write_text(json.dumps(preds), encoding="utf-8")

    def write_reports():
        reports = tmp_path / "logs" / "run_evaluation" / run_id / model_dir
        report_path = reports / INSTANCE / "report.json"
        report_path.parent.mkdir(parents=True)
        shutil.copyfile(FIXTURES / "step0.report.json", report_path)
        resolved_path = reports / other_ids[2] / "report.json"
        resolved_path.parent.mkdir(parents=True)
        resolved_path.write_text(json.dumps({other_ids[2]: {"resolved": True}}), encoding="utf-8")
        # 官方标成 error 的题，单题报告是空文件；不能让它拖垮整批解析
        broken = reports / other_ids[1] / "report.json"
        broken.parent.mkdir(parents=True)
        broken.write_text("", encoding="utf-8")
        broken.with_name("run_instance.log").write_text(
            "2026-11-26 INFO >>>>> Patch Apply Failed: patch does not apply\n", encoding="utf-8"
        )
        (tmp_path / f"{model_dir}.{run_id}.json").write_text(
            json.dumps({"empty_patch_ids": [other_ids[0]], "error_ids": [other_ids[1]]}), encoding="utf-8"
        )

    name = f"sweb.eval.{INSTANCE}.{run_id}"
    calls = []
    socket = "unix:///run/user/1011/docker.sock"

    def fake_run(command, **kwargs):
        calls.append(command)
        if system == "Linux":
            assert (kwargs.get("env") or os.environ)["DOCKER_HOST"] == socket
        if "swebench.harness.run_evaluation" in command:
            if system == "Linux":
                assert kwargs["cwd"] == tmp_path.resolve()
            write_reports()
        names = f"{name}\n{name}.1764000000\nsweb.eval.{INSTANCE}.other.test\nsweb.eval.unselected-1.test\n"
        return subprocess.CompletedProcess(command, 0, stdout=names)

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setenv("DOCKER_HOST", socket)
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = grade(tmp_path, run_id=run_id, gold=gold, ids=ids if gold else None, workers=3)
    expected = {
        "resolved": False,
        "status": "unresolved",
        "f2p_failed": ["test_requests.py::RequestsTestCase::test_requests_history_is_saved"],
        "p2p_failed": [],
        "run_id": run_id,
    }
    if not gold:
        expected["patch_sha256"] = patch_digest("diff")
    assert result[INSTANCE] == expected
    assert [result[i]["status"] for i in other_ids] == ["empty_patch", "error", "resolved"]
    assert result[other_ids[1]]["failure_reason"] == "patch_apply_failed"
    assert result[other_ids[2]]["resolved"] is True
    # gold 和 Agent 成绩分文件保存，互不覆盖
    out, other = ("grade_gold.json", "grade.json") if gold else ("grade.json", "grade_gold.json")
    assert json.loads((tmp_path / out).read_text(encoding="utf-8")) == result
    assert not (tmp_path / other).exists()
    harness = [
        "-m", "swebench.harness.run_evaluation", "-d", "SWE-bench/SWE-bench_Verified",
        "-p", "gold" if gold else "preds.json", "-i", *ids,
        "--max_workers", "3", "-id", run_id, "--report_dir",
    ]
    if system == "Linux":
        grade_command = [sys.executable, *harness, "."]
    else:
        grade_command = [
            "docker", "run", "--rm", "-v", "/var/run/docker.sock:/var/run/docker.sock",
            "-v", f"{tmp_path.resolve()}:/work", "-w", "/work", "vca-grader",
            "python", *harness, "/work",
        ]
    assert calls == [
        grade_command,
        ["docker", "ps", "-a", "--filter", "name=sweb.eval.", "--format", "{{.Names}}"],
        ["docker", "rm", "-f", name, f"{name}.1764000000", "sweb.eval.unselected-1.test"],
    ]
    # 同一个 run_id 再评一次会让官方脚本复用旧报告，必须拒绝
    with pytest.raises(ValueError, match="already has reports"):
        grade(tmp_path, run_id=run_id, gold=gold, ids=ids if gold else None)


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_gold_check_reads_registry_and_cleans_up_when_harness_fails(tmp_path, monkeypatch, system):
    registry = tmp_path / "registry.json"
    write_registry(registry, [INSTANCE], dataset="verified", split="test", seed=1)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if "swebench.harness.run_evaluation" in command:
            raise subprocess.CalledProcessError(1, command)
        run_id = calls[0][calls[0].index("-id") + 1]
        return subprocess.CompletedProcess(command, 0, stdout=f"sweb.eval.{INSTANCE}.{run_id}\n")

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        gold_check(registry, tmp_path)
    assert calls[0][calls[0].index("-p") + 1 : calls[0].index("--max_workers")] == ["gold", "-i", INSTANCE]
    assert calls[-1][:3] == ["docker", "rm", "-f"]


def test_malformed_tests_status_only_marks_that_instance(tmp_path, monkeypatch):
    run_id = "bad"
    ok, bad = INSTANCE, "test__repo-9"

    def fake_run(command, **kwargs):
        if "swebench.harness.run_evaluation" in command:
            reports = tmp_path / "logs" / "run_evaluation" / run_id / "gold"
            for instance_id, report in {ok: {"resolved": True}, bad: {"resolved": True, "tests_status": [1]}}.items():
                (reports / instance_id).mkdir(parents=True)
                (reports / instance_id / "report.json").write_text(json.dumps({instance_id: report}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = grade(tmp_path, run_id=run_id, gold=True, ids=[ok, bad])
    assert result[ok]["status"] == "resolved" and result[bad]["status"] == "error"


def test_run_dir_lock_rejects_a_second_process(tmp_path):
    from vca.eval.lock import LOCK_NAME

    (tmp_path / LOCK_NAME).write_text("123", encoding="utf-8")
    with pytest.raises(RuntimeError, match="in use"):
        grade(tmp_path, run_id="x", gold=True, ids=[INSTANCE])
    assert (tmp_path / LOCK_NAME).exists()  # 别人的锁不能被删掉
