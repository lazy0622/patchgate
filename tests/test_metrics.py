"""Check offline summaries against a compact real-format trajectory fixture."""

import json
from pathlib import Path

import pytest

from vca.eval.grade import patch_digest
from vca.eval.metrics import compare, summarize

FIXTURES = Path(__file__).with_name("fixtures")
INSTANCE = "psf__requests-2317"


def test_summary_uses_assistant_usage_and_upstream_model_stats(tmp_path):
    fixture = json.loads((FIXTURES / "step0.traj.json").read_text(encoding="utf-8"))
    fixture["messages"].extend([
        {"role": "assistant", "extra": {"response": {"usage": {
            "prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": None,
        }}}},
        {"role": "assistant", "extra": {"response": {"usage": None}}},
        {"role": "tool", "extra": {"response": {"usage": {"prompt_tokens": 500}}}},
    ])
    instance_dir = tmp_path / INSTANCE
    instance_dir.mkdir()
    (instance_dir / f"{INSTANCE}.traj.json").write_text(json.dumps(fixture), encoding="utf-8")

    summary = summarize(tmp_path)
    assert summary["n"] == 1
    assert summary["resolved"] is None
    assert "未评分" in compare([tmp_path])
    assert summary["exit_status"] == {"Submitted": 1}
    assert summary["api_calls"] == {"mean": 21, "median": 21}
    assert summary["prompt_tokens"] == 4628
    assert summary["cached_tokens"] == 1664
    assert summary["completion_tokens"] == 206
    assert summary["cache_hit_rate"] == pytest.approx(1664 / 4628)
    assert summary["cost_litellm"] == pytest.approx(0.050575184)
    assert summary["cost_list_price"] == pytest.approx(0.004801456)
    (tmp_path / "preds.json").write_text(json.dumps({INSTANCE: {"model_patch": "diff"}}), encoding="utf-8")
    grade = {INSTANCE: {"resolved": True, "patch_sha256": patch_digest("diff")}}
    (tmp_path / "grade.json").write_text(json.dumps(grade), encoding="utf-8")
    assert summarize(tmp_path)["resolve_rate"] == 1
    # 重跑后补丁变了，旧成绩不能再算到新补丁上
    (tmp_path / "preds.json").write_text(json.dumps({INSTANCE: {"model_patch": "new diff"}}), encoding="utf-8")
    stale = summarize(tmp_path)
    assert stale["resolved"] == 0 and stale["graded"] == 0 and stale["partial"]


def test_denominator_is_the_registered_subset(tmp_path):
    ids = [f"repo__repo-{i}" for i in range(30)]
    (tmp_path / "run_meta.json").write_text(json.dumps({"registry_ids": ids}), encoding="utf-8")
    done = ids[:10]
    preds = {i: {"model_patch": f"p{i}"} for i in done}
    (tmp_path / "preds.json").write_text(json.dumps(preds), encoding="utf-8")
    grades = {i: {"resolved": n < 5, "patch_sha256": patch_digest(f"p{i}")} for n, i in enumerate(done)}
    (tmp_path / "grade.json").write_text(json.dumps(grades), encoding="utf-8")
    summary = summarize(tmp_path)
    # 跑完 10 题、解决 5 题：解决率是 5/30，不是 5/10
    assert summary["n"] == 30 and summary["graded"] == 10 and summary["partial"]
    assert summary["resolve_rate"] == pytest.approx(5 / 30)
    assert summary["exit_status"] == {"NotRun": 30}
    assert "已评 10/30" in compare([tmp_path])


def test_grading_errors_are_not_counted_as_graded(tmp_path):
    ids = ["a__a-1", "b__b-2"]
    (tmp_path / "run_meta.json").write_text(json.dumps({"registry_ids": ids}), encoding="utf-8")
    (tmp_path / "preds.json").write_text(json.dumps({i: {"model_patch": i} for i in ids}), encoding="utf-8")
    grades = {
        ids[0]: {"resolved": True, "status": "resolved", "patch_sha256": patch_digest(ids[0])},
        ids[1]: {"resolved": False, "status": "error", "patch_sha256": patch_digest(ids[1])},
    }
    (tmp_path / "grade.json").write_text(json.dumps(grades), encoding="utf-8")
    summary = summarize(tmp_path)
    assert summary["graded"] == 1 and summary["grade_errors"] == 1 and summary["partial"]
    assert summary["resolve_rate"] == 0.5


def test_explicit_empty_registry_does_not_fall_back_to_leftover_trajectories(tmp_path):
    (tmp_path / "run_meta.json").write_text(json.dumps({"registry_ids": []}), encoding="utf-8")
    (tmp_path / "x__x-1").mkdir()
    (tmp_path / "x__x-1" / "x__x-1.traj.json").write_text("{}", encoding="utf-8")
    assert summarize(tmp_path)["n"] == 0
