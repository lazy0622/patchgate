import json

from vca.eval.cache_simulator import prefix_hits, replay, summarize_replay
from vca.eval.v2_report import _gate_and_compaction, paired_sign


def test_cache_prefix_rounds_down_and_reserves_last_prompt_token():
    assert prefix_hits([1, 2, 3, 4, 5], [1, 2, 3, 9, 6], block_size=2) == 2
    assert prefix_hits([1, 2, 3, 4], [1, 2, 3, 4], block_size=2) == 2
    assert prefix_hits([], [1, 2, 3, 4], block_size=2) == 0


def test_cache_calibration_keeps_measured_prompt_length_fixed_for_hit_error():
    result = summarize_replay({"A": {"requests": [{
        "simulated_prompt": 2300, "simulated_hits": 1056, "simulated_misses": 1244,
        "actual_prompt": 2330, "actual_hits": 2112,
    }]}})
    assert result["mean_absolute_prompt_error"] == 30
    assert result["mean_absolute_hit_error"] == 1056
    assert result["actual_misses"] == 218
    assert result["predicted_misses_at_actual_prompt_size"] == 1274


def test_sign_test_uses_one_difference_per_paired_instance():
    scores = {"before": {"a": 0, "b": 2, "c": 1}, "after": {"a": 3, "b": 3, "c": 1}}
    assert paired_sign(scores, "before", "after") == {
        "wins": 2, "ties": 1, "losses": 0, "two_sided_p": 0.5,
        "differences": {"a": 3, "b": 1, "c": 0},
    }


def test_reporting_counts_historical_and_retried_truncation(tmp_path):
    old_error = {"role": "user", "extra": {
        "interrupt_type": "FormatError",
        "response": {"choices": [{"finish_reason": "tool_calls"}], "usage": {"completion_tokens": 1024}},
    }}
    success = {"role": "assistant", "extra": {
        "truncation_retry": {"retry_truncated": False, "first_usage": {"completion_tokens": 1024}},
        "response": {"usage": {"completion_tokens": 1200}},
    }}
    failure = {"role": "user", "extra": {
        "interrupt_type": "FormatError",
        "truncated_tool_call": True,
        "truncation_retry": {"retry_truncated": True, "first_usage": {"completion_tokens": 1024}},
        "response": {"usage": {"completion_tokens": 4096}},
    }}
    trajectory = {
        "info": {"config": {"agent": {"step_output_tokens": 1024}, "model": {}}},
        "messages": [{"role": "user", "content": "task"}, old_error, success, failure],
    }
    path = tmp_path / "repo__repo-1" / "repo__repo-1.traj.json"
    path.parent.mkdir()
    path.write_text(json.dumps(trajectory), encoding="utf-8")

    report = _gate_and_compaction(tmp_path, {"repo__repo-1": {"resolved": False}})
    assert report["first_truncated_steps"] == 3
    assert report["truncation_retries"] == 2
    assert report["retry_truncated_steps"] == report["truncated_tool_calls"] == 1
    rows = replay(trajectory, lambda messages, options: list(range(1200)))["requests"]
    assert [row["step"] for row in rows] == [1, 2, 2, 3, 3]
    assert [row["completion"] for row in rows] == [1024, 1024, 1200, 1024, 4096]
    assert rows[2]["simulated_hits"] == 1056
