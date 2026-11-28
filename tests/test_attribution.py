import json
from pathlib import Path

import pytest

from vca.attribution.__main__ import main
from vca.attribution.agreement import compute_agreement
from vca.attribution.classifier import classify_trajectory
from vca.attribution.taxonomy import FailureLabel as Label

FIXTURES = Path(__file__).with_name("fixtures")
PILOT = json.loads((FIXTURES / "dev_pilot_attribution.json").read_text(encoding="utf-8"))
PATCH = "diff --git a/package/core.py b/package/core.py\n"
UNRESOLVED = {"resolved": False, "status": "unresolved", "f2p_failed": ["test_target"]}


def _command(n, command, code=0, output=""):
    call_id = f"call_{n}"
    return [
        {"role": "assistant", "extra": {"actions": [{"tool_call_id": call_id, "command": command}]}},
        {"role": "tool", "tool_call_id": call_id, "extra": {"returncode": code, "raw_output": output}},
    ]


def _trajectory(*messages, exit_status="Submitted", patch=PATCH):
    return {"instance_id": "repo__project-1", "info": {"exit_status": exit_status, "submission": patch},
            "messages": list(messages)}


@pytest.mark.parametrize(
    ("instance_id", "label"),
    [
        ("django__django-10880", None),
        ("django__django-14007", Label.BUDGET_EXCEEDED),
        ("sympy__sympy-20428", Label.INCORRECT_FIX),
    ],
)
def test_real_dev_pilot_trajectories(instance_id, label):
    item = PILOT[instance_id]
    record = classify_trajectory(item["traj"], item["grade"])
    assert record.primary_label == label
    assert record.resolved is (label is None)
    assert record.evidence


@pytest.mark.parametrize(
    ("traj", "grade", "gold_meta", "label"),
    [
        (_trajectory(exit_status="DockerException", patch=""), UNRESOLVED, None, Label.ENV_INFRA),
        (_trajectory(exit_status="RepeatedFormatError", patch=""), UNRESOLVED, None, Label.FORMAT_ERROR),
        (_trajectory(exit_status="RepeatedFormatError"), {"resolved": True}, None, None),
        (_trajectory(), {"status": "error", "failure_reason": "patch_apply_failed"}, None, Label.INVALID_PATCH),
        (_trajectory(patch="diff --git a/tests/test_core.py b/tests/test_core.py\n"),
         UNRESOLVED, None, Label.INVALID_PATCH),
        (_trajectory(*_command(1, "pytest -q"), *_command(2, "sed -i 's/x/y/' package/core.py")),
         UNRESOLVED, None, Label.UNVERIFIED_SUBMIT),
        (_trajectory(*_command(1, "pytest -q | tail -8", output="=== 1 passed, 1 failed ===")),
         UNRESOLVED, None, Label.UNVERIFIED_SUBMIT),
        (_trajectory(*_command(1, "pytest -q")), {**UNRESOLVED, "p2p_failed": ["test_existing"]},
         None, Label.REGRESSION),
        (_trajectory(*_command(1, "python /tmp/repro.py")), UNRESOLVED,
         {"patch": "diff --git a/package/api.py b/package/api.py\n"}, Label.LOCALIZATION_ERROR),
        (_trajectory(*_command(1, "sed -i 's/x/y/' package/core.py && pytest -q")), UNRESOLVED,
         {"patch": PATCH}, Label.INCORRECT_FIX),
    ],
)
def test_attribution_taxonomy(traj, grade, gold_meta, label):
    record = classify_trajectory(traj, grade, gold_meta)
    assert record.primary_label == label
    assert record.evidence


def test_precedence_and_stale_grade():
    grade = {**UNRESOLVED, "p2p_failed": ["test_existing"]}
    record = classify_trajectory(_trajectory(), grade, {"patch": "diff --git a/other.py b/other.py\n"})
    assert record.primary_label == Label.UNVERIFIED_SUBMIT
    assert record.secondary_labels == (Label.REGRESSION, Label.LOCALIZATION_ERROR)
    stale = classify_trajectory(_trajectory(), {**grade, "patch_sha256": "old"})
    assert stale.primary_label is None and stale.resolved is None and stale.needs_human


def test_cli_uses_grade_and_trajectories(tmp_path, capsys):
    grades = {}
    for instance_id, item in PILOT.items():
        path = tmp_path / instance_id / f"{instance_id}.traj.json"
        path.parent.mkdir()
        path.write_text(json.dumps(item["traj"]), encoding="utf-8")
        grades[instance_id] = item["grade"]
    (tmp_path / "grade.json").write_text(json.dumps(grades), encoding="utf-8")
    main([str(tmp_path)])
    output = capsys.readouterr().out
    assert "| RESOLVED | 1 |" in output
    assert "| BUDGET_EXCEEDED | 1 |" in output
    assert "| INCORRECT_FIX | 1 |" in output
    assert "FAIL_TO_PASS failed: test_issue_20427" in output


def test_agreement_on_paired_human_labels():
    records = [classify_trajectory(row["traj"], row["grade"]) for row in PILOT.values()]
    labels = {"django__django-14007": Label.BUDGET_EXCEEDED, "sympy__sympy-20428": Label.BUDGET_EXCEEDED}
    report = compute_agreement(records, labels)
    assert report.accuracy == 0.5
    assert report.cohen_kappa == 0.0
    assert report.confusion_matrix[Label.BUDGET_EXCEEDED][Label.INCORRECT_FIX] == 1
    assert report.disagreements == ("sympy__sympy-20428",)
    single = compute_agreement(records, {"django__django-14007": Label.BUDGET_EXCEEDED})
    assert single.accuracy == 1.0 and single.cohen_kappa is None
