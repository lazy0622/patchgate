"""Classify a stored mini-SWE-agent trajectory against its official score."""

import json
import re
import shlex
from pathlib import PurePosixPath

from vca.attribution.taxonomy import AttributionRecord, FailureLabel
from vca.eval.grade import patch_digest

BUDGET_EXITS = {"LimitsExceeded", "TimeExceeded"}
DIFF_HEADER = re.compile(r"^diff --git (.+)$", re.MULTILINE)
UNIFIED_HEADER = re.compile(r"^(?:---|\+\+\+) (?:[ab]/)([^\t\n]+)", re.MULTILINE)
TEST_COMMAND = re.compile(
    r"(?:^|[;&|\n])\s*(?:env\s+|(?:\w+=\S+\s+))*"
    r"(?:pytest\b|(?:python[\d.]*\s+(?:-m\s+)?)(?:pytest|unittest|django\s+test)\b"
    r"|(?:python[\d.]*\s+)?(?:[\w./-]*/)?(?:bin/test|runtests\.py|repro[\w.-]*\.(?:py|sh))\b"
    r"|(?:bash|sh)\s+[\w./-]*repro[\w.-]*\.sh\b"
    r"|(?:tox|nox)\b|make\s+(?:test|check)\b)"
)
INLINE_REPRO = re.compile(r"\bpython[\d.]*\s+-\s*<<[^\n]+\n[\s\S]*?^[ \t]*assert\s+", re.MULTILINE)
MUTATION = re.compile(
    r"(?:^|[;&|\n])\s*(?:git\s+(?:apply|restore|checkout)\b|patch\b"
    r"|sed\s+(?:\S+\s+)*-i\b|(?:cp|mv|rm|tee)\b)"
    r"|\.(?:write_text|write_bytes|write|unlink)\("
    r"|\bopen\([^\n]*,\s*['\"][wax][^'\"]*['\"]"
)
FAILED_TEST_OUTPUT = re.compile(
    r"^Traceback \(most recent call last\):|^(?:FAIL|ERROR):|^FAILED(?:\s|\()"
    r"|^\s*(?:=+\s*)?(?:\d+\s+\w+,\s*)*\d+\s+(?:failed|errors?)\b",
    re.MULTILINE,
)


def _changed_files(patch: str) -> set[str]:
    files = set()
    for header in DIFF_HEADER.findall(patch):
        try:
            paths = shlex.split(header)
        except ValueError:
            continue
        if len(paths) == 2:
            files.update(path[2:] for path in paths if path.startswith(("a/", "b/")))
        elif " b/" in header:
            old, new = header.split(" b/", 1)
            if old.startswith("a/"):
                files.update((old[2:], new))
    return files or set(UNIFIED_HEADER.findall(patch))


def _is_test_file(path: str) -> bool:
    file = PurePosixPath(path)
    return (
        bool({"test", "tests"} & set(file.parts[:-1]))
        or file.name == "conftest.py"
        or (file.suffix == ".py" and (file.stem.startswith("test_") or file.stem.endswith("_test")))
    )


def _mutates_source(command: str, files: set[str]) -> bool:
    if re.search(r"(?:^|[;&|\n])\s*(?:git\s+apply|patch)\s+(?!-{1,2}(?:check|dry-run)\b)", command):
        return True
    for path in files:
        if path not in command:
            continue
        if MUTATION.search(command) or re.search(rf"(?<![<>])>{{1,2}}\s*['\"]?{re.escape(path)}\b", command):
            return True
    return False


def _verification(messages: list[dict], files: set[str]) -> tuple[bool, str]:
    commands = {}
    last_edit = None
    checks = {}
    for index, message in enumerate(messages, 1):
        if message.get("role") == "assistant":
            for action in (message.get("extra") or {}).get("actions") or []:
                commands[action.get("tool_call_id")] = action.get("command", "")
            for call in message.get("tool_calls") or []:
                if call.get("id") in commands:
                    continue
                try:
                    args = json.loads((call.get("function") or {}).get("arguments", "{}"))
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(args, dict):
                    commands[call.get("id")] = args.get("command", "")
        if message.get("role") != "tool":
            continue
        command = commands.get(message.get("tool_call_id"), "")
        if not isinstance(command, str) or not command:
            continue
        extra = message.get("extra") or {}
        code = extra.get("returncode")
        output = extra.get("raw_output") or message.get("content") or ""
        if code is None:
            match = re.search(r"<returncode>(-?\d+)</returncode>", message.get("content") or "")
            code = int(match.group(1)) if match else None
        if code is None or code == -1:
            continue
        edited = _mutates_source(command, files)
        if edited:
            last_edit = index
            checks.clear()
        check = TEST_COMMAND.search(command)
        if (check and (not edited or not _mutates_source(command[check.start():], files))) or (
            not edited and INLINE_REPRO.search(command)
        ):
            failed = code != 0 or bool(FAILED_TEST_OUTPUT.search(output))
            checks[command] = (index, failed)

    failed_at = [index for index, failed in checks.values() if failed]
    if failed_at:
        return False, f"verification failed at tool message {max(failed_at)}"
    if checks and last_edit is not None:
        return True, f"verification passed at tool message {max(index for index, _ in checks.values())}"
    if checks:
        return True, "verification passed; last source edit could not be located"
    if last_edit is not None:
        return False, f"no verification after the source edit at tool message {last_edit}"
    return False, "no verification found in the trajectory"


def classify_trajectory(traj: dict, eval_item: dict | None, gold_meta: dict | None = None) -> AttributionRecord:
    info = traj.get("info") or {}
    instance_id = traj.get("instance_id") or info["instance_id"]
    patch = info.get("submission") or ""
    fallback = bool(info.get("fallback_submit"))
    repaired = bool(info.get("submit_repaired"))
    submission_evidence = (f"fallback submission: {info.get('fallback_reason', 'unknown')}",) if fallback else ()
    if repaired:
        submission_evidence += (f"submission repaired: {info.get('submit_repair_reason', 'unknown')}",)
    if eval_item is None:
        return AttributionRecord(instance_id, None, None, (), ("official grade is missing",) + submission_evidence, 0.0, True, fallback, repaired)
    if "patch_sha256" in eval_item and eval_item["patch_sha256"] != patch_digest(patch):
        return AttributionRecord(instance_id, None, None, (), ("grade patch digest differs from submission",) + submission_evidence, 0.0, True, fallback, repaired)
    if eval_item.get("resolved") is True:
        return AttributionRecord(instance_id, True, None, (), ("official grade resolved",) + submission_evidence, 1.0, False, fallback, repaired)

    exit_status = info.get("exit_status")
    status = eval_item.get("status")
    reason = eval_item.get("failure_reason")
    findings = {}
    if exit_status == "RepeatedFormatError":
        findings[FailureLabel.FORMAT_ERROR] = f"exit_status={exit_status}"
    elif (exit_status and exit_status not in BUDGET_EXITS | {"Submitted", "Unknown"}) or (
        status == "error" and reason != "patch_apply_failed"
    ):
        error = info.get("exception_str") or reason or status
        findings[FailureLabel.ENV_INFRA] = f"exit={exit_status or 'Unknown'}, grade={error}"
    if exit_status in BUDGET_EXITS:
        findings[FailureLabel.BUDGET_EXCEEDED] = f"exit_status={exit_status}"

    files = _changed_files(patch)
    tests = sorted(path for path in files if _is_test_file(path))
    if not patch.strip() or status == "empty_patch":
        findings[FailureLabel.INVALID_PATCH] = "empty submission"
    elif reason == "patch_apply_failed":
        findings[FailureLabel.INVALID_PATCH] = "official harness could not apply the patch"
    elif tests:
        findings[FailureLabel.INVALID_PATCH] = f"submitted patch changes test files: {', '.join(tests)}"

    verification = None
    if patch.strip() and exit_status in (None, "Submitted"):
        verified, verification = _verification(traj.get("messages") or [], files)
        if not verified:
            findings[FailureLabel.UNVERIFIED_SUBMIT] = verification
    if failures := eval_item.get("p2p_failed"):
        findings[FailureLabel.REGRESSION] = f"PASS_TO_PASS failed: {', '.join(failures)}"
    gold_files = _changed_files((gold_meta or {}).get("patch") or "")
    if files and gold_files and files.isdisjoint(gold_files):
        findings[FailureLabel.LOCALIZATION_ERROR] = (
            f"changed {', '.join(sorted(files))}; gold changes {', '.join(sorted(gold_files))}"
        )

    if not findings:
        failures = eval_item.get("f2p_failed") or []
        findings[FailureLabel.INCORRECT_FIX] = (
            f"FAIL_TO_PASS failed: {', '.join(failures)}" if failures else "official grade unresolved"
        )
    primary, *secondary = [label for label in FailureLabel if label in findings]
    evidence = tuple(findings[label] for label in (primary, *secondary))
    if verification and FailureLabel.UNVERIFIED_SUBMIT not in findings:
        evidence += (verification,)
    needs_human = primary in {FailureLabel.UNVERIFIED_SUBMIT, FailureLabel.LOCALIZATION_ERROR, FailureLabel.INCORRECT_FIX}
    return AttributionRecord(instance_id, False, primary, tuple(secondary), evidence + submission_evidence, 0.7 if needs_human else 1.0, needs_human, fallback, repaired)
