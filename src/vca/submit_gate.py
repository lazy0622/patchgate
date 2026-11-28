"""Check submissions using the task checkout and its public tests."""

import re
import shlex
import time
from pathlib import PurePosixPath

from vca.visibility import head_tail, is_verification


DIFF = "git diff --no-ext-diff --no-color --binary HEAD --"
CHANGES = "git diff --no-ext-diff --name-status --no-renames -z HEAD --"
TREE = "git ls-tree -r --name-only -z HEAD"
TEST_PATTERNS = (
    "**/tests/**", "**/test/**", "**/test_*.py", "**/*_test.py", "**/tests.py", "**/test.py",
)
FINGERPRINT = (
    "set -o pipefail; " + DIFF + " . "
    + shlex.join(f":(exclude,glob){pattern}" for pattern in TEST_PATTERNS) + " | sha256sum"
)
PYTEST_FAILURE = re.compile(r"^(?:FAILED|ERROR(?: collecting)?) (\S+)", re.M)
DJANGO_FAILURE = re.compile(r"^(?:FAIL|ERROR): (\S+) \(([^)]+)\)", re.M)
SMOKE_READY = "VCA_SMOKE_START\n"


def _is_test(path):
    parts = PurePosixPath(path).parts
    name = parts[-1]
    return (
        any(part in {"test", "tests"} for part in parts[:-1])
        or name in {"tests.py", "test.py"}
        or name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))
    )


def select_tests(changes, tracked):
    """Find up to two public test files for the modified Python modules."""
    django = "django/__init__.py" in tracked and "tests/runtests.py" in tracked
    candidates = [PurePosixPath(path) for path in tracked if path.endswith(".py") and _is_test(path)]
    matches = {}
    for path in changes:
        source = PurePosixPath(path)
        if source.suffix != ".py" or _is_test(path):
            continue
        for test in candidates:
            exact = test.stem in {f"test_{source.stem}", f"{source.stem}_test"}
            django_app = (
                django and test.parts[0] == "tests" and len(test.parts) > 2
                and test.parts[1].removesuffix("_tests") in source.parts[1:-1]
            )
            if not (exact or django_app):
                continue
            proximity = len(set(source.parts[:-1]) & set(test.parts[:-1]))
            score = (not exact, -proximity, len(test.parts), test.as_posix())
            matches[test] = min(score, matches.get(test, score))
    paths = sorted(matches, key=matches.get)[:2]
    if django:
        paths = [path for path in paths if len(path.parts) > 2 and path.parts[0] == "tests"]
        modules = [path.relative_to("tests").with_suffix("").as_posix().replace("/", ".") for path in paths]
        command = shlex.join(["python", "tests/runtests.py", "--parallel", "1", *modules])
    else:
        command = shlex.join(["pytest", "-q", "--tb=short", *(path.as_posix() for path in paths)])
    return [path.as_posix() for path in paths], command, django


def _failure_ids(output, django):
    if django:
        return {" ".join(match) for match in DJANGO_FAILURE.findall(output)}
    return set(PYTEST_FAILURE.findall(output))


def _smoke_snapshot(env, command, remaining, candidate):
    # Both runs use temporary exports. Test runners may write files or fail
    # mid-run without changing the real index, files, or untracked repros.
    apply = f'{DIFF} | (cd "$snapshot" && git apply --binary -) || exit 70' if candidate else ""
    script = f'''
set -o pipefail
snapshot=$(mktemp -d) || exit 70
trap 'rm -rf -- "$snapshot"' EXIT
git archive HEAD | tar -x -C "$snapshot" || exit 70
{apply}
cd "$snapshot" || exit 70
export PYTHONPATH="$snapshot:$snapshot/src${{PYTHONPATH:+:$PYTHONPATH}}"
printf 'VCA_SMOKE_START\n'
{command}
'''
    return env.execute(
        {"command": shlex.join(["timeout", "--kill-after=1s", f"{remaining}s", "bash", "-c", script])},
        timeout=remaining + 2,
    )


def _test_output(result):
    _, marker, output = result.get("output", "").partition(SMOKE_READY)
    if marker and result.get("returncode") not in {-1, 124, 137, None}:
        return output
    return None


def _smoke_check(env, command, django, timeout):
    deadline = time.monotonic() + timeout
    candidate = _smoke_snapshot(env, command, timeout, candidate=True)
    candidate_output = _test_output(candidate)
    check = {"status": "inconclusive", "candidate_exit": candidate.get("returncode")}
    if candidate_output is None:
        check["detail"] = head_tail(candidate.get("exception_info") or candidate.get("output", ""), 1400)
        return check
    if candidate["returncode"] == 0:
        return {**check, "status": "passed"}

    check["detail"] = head_tail(candidate_output, 1400)
    remaining = int(deadline - time.monotonic())
    if remaining <= 0:
        return check
    baseline = _smoke_snapshot(env, command, remaining, candidate=False)
    baseline_output = _test_output(baseline)
    check["baseline_exit"] = baseline.get("returncode")
    if baseline_output is None:
        return check
    if baseline["returncode"] == 0:
        return {**check, "status": "failed"}

    before = _failure_ids(baseline_output, django)
    after = _failure_ids(candidate_output, django)
    if before and after:
        new = sorted(after - before)
        check.update(
            status="failed" if new else "preexisting",
            baseline_failures=sorted(before), new_failures=new,
        )
    return check


class SubmitGate:
    def __init__(self, env, smoke_timeout):
        self.env = env
        self.smoke_timeout = smoke_timeout
        self.fingerprint = None
        self.verified = False
        self.fingerprint_calls = 0
        self.fingerprint_elapsed_s = 0.0
        self.events = []
        self.rejections = 0
        self.test_edit_rejected = False

    def track(self, command="", returncode=None):
        started = time.monotonic()
        result = self.env.execute({"command": FINGERPRINT}, timeout=10)
        self.fingerprint_calls += 1
        self.fingerprint_elapsed_s += time.monotonic() - started
        fingerprint = result.get("output", "").split()
        fingerprint = fingerprint[0] if result.get("returncode") == 0 and fingerprint else None
        if fingerprint is None or fingerprint != self.fingerprint:
            self.verified = False
        elif returncode == 0 and is_verification(command):
            self.verified = True
        self.fingerprint = fingerprint

    def check(self, remaining_steps, remaining_s):
        started = time.monotonic()
        tracking_before = self.fingerprint_elapsed_s
        checks, reasons = {}, []
        bypass = None
        if self.rejections >= 2:
            bypass = "rejection_limit"
        elif remaining_steps is not None and remaining_steps < 3:
            bypass = "step_budget"
        elif remaining_s is not None and remaining_s < 90:
            bypass = "time_budget"
        if bypass:
            checks = {name: {"status": "skipped"} for name in (
                "worktree_diff", "test_edits", "verification", "smoke",
            )}
        else:
            self._check_worktree(checks, reasons)
            if "test_edits" in reasons:
                self.test_edit_rejected = True
        event = {
            "attempt": len(self.events) + 1, "checks": checks, "reasons": reasons,
            "decision": "rejected" if reasons else "allowed", "bypass": bypass,
            "elapsed_s": time.monotonic() - started,
            "fingerprint_elapsed_s": self.fingerprint_elapsed_s - tracking_before,
        }
        self.events.append(event)
        self.rejections += bool(reasons)
        return event

    def _check_worktree(self, checks, reasons):
        result = self.env.execute({"command": CHANGES}, timeout=10)
        entries = (result.get("output") or "").rstrip("\0").split("\0")
        changes = dict(zip(entries[1::2], entries[::2]))
        status = "unavailable" if result.get("returncode") != 0 else "passed" if changes else "empty"
        checks["worktree_diff"] = {"status": status, "files": sorted(changes)}
        if status != "passed":
            reasons.append("worktree_diff")

        tests = sorted(path for path, change in changes.items() if _is_test(path) and change != "A")
        status = "waived" if tests and self.test_edit_rejected else "failed" if tests else "passed"
        checks["test_edits"] = {"status": status, "files": tests}
        if status == "failed":
            reasons.append("test_edits")

        self.track()
        checks["verification"] = {"status": "passed" if self.verified else "failed"}
        if not self.verified:
            reasons.append("verification")

        checks["smoke"] = {"status": "no_matching_tests"}
        if any(path.endswith(".py") and not _is_test(path) for path in changes):
            tree = self.env.execute({"command": TREE}, timeout=10)
            if tree.get("returncode") != 0:
                checks["smoke"] = {"status": "inconclusive"}
                return
            paths, command, django = select_tests(changes, tree.get("output", "").split("\0"))
            if paths:
                checks["smoke"] = {
                    "paths": paths, "command": command,
                    **_smoke_check(self.env, command, django, self.smoke_timeout),
                }
                if checks["smoke"]["status"] == "failed":
                    reasons.append("smoke")

    def feedback(self, event):
        checks = event["checks"]
        lines = ["Submission rejected. Continue from the current worktree and submit again."]
        if "worktree_diff" in event["reasons"]:
            lines.append(f"git diff HEAD is {checks['worktree_diff']['status']}; leave a nonempty patch.")
        if "test_edits" in event["reasons"]:
            files = ", ".join(checks["test_edits"]["files"])
            lines.append(f"Restore existing tests ({files}), or explain why they must change before resubmitting.")
        if "verification" in event["reasons"]:
            lines.append("Run a test or reproduction command successfully after the last tracked source change.")
        if "smoke" in event["reasons"]:
            smoke = checks["smoke"]
            lines.append(f"Public smoke tests failed: {smoke['command']}\n{smoke['detail']}")
        return "\n".join(lines)
