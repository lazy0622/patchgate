"""Run the official SWE-bench Verified harness in Linux and normalize its reports."""

import argparse
import hashlib
import json
import logging
import platform
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from vca.eval.lock import run_dir_lock
from vca.eval.subset import load_registry

DATASET = "SWE-bench/SWE-bench_Verified"
GRADER_IMAGE = "vca-grader"
CONTAINER_PREFIX = "sweb.eval."
PATCH_APPLY_FAILED = ">>>>> Patch Apply Failed:"


def _cleanup(run_id: str) -> None:
    try:
        result = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"name={CONTAINER_PREFIX}", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        # 官方容器名是 sweb.eval.<instance>.<run_id>，重名时会再追加 .<时间戳>
        pattern = re.compile(rf"{re.escape(CONTAINER_PREFIX)}[^.]+\.{re.escape(run_id)}(\.[0-9]+)?")
        names = [name for name in result.stdout.splitlines() if pattern.fullmatch(name)]
        if names:
            subprocess.run(["docker", "rm", "-f", *names], timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        logging.warning("Could not clean up grading containers for %s: %s", run_id, error)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def patch_digest(patch: str | None) -> str:
    """评分结果绑定到被评分的补丁内容；补丁变了，旧成绩就作废。"""
    return hashlib.sha256((patch or "").encode("utf-8")).hexdigest()


def result_file(gold: bool) -> str:
    return "grade_gold.json" if gold else "grade.json"


def grade(
    run_dir: Path, *, run_id: str, gold: bool = False, ids: list[str] | None = None, workers: int = 2
) -> dict[str, dict]:
    run_dir = run_dir.resolve()
    with run_dir_lock(run_dir):
        return _grade_locked(run_dir, run_id=run_id, gold=gold, ids=ids, workers=workers)


def _parse_report(report_path: Path, instance_id: str) -> tuple[str, list, list]:
    """Return (status, f2p_failed, p2p_failed); any malformed report only marks this instance as error."""
    try:
        report = _read_json(report_path).get(instance_id, {})
        if report.get("infra_failure") or not isinstance(report.get("resolved"), bool):
            return "error", [], []
        tests = report.get("tests_status") or {}
        f2p = list((tests.get("FAIL_TO_PASS") or {}).get("failure") or [])
        p2p = list((tests.get("PASS_TO_PASS") or {}).get("failure") or [])
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError, TypeError):
        return "error", [], []
    return ("resolved" if report["resolved"] else "unresolved"), f2p, p2p


def _grade_locked(run_dir: Path, *, run_id: str, gold: bool, ids: list[str] | None, workers: int) -> dict[str, dict]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run_id must be a nonempty Docker-compatible name")

    preds_path = run_dir / "preds.json"
    if (not gold or ids is None) and not preds_path.is_file():
        raise FileNotFoundError("preds.json is required unless grading explicit IDs with gold patches")
    preds = _read_json(preds_path) if not gold or ids is None else {}
    selected = list(dict.fromkeys(ids if ids is not None else preds))
    if not gold and (missing := set(selected) - preds.keys()):
        raise ValueError(f"Missing predictions for: {', '.join(sorted(missing))}")

    reports = run_dir / "logs" / "run_evaluation" / run_id
    if reports.exists():
        # 官方脚本看到已有报告会跳过该题，复用 run_id 会让新补丁沿用旧成绩
        raise ValueError(f"run_id {run_id!r} already has reports in {run_dir}; use a new run_id")

    if selected:
        harness = [
            "-m", "swebench.harness.run_evaluation",
            "-d", DATASET, "-p", "gold" if gold else "preds.json",
            "-i", *selected, "--max_workers", str(workers), "-id", run_id,
        ]
        try:
            if platform.system() == "Linux":
                # The harness's docker.from_env() and the cleanup CLI inherit DOCKER_HOST.
                subprocess.run([sys.executable, *harness, "--report_dir", "."], cwd=run_dir, check=True)
            else:
                subprocess.run(
                    [
                        "docker", "run", "--rm",
                        "-v", "/var/run/docker.sock:/var/run/docker.sock",
                        "-v", f"{run_dir}:/work", "-w", "/work", GRADER_IMAGE,
                        "python", *harness, "--report_dir", "/work",
                    ],
                    check=True,
                )
        finally:
            _cleanup(run_id)

    models = {
        instance_id: "gold" if gold else preds[instance_id]["model_name_or_path"].replace("/", "__")
        for instance_id in selected
    }
    # 官方汇总以预测文件里第一个模型命名，所以按完整预测文件的模型集合去找
    all_models = set(models.values()) | {p["model_name_or_path"].replace("/", "__") for p in preds.values()}
    summaries = [_read_json(run_dir / f"{model}.{run_id}.json") for model in all_models]
    empty_ids = {i for report in summaries for i in report.get("empty_patch_ids", [])}
    error_ids = {
        i for report in summaries for key in ("error_ids", "infra_failure_ids") for i in report.get(key, [])
    }
    failure_reasons = {
        i: reason for report in summaries for i, reason in report.get("infra_failure_reasons", {}).items()
    }

    results = {}
    for instance_id, model in models.items():
        f2p, p2p = [], []
        instance_logs = reports / model / instance_id
        if instance_id in empty_ids:
            status = "empty_patch"
        elif instance_id in error_ids:
            status = "error"
        else:
            status, f2p, p2p = _parse_report(instance_logs / "report.json", instance_id)
        results[instance_id] = {
            "resolved": status == "resolved",
            "f2p_failed": f2p,
            "p2p_failed": p2p,
            "status": status,
            "run_id": run_id,
        }
        reason = failure_reasons.get(instance_id)
        if status == "error":
            log = instance_logs / "run_instance.log"
            if log.is_file() and PATCH_APPLY_FAILED in log.read_text(encoding="utf-8", errors="replace"):
                reason = "patch_apply_failed"
        if reason:
            results[instance_id]["failure_reason"] = reason
        if not gold:
            results[instance_id]["patch_sha256"] = patch_digest(preds[instance_id].get("model_patch"))

    # 增量合并：只覆盖本次评分的题，其余题的旧成绩保留（各自带着补丁摘要，汇总时再核对）
    out = run_dir / result_file(gold)
    merged = {**_read_json(out), **results}
    out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return results


def gold_check(registry_or_ids, workdir: Path, workers: int = 2) -> dict[str, bool]:
    ids = load_registry(Path(registry_or_ids)) if isinstance(registry_or_ids, (str, Path)) else registry_or_ids
    results = grade(workdir, run_id=f"gold-{uuid4().hex}", gold=True, ids=ids, workers=workers)
    return {instance_id: item["resolved"] for instance_id, item in results.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--gold", action="store_true")
    parser.add_argument("--gold-check", action="store_true")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    if args.gold_check:
        if args.ids is None or args.workdir is None:
            parser.error("--gold-check requires --ids and --workdir")
        results = gold_check(args.ids, args.workdir, workers=args.workers)
    else:
        if args.run_dir is None:
            parser.error("--run-dir is required for grading")
        results = grade(
            args.run_dir, run_id=uuid4().hex, gold=args.gold, ids=args.ids, workers=args.workers
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
