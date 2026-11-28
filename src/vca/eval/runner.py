"""Prefetch SWE-bench images and run the registered instances with mini-SWE-agent."""

import argparse
import json
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

from minisweagent import __version__
from minisweagent.config import get_config_from_spec
from minisweagent.environments.docker import DockerEnvironmentConfig
from minisweagent.models import get_model
from minisweagent.run.benchmarks.swebench import (
    DATASET_MAPPING,
    DEFAULT_CONFIG_FILE,
    get_sb_environment,
    get_swebench_docker_image_name,
    remove_from_preds_file,
    update_preds_file,
)
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent
from minisweagent.utils.log import logger
from minisweagent.utils.serialize import recursive_merge
from rich.live import Live

from vca.agent import ControlledAgent
from vca.eval.lock import run_dir_lock
from vca.eval.subset import _read_registry

ENV_CLASS = "vca.env.WindowsSafeDockerEnv"
DEFAULT_AGENT_CLASS = "vca.eval.runner.ProgressAgent"
PUBLIC_INSTANCE_FIELDS = ("instance_id", "repo", "base_commit", "problem_statement", "image_name", "docker_image")


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class ProgressAgent(ControlledAgent):
    """Use the upstream benchmark agent's per-step progress reporting."""


def _prefetch(instances: list[dict], env_config: dict) -> None:
    executable = env_config.get("executable", DockerEnvironmentConfig.model_fields["executable"].default)
    timeout = env_config.get("pull_timeout", DockerEnvironmentConfig.model_fields["pull_timeout"].default)
    for image in dict.fromkeys(map(get_swebench_docker_image_name, instances)):
        present = subprocess.run([executable, "image", "inspect", image], capture_output=True, timeout=60)
        if present.returncode != 0:
            subprocess.run([executable, "pull", image], timeout=timeout, check=True)


def _run_instance(instance: dict, output: Path, config: dict, progress: RunBatchProgressManager, agent_class: type):
    instance_id = instance["instance_id"]
    preds_path = output / "preds.json"
    traj_path = output / instance_id / f"{instance_id}.traj.json"
    remove_from_preds_file(preds_path, instance_id)
    traj_path.unlink(missing_ok=True)

    progress.on_instance_start(instance_id)
    progress.update_instance_status(instance_id, "Starting environment")
    with ExitStack() as resources:
        agent = None
        model_name = config["model"]["model_name"]
        try:
            model = get_model(config=config["model"])
            model_name = model.config.model_name
            # Upstream sets the image itself only for its built-in Docker class alias.
            instance_config = {
                **config,
                "environment": {**config["environment"], "image": get_swebench_docker_image_name(instance)},
            }
            env = get_sb_environment(instance_config, instance)
            resources.callback(env.cleanup)
            agent_kwargs = dict(config["agent"])
            if issubclass(agent_class, ProgressTrackingAgent):
                agent_kwargs.update(progress_manager=progress, instance_id=instance_id)
            agent = agent_class(model, env, **agent_kwargs)
            info = agent.run(instance["problem_statement"])
            info = {"exit_status": info.get("exit_status") or "Unknown", "submission": info.get("submission") or ""}
        except Exception as error:
            logger.exception(f"Error processing {instance_id}")
            info = {
                "exit_status": type(error).__name__,
                "submission": "",
                "traceback": traceback.format_exc(),
                "exception_str": str(error),
            }

        trajectory_data = {"info": info, "instance_id": instance_id}
        if agent is None:
            info["model_stats"] = {"api_calls": 0, "instance_cost": 0}
            traj_path.parent.mkdir(parents=True, exist_ok=True)
            traj_path.write_text(json.dumps({**trajectory_data, "messages": []}, indent=2), encoding="utf-8")
        else:
            agent.save(traj_path, trajectory_data)
    update_preds_file(preds_path, instance_id, model_name, info["submission"])
    progress.on_instance_end(instance_id, info["exit_status"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--config", action="extend", nargs="+", default=[])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--run-label", default="")
    parser.add_argument("--redo-existing", action="store_true")
    parser.add_argument("--prefetch-only", action="store_true")
    parser.add_argument("--agent-class", default=DEFAULT_AGENT_CLASS)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    from datasets import load_dataset

    registry = _read_registry(args.registry)
    ids = set(registry["ids"])
    dataset = DATASET_MAPPING.get(registry["dataset"], registry["dataset"])
    instances = {
        item["instance_id"]: {key: item[key] for key in PUBLIC_INSTANCE_FIELDS if key in item}
        for item in load_dataset(dataset, split=registry["split"])
        if item["instance_id"] in ids
    } if ids else {}
    if missing := ids - instances.keys():
        parser.error(f"Registered IDs missing from {dataset}: {', '.join(sorted(missing))}")

    config = recursive_merge(
        *(get_config_from_spec(path) for path in [DEFAULT_CONFIG_FILE, *args.config]),
        {"environment": {"environment_class": ENV_CLASS}},
    )
    with run_dir_lock(args.output):
        _run_locked(args, parser, registry, ids, instances, config)


def _run_locked(args, parser, registry, ids, instances, config) -> None:
    preds_path = args.output / "preds.json"
    existing = json.loads(preds_path.read_text(encoding="utf-8")) if preds_path.exists() else {}
    if extra := existing.keys() - ids:
        parser.error(f"Output contains predictions outside the registry: {', '.join(sorted(extra))}")

    meta_path = args.output / "run_meta.json"
    meta = {
        "registry_sha256": registry["sha256"],
        "registry_ids": registry["ids"],
        "dataset": registry["dataset"],
        "split": registry["split"],
        "config": config,
        "mini_swe_agent_version": __version__,
        "run_label": args.run_label,
        "agent_class": args.agent_class,
    }
    if existing and not args.prefetch_only:
        # 续跑只接受同一套设置跑出的旧预测；没有元数据的旧预测来源不明，拒绝
        if not meta_path.exists():
            parser.error("Output has predictions but no run_meta.json. Use a new directory.")
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in meta.items()):
            parser.error("Output metadata differs. Use the original settings or a new directory.")

    started_at = datetime.now(UTC).isoformat()
    try:
        _prefetch([instances[i] for i in registry["ids"]], config["environment"])
        if args.prefetch_only:
            return

        module, name = args.agent_class.rsplit(".", 1)
        agent_class = getattr(import_module(module), name)
        pending = [instances[i] for i in registry["ids"] if args.redo_existing or i not in existing]
        if not preds_path.exists():
            preds_path.write_text("{}\n", encoding="utf-8")
        # 第一个 worker 启动前先落盘元数据，中途被杀也知道这些预测是哪套设置跑的
        _write_json_atomic(meta_path, {**meta, "started_at": started_at})
        progress = RunBatchProgressManager(len(pending), args.output / f"exit_statuses_{time.time()}.yaml")
        failed = []
        with Live(progress.render_group, refresh_per_second=4), ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_run_instance, item, args.output, config, progress, agent_class): item["instance_id"]
                for item in pending
            }
            try:
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as error:
                        instance_id = futures[future]
                        logger.exception(f"Could not save results for {instance_id}")
                        progress.on_uncaught_exception(instance_id, error)
                        failed.append(instance_id)
            except KeyboardInterrupt:
                for future in futures:
                    future.cancel()
                raise
        if failed:
            raise RuntimeError(f"Could not save results for: {', '.join(sorted(failed))}")
    finally:
        if not args.prefetch_only:
            meta.update(started_at=started_at, finished_at=datetime.now(UTC).isoformat())
            _write_json_atomic(meta_path, meta)


if __name__ == "__main__":
    main()
