"""Recount saved compressed prompts with the local vLLM tokenizer without generating text."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from minisweagent.models import get_model

from vca.agent import ControlledAgent
from vca.eval.runner import _write_json_atomic


def recount(path: Path) -> dict:
    raw = path.read_bytes()
    trajectory = json.loads(raw)
    info = trajectory["info"]
    config = info["config"]
    model = get_model(config=config["model"])
    endpoint = urlsplit(model.config.model_kwargs["api_base"])
    if endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Prompt recount requires a loopback vLLM tokenizer")
    env = SimpleNamespace(get_template_vars=lambda: config["environment"])
    agent = ControlledAgent(model, env, progress_manager=None, **config["agent"])
    if not agent.config.context_compression:
        raise ValueError(f"Compression was disabled for {path.parent.name}")

    messages = trajectory["messages"]
    for index, message in enumerate(messages):
        extra = message.get("extra") or {}
        if message.get("role") != "assistant" and extra.get("interrupt_type") != "FormatError":
            continue
        original = messages[:index]
        compressed = agent._compressed_messages(original)
        response = extra.get("response") or {}
        if original != compressed:
            # Require the tokenizer to agree with the saved usage for every changed prompt.
            agent.tokenizer_verified = False
        agent.n_calls += 1
        agent._record_tokens(original, compressed, {"extra": {"response": response}})

    counts = agent.token_counts
    complete = len(counts) == info["model_stats"]["api_calls"] and all(
        row["before"] is not None and row["after"] is not None for row in counts
    )
    return {"trajectory_sha256": hashlib.sha256(raw).hexdigest(), "counts": counts, "complete": complete}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    paths = sorted(args.run_dir.glob("*/*.traj.json"))
    if not paths:
        parser.error("No trajectories found")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        instances = {path.parent.name: result for path, result in zip(paths, pool.map(recount, paths))}
    _write_json_atomic(args.run_dir / "prompt_token_recount.json", {"instances": instances})
    incomplete = [name for name, result in instances.items() if not result["complete"]]
    if incomplete:
        parser.exit(1, "Incomplete token recount: " + ", ".join(incomplete) + "\n")
    print(f"Verified both token counts on {len(instances)} trajectories")


if __name__ == "__main__":
    main()
