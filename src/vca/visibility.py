"""Freeze tool-output visibility decisions at round boundaries."""

import re
import time
from collections import Counter
from dataclasses import dataclass

LEVELS = ("hide", "short", "long", "full")
PATH = re.compile(r"[\w./+-]+\.[a-zA-Z0-9]{1,10}\b")
READ = re.compile(r"^(?:(?:command|timeout \d+)\s+)?(?:cat|sed|head|tail|grep|rg|nl|less)\b")
GIT_READ = re.compile(r"^git\s+(?:diff|status)\b")
VERIFY = re.compile(
    r"^(?:timeout\s+\S+\s+)?(?:pytest\b|tox\b|"
    r"python[\d.]*\s+(?:-m\s+(?:pytest|unittest|django\s+test)\b|-c\s|[^\s;]+\.py\b)|"
    r"(?:bash|sh)\s+[^\s;]*(?:test|repro)[^\s;]*|make\s+test\b|"
    r"(?:npm|pnpm|yarn|cargo|go)\s+test\b|(?:\./|/)\S*(?:test|repro)\S*)"
)
FAILURE = re.compile(r"Traceback \(most recent call last\)|\b(?:FAILED|ERRORS?)\b|^\s*(?:FAIL|ERROR):", re.M)


def first_line(value: str) -> str:
    return next((line.strip()[:200] for line in value.splitlines() if line.strip()), "")


def head_tail(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    half = limit // 2
    return f"{value[:half]}\n[... {len(value) - limit} characters omitted ...]\n{value[-(limit - half):]}"


def command_body(command: str) -> str:
    line = command.strip().split("\n", 1)[0]
    return re.sub(r"^cd\s+[^;&]+?\s*(?:&&|;)\s*", "", line)


def is_verification(command: str) -> bool:
    return bool(VERIFY.match(command_body(command)))


@dataclass
class Observation:
    index: int
    command: str
    message: dict

    @property
    def output(self):
        return self.message["extra"]["raw_output"]

    @property
    def returncode(self):
        return self.message["extra"].get("returncode")


def _observations(messages):
    commands, starts, observations = {}, [], []
    for index, message in enumerate(messages[2:], start=2):
        extra = message.get("extra", {})
        if message.get("role") == "assistant" or extra.get("interrupt_type") == "FormatError":
            starts.append(index)
            for action in extra.get("actions", []):
                commands[action.get("tool_call_id")] = action["command"]
        call_id = message.get("tool_call_id")
        if message.get("role") == "tool" and call_id in commands and "raw_output" in extra:
            observations.append(Observation(index, commands[call_id], message))
    return starts, observations


def _rules(observations, changed_files, long_chars):
    """Scan backwards so later observations can supersede older observations."""
    latest = set()
    read_files = set()
    results = {}
    for obs in reversed(observations):
        body = command_body(obs.command)
        read, git_read = READ.match(body), GIT_READ.match(body)
        verify = is_verification(obs.command)
        key = (obs.command, obs.returncode)
        paths = PATH.findall(body) if read else ()
        files = {
            path for path in changed_files
            if any(arg == path or arg.endswith("/" + path) for arg in paths)
        }
        full_or_long = "full" if len(obs.output) <= long_chars else "long"
        if (read or git_read or verify) and key in latest:
            results[obs.index] = "hide"
        elif git_read or verify or files - read_files:
            results[obs.index] = full_or_long
        elif obs.returncode or FAILURE.search(obs.output):
            results[obs.index] = "long"
        latest.add(key)
        if obs.returncode == 0 and obs.output:
            read_files.update(files)
    return results


def _render(observation, level, long_chars):
    if level == "full":
        return observation.message["content"]
    content = (
        f"Earlier tool result: command={first_line(observation.command)!r}, "
        f"exit={observation.returncode}"
    )
    if level == "short":
        return f"{content}, first line={first_line(observation.output)!r}"
    if level == "long":
        return f"{content}\n{head_tail(observation.output, long_chars)}"
    return content


class JevStyleJudge:
    def __init__(self, port, timeout, device):
        self.port = port
        self.timeout = timeout
        self.device = device

    def choose(self, goal, observation):
        import requests

        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                f"http://127.0.0.1:{self.port}/decide",
                json={
                    "goal": goal,
                    "command": first_line(observation.command),
                    "exit": observation.returncode,
                    "output": head_tail(observation.output, 2400),
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
        level = result["level"]
        if level not in LEVELS or not 0 < result["input_tokens"] <= 2048:
            raise ValueError("Invalid Jev-Style classification")
        if result["device"] != self.device:
            raise ValueError(f"Unexpected Jev-Style device: {result['device']}")
        return result


class Visibility:
    def __init__(self, batch_rounds, recent_rounds, long_chars, judge=None):
        self.batch_rounds = batch_rounds
        self.recent_rounds = recent_rounds
        self.long_chars = long_chars
        self.judge = judge

    def render(self, messages, read_changed_files, task):
        starts, observations = _observations(messages)
        count = max(0, len(starts) - self.recent_rounds)
        count -= count % self.batch_rounds
        if not count:
            return messages
        cutoff = starts[count]
        eligible = [obs for obs in observations if obs.index < cutoff]
        pending = [obs for obs in eligible if "visibility" not in obs.message["extra"]]
        if pending:
            changed = read_changed_files()
            rules = _rules(observations, changed, self.long_chars)
            plan = next(
                (m.get("reasoning_content") or m.get("content") or ""
                 for m in reversed(messages) if m["role"] == "assistant"),
                "",
            )
            goal = f"Task: {head_tail(task, 800)}\nLatest plan: {head_tail(str(plan), 600)}"
            for obs in pending:
                decision = self._choose(rules.get(obs.index), goal, obs)
                decision["content"] = _render(obs, decision["level"], self.long_chars)
                obs.message["extra"]["visibility"] = decision
        result = messages.copy()
        for obs in eligible:
            result[obs.index] = {
                **obs.message, "content": obs.message["extra"]["visibility"]["content"],
            }
        return result

    def _choose(self, rule, goal, observation):
        if rule:
            return {"level": rule, "source": "rule"}
        if self.judge is None:
            return {"level": "short", "source": "default"}
        started = time.monotonic()
        device = getattr(self.judge, "device", "unknown")
        try:
            response = self.judge.choose(goal, observation)
            if response["level"] not in LEVELS:
                raise ValueError("Unknown visibility level")
            return {
                "level": response["level"], "source": "judge",
                "judge_device": device,
                "judge_elapsed_s": time.monotonic() - started,
                "judge_input_tokens": response["input_tokens"],
                "judge_peak_gpu_mib": response.get("peak_gpu_mib"),
            }
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            return {
                "level": "short", "source": "fallback",
                "judge_device": device,
                "judge_elapsed_s": time.monotonic() - started,
                "judge_error": head_tail(str(exc), 250),
            }


class WatermarkCompaction:
    def __init__(self, high_watermark, recent_rounds, long_chars):
        self.high_watermark = high_watermark
        self.recent_rounds = recent_rounds
        self.long_chars = long_chars
        self.events = []

    def render(self, messages, prior_prompt_tokens, step, read_state):
        if prior_prompt_tokens > self.high_watermark:
            starts, observations = _observations(messages)
            if len(starts) > self.recent_rounds:
                cutoff = starts[-self.recent_rounds]
                pending = [
                    obs for obs in observations
                    if obs.index < cutoff and "compaction_v2" not in obs.message["extra"]
                ]
                if pending:
                    self._freeze(observations, pending, prior_prompt_tokens, step, read_state)
        return render_frozen_compaction(messages, step)

    def _freeze(self, observations, pending, prior_prompt_tokens, step, read_state):
        eligible = [obs for obs in pending if len(obs.output) > 600]
        replacements = {}
        if eligible:
            changed, state = read_state()
            rules = _rules(observations, changed, self.long_chars)
            for obs in eligible:
                level = rules.get(obs.index, "short")
                content = _render(obs, level, self.long_chars)
                saved = len(obs.message["content"]) - len(content)
                if saved >= 500:
                    replacements[obs.index] = {"content": content, "level": level, "saved_chars": saved}
            if replacements:
                largest = max(replacements.values(), key=lambda row: row["saved_chars"])
                # Include the state in the savings calculation for its observation.
                if largest["saved_chars"] >= 500 + len(state):
                    largest["content"] += state
                    largest["saved_chars"] -= len(state)
                else:
                    replacements.clear()
        for obs in pending:
            obs.message["extra"]["compaction_v2"] = {
                "step": step, **replacements.get(obs.index, {"level": "full"}),
            }
        if replacements:
            self.events.append({
                "step": step, "prior_prompt_tokens": prior_prompt_tokens,
                "frozen_observations": len(pending), "rewritten_observations": len(replacements),
                "saved_chars": sum(item["saved_chars"] for item in replacements.values()),
            })


def render_frozen_compaction(messages, step):
    result = messages.copy()
    for index, message in enumerate(messages):
        decision = message.get("extra", {}).get("compaction_v2", {})
        if "content" in decision and decision["step"] <= step:
            result[index] = {**message, "content": decision["content"]}
    return result


def summarize_visibility(messages):
    decisions = [
        m["extra"]["visibility"] for m in messages
        if "visibility" in m.get("extra", {})
    ]
    calls = [d for d in decisions if "judge_elapsed_s" in d]
    devices = {}
    for row in calls:
        device = row.get("judge_device", "unknown")
        stats = devices.setdefault(device, {
            "calls": 0, "failures": 0, "total_elapsed_s": 0.0, "input_tokens": 0, "peak_gpu_mib": 0,
        })
        stats["calls"] += 1
        stats["failures"] += row["source"] == "fallback"
        stats["total_elapsed_s"] += row["judge_elapsed_s"]
        stats["input_tokens"] += row.get("judge_input_tokens", 0)
        stats["peak_gpu_mib"] = max(stats["peak_gpu_mib"], row.get("judge_peak_gpu_mib") or 0)
    return {
        "levels": dict(Counter(d["level"] for d in decisions)),
        "sources": dict(Counter(d["source"] for d in decisions)),
        "judge_calls": len(calls),
        "judge_failures": sum(d["source"] == "fallback" for d in calls),
        "judge_total_elapsed_s": sum(d["judge_elapsed_s"] for d in calls),
        "judge_input_tokens": sum(d.get("judge_input_tokens", 0) for d in calls),
        "judge_peak_gpu_mib": max((d.get("judge_peak_gpu_mib") or 0 for d in calls), default=0),
        "judge_devices": devices,
    }
