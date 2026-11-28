"""Opt-in budget handling, prompt compression, and task state."""

import shlex
import time
from typing import Literal

import requests
from minisweagent.agents.default import AgentConfig
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from minisweagent.run.benchmarks.utils.common import ProgressTrackingAgent
from pydantic import Field, model_validator

from vca.submit_gate import DIFF, SubmitGate
from vca.truncation import output_was_truncated, response_usage
from vca.visibility import (
    JevStyleJudge,
    Visibility,
    WatermarkCompaction,
    first_line as _first_line,
    head_tail as _head_tail,
    is_verification,
    summarize_visibility,
)


TRUNCATION_HINT = "Stop repeating analysis. Execute the next command directly with the bash tool."


class ControlConfig(AgentConfig):
    budget_fallback: bool = False
    submit_check: bool = False
    submit_gate: bool = False
    gate_smoke_timeout_s: int = Field(default=60, ge=1, le=60)
    step_output_tokens: int | None = Field(default=None, ge=1)
    truncation_retry_tokens: int | None = Field(default=None, ge=1)
    model_context_tokens: int | None = Field(default=None, ge=1)
    time_budget_reminder: bool = False
    context_compression: bool = False
    context_compaction_v2: bool = False
    compaction_high_watermark: int = Field(default=24000, ge=1)
    recent_rounds: int = Field(default=8, ge=1)
    output_chars: int = Field(default=4000, ge=2, le=9900)
    visibility_ladder: bool = False
    visibility_batch_rounds: int = Field(default=8, ge=1)
    visibility_long_chars: int = Field(default=3000, ge=2, le=9900)
    visibility_backend: Literal["rule_only", "jevstyle"] = "rule_only"
    visibility_jev_port: int = Field(default=8715, ge=1, le=65535)
    visibility_jev_timeout_s: float = Field(default=8, gt=0)
    visibility_jev_device: Literal["cpu", "cuda:0", "cuda:1"] = "cpu"
    task_state: bool = False
    task_state_max_chars: int = Field(default=800, ge=160)

    @model_validator(mode="after")
    def separate_compression_modes(self):
        if sum((self.context_compression, self.visibility_ladder, self.context_compaction_v2)) > 1:
            raise ValueError("Enable only one context compression mode")
        return self


class ControlledAgent(ProgressTrackingAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, config_class=ControlConfig, **kwargs)
        self.token_counts = []
        self.tokenizer_verified = False
        self.elapsed_s = None
        self.visibility = None
        self.prior_prompt_tokens = 0
        self._pending_truncation_retry = None
        self.compaction = None
        self.changed_files = []
        self.last_verification = None
        self.gate = SubmitGate(self.env, self.config.gate_smoke_timeout_s) if self.config.submit_gate else None
        if self.config.context_compaction_v2:
            self.compaction = WatermarkCompaction(
                self.config.compaction_high_watermark, self.config.recent_rounds, self.config.visibility_long_chars,
            )
        if self.config.step_output_tokens is not None or self.config.truncation_retry_tokens is not None:
            if not isinstance(self.model, LitellmModel):
                raise ValueError("The per-step output limit and truncation retry require a LitellmModel")
            if self.config.step_output_tokens is not None:
                self.model.config.model_kwargs["max_tokens"] = self.config.step_output_tokens
        if self.config.visibility_ladder:
            judge = None
            if self.config.visibility_backend == "jevstyle":
                judge = JevStyleJudge(
                    self.config.visibility_jev_port, self.config.visibility_jev_timeout_s,
                    self.config.visibility_jev_device,
                )
            self.visibility = Visibility(
                self.config.visibility_batch_rounds, self.config.recent_rounds,
                self.config.visibility_long_chars, judge,
            )
        if self.config.context_compression and not isinstance(self.model, LitellmModel):
            raise ValueError("Context compression requires a vLLM-backed LitellmModel")

    def add_messages(self, *messages: dict) -> list[dict]:
        if self.config.budget_fallback or self.config.time_budget_reminder:
            for message in messages:
                if message.get("role") != "tool":
                    continue
                steps = self.config.step_limit
                seconds = self.config.wall_time_limit_seconds
                remaining = max(0, steps - self.n_calls)
                time_left = max(0, seconds - int(time.time() - self._start_time))
                footer = (
                    f"\nRemaining steps: {remaining if steps else 'unlimited'}"
                    f" / remaining time: {f'{time_left}s' if seconds else 'unlimited'}."
                )
                urgent = steps and remaining <= (6 if self.config.time_budget_reminder else 5)
                urgent = urgent or (self.config.time_budget_reminder and seconds and time_left <= 180)
                if urgent:
                    footer += " Verify your changes now. You must verify before submitting."
                message["content"] += footer
                message["extra"]["budget_footer"] = footer
        return super().add_messages(*messages)

    def run(self, task: str = "", **kwargs) -> dict:
        try:
            info = super().run(task, **kwargs)
            if self.config.submit_check and info.get("exit_status") == "Submitted":
                self._check_submission(info)
            if self.config.budget_fallback and info.get("exit_status") in {
                "LimitsExceeded", "TimeExceeded", "RepeatedFormatError",
            }:
                reason = info["exit_status"]
                if reason == "LimitsExceeded":
                    if 0 < self.config.step_limit <= self.n_calls:
                        reason = "step_limit"
                    else:
                        return info
                result = self._worktree_diff()
                patch = result.get("output", "")
                if result.get("returncode") == 0 and patch.strip():
                    info.update(submission=patch, fallback_submit=True, fallback_reason=reason)
                    self.messages[-1]["content"] = patch
                elif result.get("returncode") != 0:
                    info["fallback_error"] = result.get("exception_info") or patch
            return info
        finally:
            self.elapsed_s = time.time() - self._start_time

    def _worktree_diff(self):
        return self.env.execute({"command": DIFF}, timeout=30)

    def _check_submission(self, info):
        patch = shlex.quote(info.get("submission") or "")
        # Use a temporary index seeded from HEAD. Changes in the task worktree
        # or its real index do not affect this apply check.
        result = self.env.execute({"command": f"""
check_dir=$(mktemp -d) || exit 70
trap 'rm -f -- "$check_dir/submission" "$check_dir/index"; rmdir -- "$check_dir"' EXIT
printf '%s' {patch} > "$check_dir/submission" || exit 70
export GIT_INDEX_FILE="$check_dir/index"
git read-tree HEAD || exit 70
git apply --numstat -z "$check_dir/submission" >/dev/null || exit 2
git apply --check --cached "$check_dir/submission" || exit 3
"""}, timeout=30)
        reason = {2: "invalid_diff", 3: "apply_check_failed"}.get(result.get("returncode"))
        if reason is None:
            if result.get("returncode") != 0:
                info["submit_check_error"] = _first_line(result.get("exception_info") or result.get("output", ""))
            return
        info["submit_check_reason"] = reason
        diff = self._worktree_diff()
        replacement = diff.get("output", "")
        if diff.get("returncode") == 0 and replacement.strip():
            info.update(submission=replacement, submit_repaired=True, submit_repair_reason=reason)
            self.messages[-1]["content"] = replacement

    def _read_changed_files(self):
        result = self.env.execute({"command": "git diff --name-only -z HEAD --"}, timeout=10)
        if result.get("returncode") != 0:
            return None
        return sorted(filter(None, result.get("output", "").split("\0")))

    def execute_actions(self, message: dict) -> list[dict]:
        if self.gate is None:
            observations = super().execute_actions(message)
        else:
            observations = self._execute_with_gate(message)
        if (self.config.task_state or self.compaction is not None) and any(
            item.get("role") == "tool" for item in observations
        ):
            if self.config.task_state and self.compaction is None:
                self.changed_files = self._read_changed_files()
            for action, observation in zip(message["extra"]["actions"], observations):
                extra = observation["extra"]
                if is_verification(action["command"]) and extra.get("exception_info") != "action was not executed":
                    output = extra.get("raw_output", "")
                    # Test runners usually print the verdict at the end.
                    last = next((line.strip() for line in reversed(output.splitlines()) if line.strip()), "")
                    self.last_verification = (action["command"], extra.get("returncode"), last)
        return observations

    def _execute_with_gate(self, message):
        actions = message.get("extra", {}).get("actions", [])
        outputs = []
        if actions and self.gate.fingerprint_calls == 0:
            self.gate.track()
        for action in actions:
            try:
                output = self.env.execute(action)
            except Submitted as exc:
                steps = self.config.step_limit
                seconds = self.config.wall_time_limit_seconds
                event = self.gate.check(
                    steps - self.n_calls if steps else None,
                    seconds - (time.time() - self._start_time) if seconds else None,
                )
                event["step"] = self.n_calls
                if event["decision"] == "allowed":
                    if event["bypass"] is None:
                        started = time.monotonic()
                        patch = self._worktree_diff()
                        event["elapsed_s"] += time.monotonic() - started
                        if patch.get("returncode") == 0 and patch["output"].strip():
                            exit_message = exc.messages[-1]
                            if exit_message["extra"]["submission"] != patch["output"]:
                                event["normalized"] = True
                                exit_message["content"] = patch["output"]
                                exit_message["extra"]["submission"] = patch["output"]
                    raise
                outputs.append({"returncode": 1, "output": self.gate.feedback(event), "exception_info": ""})
                break
            outputs.append(output)
            self.gate.track(action["command"], output.get("returncode"))
        # The upstream model formatter pads unexecuted parallel calls and
        # preserves their IDs, including calls following a rejected submit.
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def _task_state_footer(self):
        limit = self.config.task_state_max_chars
        steps = str(max(0, self.config.step_limit - self.n_calls)) if self.config.step_limit else "unlimited"
        footer = f"\nTask state | remaining steps: {steps}"
        files = ", ".join(self.changed_files) if self.changed_files is not None else "unavailable"
        file_limit = limit // 3
        if len(files) > file_limit:
            files = files[:file_limit - 1] + "…"
        footer += f"\nModified tracked files: {files or 'none'}"
        if self.last_verification is None:
            verification = "none recorded"
        else:
            command, returncode, last = self.last_verification
            verification = f"exit={returncode}; {_first_line(command)[:limit // 4]}\n{last}"
        footer += "\nLatest verification: " + verification
        return footer if len(footer) <= limit else footer[:limit - 1] + "…"

    def _compressed_messages(self, messages: list[dict]) -> list[dict]:
        # Compress only observations. Keep assistant calls and their matching IDs.
        starts = [
            index for index, message in enumerate(messages[2:], start=2)
            if message.get("role") == "assistant"
            or message.get("extra", {}).get("interrupt_type") == "FormatError"
        ]
        cutoff = starts[-self.config.recent_rounds] if len(starts) >= self.config.recent_rounds else 2
        requests_by_id = {}
        compressed = []
        for index, message in enumerate(messages):
            extra = message.get("extra", {})
            if message.get("role") == "assistant":
                for action in extra.get("actions", []):
                    requests_by_id[action.get("tool_call_id")] = action
            action = requests_by_id.get(message.get("tool_call_id"))
            if message.get("role") == "tool" and action and "raw_output" in extra:
                output = extra["raw_output"]
                footer = extra.get("budget_footer", "")
                if index < cutoff:
                    content = (
                        f"Earlier tool result: command={_first_line(action['command'])!r}, "
                        f"exit={extra['returncode']}, first line={_first_line(output)!r}"
                    )
                elif len(output) > self.config.output_chars:
                    clipped = _head_tail(output, self.config.output_chars)
                    observation, = self.model.format_observation_messages(
                        {"extra": {"actions": [action]}},
                        [{**extra, "output": clipped}],
                        self.get_template_vars(),
                    )
                    content = observation["content"]
                else:
                    compressed.append(message)
                    continue
                message = {**message, "content": content + footer}
            compressed.append(message)
        return compressed

    def _tokenize(self, messages: list[dict]) -> int:
        options = self.model.config.model_kwargs
        base = options["api_base"].rstrip("/")
        key = options.get("api_key")
        prepared = self.model._prepare_messages_for_api(messages)
        for message in prepared:
            # The chat endpoint accepts the LiteLLM reasoning alias. Tokenize expects reasoning.
            if message.get("reasoning_content") and not message.get("reasoning"):
                message["reasoning"] = message["reasoning_content"]
        response = requests.post(
            base.removesuffix("/v1") + "/tokenize",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            json={
                "model": self.model.config.model_name.removeprefix("openai/"),
                "messages": prepared,
                "tools": [BASH_TOOL],
                "add_generation_prompt": True,
                **{name: options[name] for name in ("chat_template_kwargs",) if name in options},
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["count"]

    def _record_tokens(self, original, compressed, reply):
        response = reply.get("extra", {}).get("response")
        actual = (response.get("usage") or {}).get("prompt_tokens") if isinstance(response, dict) else None
        before = actual
        error = None
        if original != compressed:
            before = None
            try:
                if not self.tokenizer_verified:
                    tokenized = self._tokenize(compressed)
                    if actual is not None and tokenized != actual:
                        raise ValueError(f"prompt token count differs: tokenize={tokenized}, usage={actual}")
                    self.tokenizer_verified = actual is not None
                before = self._tokenize(original)
            except (requests.RequestException, ValueError, KeyError) as exc:
                error = str(exc)
        row = {"step": self.n_calls, "before": before, "after": actual}
        if error:
            row["error"] = error
        elif original != compressed:
            row["tokenizer_verified"] = self.tokenizer_verified
        self.token_counts.append(row)

    def query(self) -> dict:
        if (self.compaction is not None or self.config.step_output_tokens is not None
                or self.config.truncation_retry_tokens is not None):
            return self._query_v2()
        if self.visibility is not None or self.config.task_state:
            return self._query_with_visibility()
        if not self.config.context_compression:
            return super().query()
        original = self.messages
        compressed = self._compressed_messages(original)
        size = len(compressed)
        self.messages = compressed
        try:
            try:
                reply = super().query()
            except FormatError as exc:
                self._record_tokens(original, compressed[:size], exc.messages[0])
                raise
            self._record_tokens(original, compressed[:size], reply)
            return reply
        finally:
            original.extend(compressed[size:])
            self.messages = original

    def _query_v2(self):
        if (
            0 < self.config.step_limit <= self.n_calls
            or 0 < self.config.cost_limit <= self.cost
            or 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time)
        ):
            return super().query()
        original = self.messages
        rendered = original
        if self.compaction is not None:
            def read_state():
                self.changed_files = self._read_changed_files()
                return self.changed_files or (), self._task_state_footer()

            rendered = self.compaction.render(original, self.prior_prompt_tokens, self.n_calls + 1, read_state)
        size = len(rendered)
        self.messages = rendered
        try:
            if self.config.truncation_retry_tokens is not None:
                return self._query_with_truncation_retry()
            try:
                reply = super().query()
            except FormatError as exc:
                extra = exc.messages[0].get("extra", {})
                response = extra.get("response")
                limit = self.config.step_output_tokens
                if limit is not None and output_was_truncated(response, limit):
                    exc.messages[0]["content"] = TRUNCATION_HINT
                    extra["truncated_tool_call"] = True
                self._remember_prompt_tokens(response)
                raise
            self._remember_prompt_tokens(reply.get("extra", {}).get("response"))
            return reply
        finally:
            if rendered is not original:
                original.extend(rendered[size:])
                self.messages = original

    def _query_attempt(self, **kwargs):
        try:
            return self.model.query(self.messages, **kwargs), None
        except FormatError as exc:
            return exc.messages[0], exc

    def _query_with_truncation_retry(self):
        self.n_calls += 1
        started = time.monotonic()
        reply, error = self._query_attempt()
        extra = reply["extra"]
        response = extra.get("response")
        first_limit = self.model.config.model_kwargs.get("max_tokens")
        truncated = output_was_truncated(response, first_limit)
        if truncated:
            first_usage = response_usage(response)
            first_cost = extra.get("cost", 0.0)
            # The regular format error handler charges the first reply if we skip the retry.
            budget_exhausted = (
                0 < self.config.cost_limit <= self.cost + first_cost
                or 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time)
            )
            limit = self.config.truncation_retry_tokens
            context_limit = self.config.model_context_tokens
            if context_limit is not None:
                prompt = first_usage.get("prompt_tokens")
                limit = min(limit, context_limit - prompt - 64) if prompt is not None else 0
                if limit <= (first_limit or first_usage.get("completion_tokens") or 0):
                    limit = 0
            if not budget_exhausted and limit:
                self.cost += first_cost
                retry = self._pending_truncation_retry = {
                    "first_completion_tokens": first_usage.get("completion_tokens"),
                    "retry_completion_tokens": None,
                    "retry_truncated": None,
                    "first_usage": first_usage,
                    "first_cost": first_cost,
                    "first_elapsed_s": time.monotonic() - started,
                }
                started = time.monotonic()
                try:
                    reply, error = self._query_attempt(max_tokens=limit)
                finally:
                    retry["retry_elapsed_s"] = time.monotonic() - started
                extra = reply["extra"]
                response = extra.get("response")
                retry["retry_completion_tokens"] = response_usage(response).get("completion_tokens")
                truncated = retry["retry_truncated"] = output_was_truncated(response, limit)
                extra["truncation_retry"] = retry
                self._pending_truncation_retry = None
            if truncated:
                if error is None:
                    extra.pop("actions", None)
                    extra["interrupt_type"] = "FormatError"
                    error = FormatError({"role": "user", "extra": extra})
                error.messages[0]["content"] = TRUNCATION_HINT
                extra["truncated_tool_call"] = True
        self._remember_prompt_tokens(response)
        if error is not None:
            raise error
        self.cost += extra.get("cost", 0.0)
        self.add_messages(reply)
        return reply

    def handle_uncaught_exception(self, exc: Exception) -> list[dict]:
        messages = super().handle_uncaught_exception(exc)
        if self._pending_truncation_retry is not None:
            messages[-1]["extra"]["truncation_retry"] = self._pending_truncation_retry
            self._pending_truncation_retry = None
        return messages

    def _remember_prompt_tokens(self, response):
        usage = (response.get("usage") or {}) if isinstance(response, dict) else {}
        self.prior_prompt_tokens = usage.get("prompt_tokens") or 0

    def _query_with_visibility(self):
        # A limit exit does not send another prompt or make new visibility decisions.
        if (
            0 < self.config.step_limit <= self.n_calls
            or 0 < self.config.cost_limit <= self.cost
            or 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time)
        ):
            return super().query()
        original = self.messages
        rendered = self._compressed_messages(original) if self.config.context_compression else original
        if self.visibility is not None:
            def read_changed():
                files = self.changed_files if self.config.task_state else self._read_changed_files()
                return files or ()

            rendered = self.visibility.render(original, read_changed, self.extra_template_vars.get("task", ""))
        if self.config.task_state and rendered and rendered[-1]["role"] == "tool":
            # Only the active final observation carries the transient state.
            if rendered is original:
                rendered = original.copy()
            rendered[-1] = {**rendered[-1], "content": rendered[-1]["content"] + self._task_state_footer()}
        if rendered is original:
            return super().query()
        size = len(rendered)
        self.messages = rendered
        try:
            try:
                reply = super().query()
            except FormatError as exc:
                if self.config.context_compression:
                    self._record_tokens(original, rendered[:size], exc.messages[0])
                raise
            if self.config.context_compression:
                self._record_tokens(original, rendered[:size], reply)
            return reply
        finally:
            original.extend(rendered[size:])
            self.messages = original

    def serialize(self, *extra_dicts) -> dict:
        data = super().serialize(*extra_dicts)
        info = data["info"]
        if self.config.model_context_tokens is None:
            info["config"]["agent"].pop("model_context_tokens", None)
        if self.config.truncation_retry_tokens is None:
            info["config"]["agent"].pop("truncation_retry_tokens", None)
        else:
            retries = sum(bool(m.get("extra", {}).get("truncation_retry")) for m in self.messages)
            if retries:
                info["model_stats"]["api_calls"] += retries
        if (self.config.budget_fallback or self.config.submit_check or self.config.context_compression
                or self.visibility or self.config.task_state or self.gate or self.compaction
                or self.config.step_output_tokens is not None or self.config.time_budget_reminder
                or self.config.truncation_retry_tokens is not None):
            info["elapsed_s"] = self.elapsed_s
            for key in ("fallback_submit", "fallback_reason", "fallback_error"):
                if self.messages and key in self.messages[-1].get("extra", {}):
                    info[key] = self.messages[-1]["extra"][key]
        if self.config.submit_check and self.messages:
            extra = self.messages[-1].get("extra", {})
            for key in ("submit_repaired", "submit_repair_reason", "submit_check_reason", "submit_check_error"):
                if key in extra:
                    info[key] = extra[key]
        if self.config.context_compression:
            info["prompt_token_counts"] = self.token_counts
        if self.visibility is not None:
            info["visibility"] = summarize_visibility(self.messages)
        if self.gate is not None:
            info["submit_gate"] = {
                "events": self.gate.events,
                "fingerprint_calls": self.gate.fingerprint_calls,
                "fingerprint_elapsed_s": self.gate.fingerprint_elapsed_s,
            }
        if self.compaction is not None:
            info["compaction_v2"] = self.compaction.events
        return data
