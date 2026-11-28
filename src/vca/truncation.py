"""Detect output limits and read usage from saved model attempts."""


def response_usage(response):
    return (response.get("usage") or {}) if isinstance(response, dict) else {}


def output_was_truncated(response, max_tokens):
    if not isinstance(response, dict):
        return False
    choice = (response.get("choices") or [{}])[0]
    completion_tokens = response_usage(response).get("completion_tokens")
    return choice.get("finish_reason") == "length" or (
        max_tokens is not None and completion_tokens is not None and completion_tokens >= max_tokens
    )


def request_usages(message):
    extra = message.get("extra") or {}
    if retry := extra.get("truncation_retry"):
        yield retry["first_usage"]
    if message.get("role") == "assistant" or extra.get("interrupt_type") == "FormatError":
        yield response_usage(extra.get("response"))
