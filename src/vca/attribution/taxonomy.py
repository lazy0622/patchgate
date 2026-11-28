from dataclasses import dataclass
from enum import StrEnum


class FailureLabel(StrEnum):
    """Failure labels in primary attribution order."""

    ENV_INFRA = "ENV_INFRA"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    FORMAT_ERROR = "FORMAT_ERROR"
    INVALID_PATCH = "INVALID_PATCH"
    UNVERIFIED_SUBMIT = "UNVERIFIED_SUBMIT"
    REGRESSION = "REGRESSION"
    LOCALIZATION_ERROR = "LOCALIZATION_ERROR"
    INCORRECT_FIX = "INCORRECT_FIX"


@dataclass(frozen=True)
class AttributionRecord:
    instance_id: str
    resolved: bool | None
    primary_label: FailureLabel | None
    secondary_labels: tuple[FailureLabel, ...]
    evidence: tuple[str, ...]
    confidence: float
    needs_human: bool
    fallback_submit: bool = False
    submit_repaired: bool = False
