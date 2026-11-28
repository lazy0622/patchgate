"""Measure agreement on the human-labeled subset of failed instances."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from vca.attribution.taxonomy import AttributionRecord, FailureLabel


@dataclass(frozen=True)
class AgreementReport:
    accuracy: float | None
    cohen_kappa: float | None
    confusion_matrix: dict[FailureLabel, dict[FailureLabel, int]]
    disagreements: tuple[str, ...]


def compute_agreement(
    auto_records: Iterable[AttributionRecord], human_labels: Mapping[str, str]
) -> AgreementReport:
    labels = {record.instance_id: record.primary_label for record in auto_records}
    matrix = {human: dict.fromkeys(FailureLabel, 0) for human in FailureLabel}
    human_counts = Counter()
    auto_counts = Counter()
    disagreements = []
    for instance_id, raw_label in sorted(human_labels.items()):
        human = FailureLabel(raw_label)
        auto = labels.get(instance_id)
        if auto is None:
            raise ValueError(f"No automatic failure label for {instance_id}")
        matrix[human][auto] += 1
        human_counts[human] += 1
        auto_counts[auto] += 1
        if human != auto:
            disagreements.append(instance_id)

    n = len(human_labels)
    if n == 0:
        return AgreementReport(None, None, matrix, ())
    accuracy = (n - len(disagreements)) / n
    chance = sum(human_counts[label] * auto_counts[label] for label in FailureLabel) / n**2
    kappa = (accuracy - chance) / (1 - chance) if chance < 1 else None
    return AgreementReport(accuracy, kappa, matrix, tuple(disagreements))
