"""Print the attribution distribution and evidence from a graded run directory."""

import argparse
import json
from collections import Counter
from pathlib import Path

from vca.attribution.classifier import classify_trajectory
from vca.attribution.taxonomy import AttributionRecord, FailureLabel


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gold-meta", type=Path, help="JSON mapping instance IDs to objects with a patch field")
    args = parser.parse_args(argv)
    grades = _load(args.run_dir / "grade.json")
    gold = _load(args.gold_meta) if args.gold_meta else {}
    trajectories = {}
    for path in sorted(args.run_dir.glob("*/*.traj.json")):
        traj = _load(path)
        instance_id = traj.get("instance_id") or (traj.get("info") or {}).get("instance_id") or path.parent.name
        trajectories[instance_id] = {**traj, "instance_id": instance_id}
    records = [
        classify_trajectory(trajectories[i], grades.get(i), gold.get(i))
        if i in trajectories
        else AttributionRecord(i, None, None, (), ("trajectory is missing",), 0.0, True)
        for i in sorted(grades.keys() | trajectories.keys())
    ]
    labels = [record.primary_label or ("RESOLVED" if record.resolved else "UNCLASSIFIED") for record in records]
    counts = Counter(labels)
    print("| Attribution | Count |")
    print("| --- | ---: |")
    for label in ("RESOLVED", *FailureLabel, "UNCLASSIFIED"):
        print(f"| {label} | {counts[label]} |")
    for field, title in (("fallback_submit", "Fallback outcome"), ("submit_repaired", "Submission repair outcome")):
        outcomes = Counter(record.resolved for record in records if getattr(record, field))
        if outcomes:
            print()
            print(f"| {title} | Count |")
            print("| --- | ---: |")
            for resolved, outcome in ((True, "Resolved"), (False, "Unresolved"), (None, "Ungraded")):
                print(f"| {outcome} | {outcomes[resolved]} |")
    print()
    print("| Instance | Attribution | Needs review | Evidence |")
    print("| --- | --- | --- | --- |")
    for record, label in zip(records, labels):
        evidence = " / ".join(record.evidence).replace("|", r"\|")
        evidence = " ".join(evidence.splitlines())
        review = "yes" if record.needs_human else "no"
        print(f"| {record.instance_id} | {label} | {review} | {evidence} |")


if __name__ == "__main__":
    main()
