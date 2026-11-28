"""Rebuild the public results report from local experiment summaries."""

from check_public import ROOT, findings, load_known_keys


def export(root):
    runs = root / "runs"
    original = (runs / "gate_cache_20261128/RESULTS.md").read_text(encoding="utf-8").rstrip()
    recount = (runs / "trunc_retry_20261128/RECOUNT.md").read_text(encoding="utf-8").splitlines()
    recount = [
        "#" + line if line.startswith("#") else line
        for line in recount
        if not line.startswith(("`attribution_recount.json`", "- 逐轮旧值"))
    ]
    report = original + "\n\n" + "\n".join(recount).rstrip()
    gate_v3 = runs / "gatev3_20261128/RESULTS.md"
    if gate_v3.is_file():
        section = gate_v3.read_text(encoding="utf-8").replace(
            "，逐轮错误题目及耗时来源见同目录 comparison.json。", "。",
        )
        report += "\n\n" + "\n".join(
            "#" + line if line.startswith("#") else line for line in section.splitlines()
        ).rstrip()
    keys = load_known_keys()
    for number, line in enumerate(report.splitlines(), 1):
        if hits := tuple(findings(line, keys)):
            raise ValueError(f"Public results line {number}: {', '.join(hits)}")
    output = root / "docs/results/RESULTS.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    export(ROOT)
