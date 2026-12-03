"""Rebuild the public results report from local experiment summaries."""

from check_public import ROOT, findings, load_known_keys

SUMMARY = """## 结论

固定 30 题，每组 3 轮，官方评分容器判定。最终配置是 gate_v3（预算提醒、兜底提交、补丁校验、提交门控、截断重试），不含观察折叠。

| 配置 | 三轮解决数 | 均值 | 平均输入 token |
| --- | --- | ---: | ---: |
| base（无控制层） | 14 / 13 / 12 | 13.00 | 1,178,408 |
| budget_check（+ 预算提醒、兜底提交、补丁校验） | 22 / 19 / 22 | 21.00 | 1,225,832 |
| gate_v3（+ 提交门控、截断重试，最终配置） | 22 / 22 / 22 | 22.00 | 1,265,016 |

- 无效补丁归因从 base 的 15 次降到 gate_v3 的 0 次；预算耗尽从 26 次降到 10 次。
- 连续格式错误退出从 gate 的 15 次降到 gate_v3 的 0 次。
- 最终配置的平均输入 token 比 base 多约 7%。
- 48K 观察折叠只在 full_v2 中开启：它比 budget_check 少 16.8% 输入 token，但均值降到 20.00，所以没有进入最终配置。下文“早期配置对比”保留这组实验的完整记录。"""


def export(root):
    runs = root / "runs"
    original = (runs / "gate_cache_20261128/RESULTS.md").read_text(encoding="utf-8").rstrip()
    recount = (runs / "trunc_retry_20261128/RECOUNT.md").read_text(encoding="utf-8").splitlines()
    recount = [
        "#" + line if line.startswith("#") else line
        for line in recount
        if not line.startswith(("`attribution_recount.json`", "- 逐轮旧值"))
    ]
    title, _, early = original.partition("\n")
    early = "\n".join("#" + line if line.startswith("#") else line for line in early.splitlines())
    report = title + "\n\n" + SUMMARY + "\n\n## 早期配置对比（含 full_v2）\n" + early.rstrip()
    report += "\n\n" + "\n".join(recount).rstrip()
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
