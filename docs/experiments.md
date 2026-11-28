# 实验细节与复现

本页记录运行环境、全部配置、历史对照和复现命令。项目概览见[仓库首页](../README.md)。

## Linux 环境

在仓库根目录执行以下命令。评分器使用当前 Python 3.12 虚拟环境和本账号的 rootless Docker。

```bash
.venv/bin/python -m pip install -e . 'swebench==5.0.2'
export PYTHONUTF8=1
export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
```

如果服务器使用 gold 校准时同步的 Verified 缓存，同一终端也设置以下变量。

```bash
export HF_DATASETS_CACHE="$PWD/runs/gold_20261126/hf-datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

## 依赖

Agent 使用 [mini-SWE-agent 2.4.6（MIT 许可）](https://github.com/SWE-agent/mini-swe-agent/blob/v2.4.6/LICENSE.md)。配置从上游 swebench.yaml 开始按顺序合并。

`scripts/with_key.sh` 从 `VCA_KEY_FILE` 指定的本地环境文件读取凭据。远程主机和工作目录由运行者配置。`scripts/server_pipeline.sh` 支持通过 `DOCKER_HOST` 和 `VCA_DOCKER_ROOT_DIR` 指定 rootless Docker。

## 本地 Qwen 基线

在第一个终端从仓库根目录启动服务器上预先准备的 vLLM 脚本。脚本对外提供的模型名为 `qwen3.6-35b-a3b`，在 `127.0.0.1:8000` 上监听，上下文为 65536。

```bash
bash ../serve_qwen36.sh
```

服务就绪后，在第二个终端进入仓库根目录，按 Linux 环境一节设置变量，然后运行。

```bash
.venv/bin/python -m vca.eval.runner \
  --registry benchmarks/eval30.json --config configs/local_qwen.yaml \
  --output runs/baseline_qwen --workers 2 --run-label baseline_qwen &&
.venv/bin/python -m vca.eval.grade --run-dir runs/baseline_qwen --workers 2 &&
.venv/bin/python -m vca.eval.metrics runs/baseline_qwen --markdown &&
.venv/bin/python -m vca.attribution runs/baseline_qwen
```

本地模型配置使用 OpenAI 兼容接口和 `cost_tracking: ignore_errors` 处理缺少 LiteLLM 价格表的情况。费用上限关闭，每题最多 80 个查询步骤，Agent 在每次查询前检查 1200 秒墙钟上限，模型请求超时设为 120 秒。

- 可多次传入 `--config`。
- 加 `--prefetch-only` 可以单独预拉。使用相同配置和输出目录重跑时，已有预测的题会跳过。加 `--redo-existing` 可重跑这些题。
- 加 `--agent-class 包名.类名` 可使用实现上游 Agent 接口的自定义类。
- 归因 CLI 读取轨迹和 `grade.json`。如需判断改动文件与 gold 是否重叠，在评分结束后传入 `--gold-meta 路径`。该 JSON 按实例 ID 索引，每项包含一个 `patch` 字段。
- 未解决的 `RepeatedFormatError` 归为 `FORMAT_ERROR`。步数、费用和时间上限退出归为 `BUDGET_EXCEEDED`。
- 在 Windows 上将 Python 路径换成 `.venv/Scripts/python`，并先运行 `docker build -f docker/grader.Dockerfile -t vca-grader .`。评分入口会使用该容器。

## Gold 校准

登记前在单独目录中校准候选题。将以下示例中的题号换成实际候选。

```bash
.venv/bin/python -m vca.eval.grade --gold-check \
  --ids django__django-11099 --workdir runs/gold-check --workers 4
```

命令输出每题是否解决，完整结果写入 `grade_gold.json`。用 `vca.eval.subset.sample_subset` 从 gold 通过的题中按仓库分层抽样，再用 `write_registry` 写入清单。数据集登记为 `SWE-bench/SWE-bench_Verified`，split 为 `test`。

本轮因镜像源下载失败排除三道 Matplotlib 候选，具体题号及原因记录在 `benchmarks/eval30.json` 的 `excluded_instances` 字段中。

## eval30 历史对照（2026-11-27）

| 配置 | 解决 / 30 | 平均输入 token | 平均未命中 token | 缓存命中率 | 估算每题输入费用 | 平均耗时（秒） |
|---|---:|---:|---:|---:|---:|---:|
| base | 14 | 1,130,460 | ≈56,523 | ≈95.0% | ≈$0.122 | 248.8 |
| base_r2 | 13 | 1,172,111 | 64,684 | 94.48% | $0.134 | 276.2 |
| budget | 20 | 1,164,036 | 65,056 | 94.42% | $0.134 | 293.9 |
| budget_r2 | 18 | 1,149,039 | 67,448 | 94.13% | $0.137 | 304.6 |
| compress | 15 | 785,478 | 265,574 | 66.19% | $0.373 | 357.6 |
| vis_rule | 16 | 734,412 | 108,661 | 85.20% | $0.171 | 286.4 |
| vis_jev | 16 | 912,952 | 113,017 | 87.63% | $0.184 | 374.8 |
| full | 21 | 836,825 | 95,055 | 88.64% | $0.158 | 379.1 |
| budget_check | 22 | 1,214,126 | 67,275 | 94.46% | $0.139 | 274.3 |

费用以 `configs/input_prices.yaml` 的固定单价折算，本地 Qwen 推理没有 API 账单。缓存优先取请求用量，部分历史组取 vLLM 计数器，首轮 base 取四舍五入的服务日志。两轮 base 的耗时使用首尾轨迹事件间隔，其余使用 Agent 墙钟时间。

## v2 验证与压缩

- `submit_gate` 在循环内检查 `git diff HEAD`、已有测试改动和源码差异指纹对应的成功验证。冒烟用 Git 导出构造独立的基线和打补丁副本。最多选两个公开测试文件，候选失败时与基线失败项核对。门控驳回至多两次，步数或时间不足时先提交，再走已有的提交校验。
- `context_compaction_v2` 只在上一次实际请求的输入 token 超过高水位时检查折叠。一次处理保留轮数之前尚未冻结的工具结果，永久保留该次渲染。在发生折叠时把改动文件和最近一次验证写进摘要。
- `step_output_tokens` 设置每次模型请求的输出上限。输出截断且工具调用不合法时，引导模型直接执行下一条命令。`time_budget_reminder` 在剩余步数不超过 6 或时间不超过 180 秒时提醒验证。
- 开发集登记在 `benchmarks/dev8.json`，八题都通过了 gold 校准，与 `eval30` 无交集。离线模拟器使用 Qwen 分词器、相邻请求最长公共前缀和 1,056 token 块。阈值和保留轮数根据开发集轨迹重放选择，输出上限根据开发集完成 token 的第 95 百分位选择。
- 正式对照沿用同一份 `eval30`、并发 4、80 步和 1,200 秒。解决数按三轮报告均值和样本标准差。配对检验先按题计算三轮解决次数之差，再对非零差值做双侧精确符号检验。评分报错计为未解决并保留题号，整轮缺少评分时不做配对。门控耗时包含检查和指纹跟踪，每题耗时作为分母。

### 离线缓存校准

| 历史运行 | 请求数 | 命中 token 预测完全一致 | 每请求命中 token 平均绝对误差 | 未命中 token 实测 | 未命中 token 预测 | 相对误差 |
|---|---:|---:|---:|---:|---:|---:|
| budget_check30 | 1,655 | 1,647 | 5.1 | 2,018,255 | 2,009,807 | −0.42% |
| full30 | 1,406 | 1,319 | 251.6 | 2,851,647 | 2,514,783 | −11.81% |

预测未命中 token 使用相同的实测输入 token 总数，以便单独衡量命中预测误差。历史 `full30` 的每步状态尾注缺少完整快照，重放中用尾注起始文本近似；相邻请求模型也无法模拟并发请求造成的缓存驱逐。开发集重放固定模型已做出的操作，只比较输入和缓存用量，解决数以实际运行和官方评分为准。

### 开发集参数冻结

在 `budget_check` 的 461 次开发集请求上，模拟器比较 16,000、24,000、32,000、48,000 token 高水位，分别保留 6、8、12 轮。12 组候选都减少了输入，同时增加了预测未命中 token。选取预计未命中最少的 48,000 token、保留 6 轮。该组合预计输入从 10,398,913 降至 10,098,784，未命中从 550,657 增至 587,392。输出上限候选为 1,024、1,536、2,048、3,072，开发集单次完成 token 的第 95 百分位为 976，故取 1,024。冒烟共用 60 秒上限，遵循任务设定。

| 开发集配置 | 解决 / 8 | 平均输入 token | 平均未命中 token | 缓存命中率 |
|---|---:|---:|---:|---:|
| budget_check | 6 | 1,299,864 | 69,096 | 94.68% |
| full_v2 | 6 | 1,164,428 | 80,312 | 93.10% |

`full_v2` 开发集记录了五次提交门控、一次验证驳回、两次截断提示和零次实际折叠。折叠及冻结行为由测试和离线重放覆盖。正式评测前冻结 `configs/gate.yaml` 和 `configs/full_v2.yaml`，每组启动前校验摘要。

### eval30 三轮结果

full_v2 未同时达到三项预设目标。与 budget_check 相比，平均解决数从 21.00 降到 20.00，平均输入 token 下降 16.8%，平均未命中 token 增加 3.3%。

| 配置 | 三轮解决数 | 均值 ± 样本标准差 | 平均调用 | 平均输入 token | 平均未命中 token | 缓存命中 | 估算输入费用 | 平均耗时（秒） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 14 / 13 / 12 | 13.00 ± 1.00 | 54.9 | 1,178,408 | 62,573 | 94.70% | $0.132 | 266.0 |
| budget_check | 22 / 19 / 22 | 21.00 ± 1.73 | 54.8 | 1,225,832 | 68,303 | 94.43% | $0.141 | 283.9 |
| gate | 19 / 23 / 20 | 20.67 ± 2.08 | 51.9 | 978,319 | 66,768 | 93.17% | $0.128 | 235.3 |
| full_v2 | 20 / 21 / 19 | 20.00 ± 1.00 | 53.6 | 1,019,789 | 70,585 | 93.08% | $0.135 | 253.4 |

基础配置的耗时以首尾轨迹事件间隔计算，其余以 Agent 墙钟时间计算。首轮 base 的缓存命中率来自四舍五入的服务日志。费用按固定输入单价折算，本轮 API 账单为零。

正式评测 90 个 full_v2 轨迹中有 5 个发生折叠，单独估计压缩效果的样本量有限。

#### 配对检验

| 配对方向 | 胜 | 平 | 负 | 三轮合计解决差 | 双侧精确 p |
| --- | --- | --- | --- | --- | --- |
| gate vs budget_check | 3 | 23 | 4 | -1 | 1.0000 |
| full_v2 vs gate | 3 | 21 | 6 | -2 | 0.5078 |
| full_v2 vs base | 13 | 17 | 0 | +21 | 0.0002 |
| budget_check vs base | 16 | 13 | 1 | +24 | 0.0003 |

逐轮指标、退出与归因分布、门控驳回、缓存模拟和截断复算见 [正式实验结果](results/RESULTS.md)。

vLLM 于 2026-11-28T02:20:51+08:00 启动，2026-11-28T02:22:32+08:00 就绪，2026-11-28T08:27:37+08:00 确认退出。GPU 0 空闲显存从 4,322 MiB 恢复至 36,822 MiB。
