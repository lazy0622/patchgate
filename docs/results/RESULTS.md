# eval30 正式评测结果

## 结论

固定 30 题，每组 3 轮，官方评分容器判定。最终配置是 gate_v3（预算提醒、兜底提交、补丁校验、提交门控、截断重试），不含观察折叠。

| 配置 | 三轮解决数 | 均值 | 平均输入 token |
| --- | --- | ---: | ---: |
| base（无控制层） | 14 / 13 / 12 | 13.00 | 1,178,408 |
| budget_check（+ 预算提醒、兜底提交、补丁校验） | 22 / 19 / 22 | 21.00 | 1,225,832 |
| gate_v3（+ 提交门控、截断重试，最终配置） | 22 / 22 / 22 | 22.00 | 1,265,016 |

- 无效补丁归因从 base 的 15 次降到 gate_v3 的 0 次；预算耗尽从 26 次降到 10 次。
- 连续格式错误退出从 gate 的 15 次降到 gate_v3 的 0 次。
- 最终配置的平均输入 token 比 base 多约 7%。
- 48K 观察折叠只在 full_v2 中开启：它比 budget_check 少 16.8% 输入 token，但均值降到 20.00，所以没有进入最终配置。下文“早期配置对比”保留这组实验的完整记录。

## 早期配置对比（含 full_v2）

full_v2 未同时达到三项预设目标。与 budget_check 相比，平均解决数从 21.00 降到 20.00，平均输入 token 下降 16.8%，平均未命中 token 增加 3.3%。

### 配置汇总

| 配置 | 三轮解决数 | 均值 ± 样本标准差 | 平均调用 | 平均输入 token | 平均未命中 token | 缓存命中 | 估算输入费用 | 平均耗时（秒） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 14 / 13 / 12 | 13.00 ± 1.00 | 54.9 | 1,178,408 | 62,573 | 94.70% | $0.132 | 266.0 |
| budget_check | 22 / 19 / 22 | 21.00 ± 1.73 | 54.8 | 1,225,832 | 68,303 | 94.43% | $0.141 | 283.9 |
| gate | 19 / 23 / 20 | 20.67 ± 2.08 | 51.9 | 978,319 | 66,768 | 93.17% | $0.128 | 235.3 |
| full_v2 | 20 / 21 / 19 | 20.00 ± 1.00 | 53.6 | 1,019,789 | 70,585 | 93.08% | $0.135 | 253.4 |

基础配置的耗时以首尾轨迹事件间隔计算，其余以 Agent 墙钟时间计算。首轮 base 的缓存命中率来自四舍五入的服务日志。费用按固定输入单价折算，本轮 API 账单为零。

评分错误按未解决计。涉及 base r1（django__django-16333, scikit-learn__scikit-learn-12682）、base r2（astropy__astropy-14995, django__django-12308, django__django-13109, django__django-15315, django__django-16333, pydata__xarray-4075）、base r3（django__django-11451, django__django-12308, django__django-12713, django__django-15525, pydata__xarray-4075, scikit-learn__scikit-learn-12682, sympy__sympy-23950）、budget_check r3（sympy__sympy-23950）。

### 每次运行

| 配置 | 轮次 | 解决 / 30 | 平均调用 | 平均输入 token | 平均未命中 token | 缓存命中 | 估算输入费用 | 平均耗时（秒） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1 | 14 | 54.9 | 1,130,460 | 56,523 | 95.00% | $0.122 | 248.8 |
| base | 2 | 13 | 53.4 | 1,172,111 | 64,684 | 94.48% | $0.134 | 276.2 |
| base | 3 | 12 | 56.5 | 1,232,653 | 66,513 | 94.60% | $0.139 | 272.9 |
| budget_check | 1 | 22 | 55.2 | 1,214,126 | 67,275 | 94.46% | $0.139 | 274.3 |
| budget_check | 2 | 19 | 55.3 | 1,233,744 | 66,688 | 94.59% | $0.139 | 288.9 |
| budget_check | 3 | 22 | 54.0 | 1,229,625 | 70,946 | 94.23% | $0.145 | 288.5 |
| gate | 1 | 19 | 52.8 | 986,216 | 66,299 | 93.28% | $0.128 | 230.7 |
| gate | 2 | 23 | 51.4 | 980,936 | 64,328 | 93.44% | $0.125 | 225.5 |
| gate | 3 | 20 | 51.4 | 967,806 | 69,678 | 92.80% | $0.131 | 249.7 |
| full_v2 | 1 | 20 | 54.8 | 1,041,612 | 70,690 | 93.21% | $0.136 | 260.1 |
| full_v2 | 2 | 21 | 52.4 | 1,021,285 | 69,442 | 93.20% | $0.134 | 251.9 |
| full_v2 | 3 | 19 | 53.7 | 996,468 | 71,623 | 92.81% | $0.135 | 248.3 |

### 退出与归因

#### 三轮汇总

| 配置 | 退出状态 | 归因 |
| --- | --- | --- |
| base | LimitsExceeded × 26、RepeatedFormatError × 1、Submitted × 63 | RESOLVED × 39、BUDGET_EXCEEDED × 27、INVALID_PATCH × 15、UNVERIFIED_SUBMIT × 4、LOCALIZATION_ERROR × 1、INCORRECT_FIX × 4 |
| budget_check | LimitsExceeded × 23、Submitted × 64、ContextWindowExceededError × 2、TimeExceeded × 1 | RESOLVED × 63、ENV_INFRA × 2、BUDGET_EXCEEDED × 14、INVALID_PATCH × 1、UNVERIFIED_SUBMIT × 8、LOCALIZATION_ERROR × 1、INCORRECT_FIX × 1 |
| gate | LimitsExceeded × 18、RepeatedFormatError × 15、Submitted × 57 | RESOLVED × 62、BUDGET_EXCEEDED × 18、UNVERIFIED_SUBMIT × 7、LOCALIZATION_ERROR × 1、INCORRECT_FIX × 2 |
| full_v2 | LimitsExceeded × 18、RepeatedFormatError × 13、Submitted × 59 | RESOLVED × 60、BUDGET_EXCEEDED × 19、UNVERIFIED_SUBMIT × 10、INCORRECT_FIX × 1 |

#### 每次运行

| 配置 | 轮次 | 退出状态 | 归因 |
| --- | --- | --- | --- |
| base | 1 | LimitsExceeded × 9、RepeatedFormatError × 1、Submitted × 20 | RESOLVED × 14、BUDGET_EXCEEDED × 10、INVALID_PATCH × 2、UNVERIFIED_SUBMIT × 2、INCORRECT_FIX × 2 |
| base | 2 | LimitsExceeded × 8、Submitted × 22 | RESOLVED × 13、BUDGET_EXCEEDED × 8、INVALID_PATCH × 6、UNVERIFIED_SUBMIT × 1、INCORRECT_FIX × 2 |
| base | 3 | LimitsExceeded × 9、Submitted × 21 | RESOLVED × 12、BUDGET_EXCEEDED × 9、INVALID_PATCH × 7、UNVERIFIED_SUBMIT × 1、LOCALIZATION_ERROR × 1 |
| budget_check | 1 | LimitsExceeded × 9、Submitted × 21 | RESOLVED × 22、BUDGET_EXCEEDED × 4、UNVERIFIED_SUBMIT × 4 |
| budget_check | 2 | ContextWindowExceededError × 2、LimitsExceeded × 6、Submitted × 21、TimeExceeded × 1 | RESOLVED × 19、ENV_INFRA × 2、BUDGET_EXCEEDED × 5、UNVERIFIED_SUBMIT × 2、LOCALIZATION_ERROR × 1、INCORRECT_FIX × 1 |
| budget_check | 3 | LimitsExceeded × 8、Submitted × 22 | RESOLVED × 22、BUDGET_EXCEEDED × 5、INVALID_PATCH × 1、UNVERIFIED_SUBMIT × 2 |
| gate | 1 | LimitsExceeded × 6、RepeatedFormatError × 7、Submitted × 17 | RESOLVED × 19、BUDGET_EXCEEDED × 9、UNVERIFIED_SUBMIT × 2 |
| gate | 2 | LimitsExceeded × 6、RepeatedFormatError × 3、Submitted × 21 | RESOLVED × 23、BUDGET_EXCEEDED × 3、UNVERIFIED_SUBMIT × 2、INCORRECT_FIX × 2 |
| gate | 3 | LimitsExceeded × 6、RepeatedFormatError × 5、Submitted × 19 | RESOLVED × 20、BUDGET_EXCEEDED × 6、UNVERIFIED_SUBMIT × 3、LOCALIZATION_ERROR × 1 |
| full_v2 | 1 | LimitsExceeded × 7、RepeatedFormatError × 5、Submitted × 18 | RESOLVED × 20、BUDGET_EXCEEDED × 7、UNVERIFIED_SUBMIT × 3 |
| full_v2 | 2 | LimitsExceeded × 6、RepeatedFormatError × 4、Submitted × 20 | RESOLVED × 21、BUDGET_EXCEEDED × 6、UNVERIFIED_SUBMIT × 2、INCORRECT_FIX × 1 |
| full_v2 | 3 | LimitsExceeded × 5、RepeatedFormatError × 4、Submitted × 21 | RESOLVED × 19、BUDGET_EXCEEDED × 6、UNVERIFIED_SUBMIT × 5 |

### 提交门控

| 范围 | 触发 | 各检查驳回 | 被驳回题数 | 被驳回后解决 | 门控耗时占比 |
| --- | --- | --- | --- | --- | --- |
| gate r1 | 20 | 公开冒烟 × 2、有效验证 × 1 | 2 | 2 | 5.15% |
| gate r2 | 24 | 公开冒烟 × 2、有效验证 × 1 | 2 | 2 | 5.38% |
| gate r3 | 20 | 有效验证 × 1 | 1 | 1 | 4.88% |
| gate 汇总 | 64 | 公开冒烟 × 4、有效验证 × 3 | 5 | 5 | 5.13% |
| full_v2 r1 | 20 | 公开冒烟 × 2 | 1 | 1 | 4.90% |
| full_v2 r2 | 22 | 公开冒烟 × 2 | 1 | 1 | 4.83% |
| full_v2 r3 | 23 | 公开冒烟 × 2 | 1 | 1 | 5.12% |
| full_v2 汇总 | 65 | 公开冒烟 × 6 | 3 | 3 | 4.95% |

门控耗时包括提交检查和额外指纹跟踪。被驳回后解决按实例计一次。两种配置在工作区差异和已有测试改动两项均未产生驳回。

### 折叠和缓存重放

| 运行 | 折叠次数 × 题数 | 核对请求 | 实测未命中 token | 预测未命中 token | 相对误差 |
| --- | --- | --- | --- | --- | --- |
| full_v2 r1 | 0 × 30 | 1643 | 2,120,712 | 2,098,536 | -1.05% |
| full_v2 r2 | 0 × 27、1 × 3 | 1573 | 2,083,266 | 2,062,146 | -1.01% |
| full_v2 r3 | 0 × 28、1 × 2 | 1610 | 2,148,704 | 2,124,416 | -1.13% |
| full_v2 汇总 | 0 × 85、1 × 5 | 4826 | 6,352,682 | 6,285,098 | -1.06% |

正式评测 90 个 full_v2 轨迹中有 5 个发生折叠，单独估计压缩效果的样本量有限。

未命中预测使用同次请求的实测输入总数扣除预测命中。命中量由相邻请求最长公共前缀按 1,056 token 对齐。

### 配对比较

| 配对方向 | 胜 | 平 | 负 | 三轮合计解决差 | 双侧精确 p |
| --- | --- | --- | --- | --- | --- |
| gate vs budget_check | 3 | 23 | 4 | -1 | 1.0000 |
| full_v2 vs gate | 3 | 21 | 6 | -2 | 0.5078 |
| full_v2 vs base | 13 | 17 | 0 | +21 | 0.0002 |
| budget_check vs base | 16 | 13 | 1 | +24 | 0.0003 |

每题先分别累加两组在三轮中解决的次数。双侧精确符号检验使用非零差值的方向，配对单位为 30 道题。

### 运行环境

vLLM 于 2026-11-28T02:20:51+08:00 启动，2026-11-28T02:22:32+08:00 就绪，2026-11-28T08:27:37+08:00 确认退出。GPU 0 空闲显存从 4,322 MiB 恢复至 36,822 MiB。

## eval30 归因离线重算

覆盖 base、budget_check、gate、full_v2 各 3 轮，共 360 条轨迹。每组分母为 90。旧值来自原轮次的 `attribution.md`。新值使用同轮次的轨迹、`grade.json` 和可用的 `gold_meta.json` 重算。

### 主归因计数

| 标签 | base 旧 → 新 | budget_check 旧 → 新 | gate 旧 → 新 | full_v2 旧 → 新 |
| --- | ---: | ---: | ---: | ---: |
| RESOLVED | 39 → 39 | 63 → 63 | 62 → 62 | 60 → 60 |
| ENV_INFRA | 0 → 0 | 2 → 2 | 0 → 0 | 0 → 0 |
| BUDGET_EXCEEDED | 27 → 26 | 14 → 14 | 18 → 8 | 19 → 11 |
| FORMAT_ERROR | 0 → 1 | 0 → 0 | 0 → 10 | 0 → 8 |
| INVALID_PATCH | 15 → 15 | 1 → 1 | 0 → 0 | 0 → 0 |
| UNVERIFIED_SUBMIT | 4 → 4 | 8 → 8 | 7 → 7 | 10 → 10 |
| REGRESSION | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| LOCALIZATION_ERROR | 1 → 1 | 1 → 1 | 1 → 1 | 0 → 0 |
| INCORRECT_FIX | 4 → 4 | 1 → 1 | 2 → 2 | 1 → 1 |
| UNCLASSIFIED | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |

### gate 与 full_v2 的连续格式错误

以一次运行退出为计数单位。取最后三次模型回复，检查 `usage.completion_tokens` 与该轨迹的 `step_output_tokens`，并读取 `choices[0].finish_reason` 和工具参数。`finish_reason=length` 或完成 token 达到上限均视为截断。

| 配置 | 格式错误退出 | 最后 3 次均截断 | 3 次均为 length 且无工具 | 3 次均为 tool_calls、空参数且触顶 | 混合形态 | 其他全截断 | 未全截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gate | 15 | 15 | 1 | 9 | 5 | 0 | 0 |
| full_v2 | 13 | 13 | 1 | 8 | 4 | 0 | 0 |
| total | 28 | 28 | 2 | 17 | 9 | 0 | 0 |

按回复计数，涵盖上述每次退出的最后三次回复。

| 配置 | length 且无工具 | tool_calls、空参数且触顶 | 其他截断 | 未截断 |
| --- | ---: | ---: | ---: | ---: |
| gate | 10 | 35 | 0 | 0 |
| full_v2 | 9 | 30 | 0 | 0 |
| total | 19 | 65 | 0 | 0 |

同题其他两轮采用各自官方评分。重复退出的题可能贡献多条记录。

| 配置 | 涉及不同题目 | 另外两轮均未解决 | 另外一轮解决 | 另外两轮均解决 | 其他轮缺少有效评分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate | 10 | 5 | 4 | 6 | 0 |
| full_v2 | 10 | 6 | 2 | 5 | 0 |
| total | 13 | 11 | 6 | 11 | 0 |


### 复算方法

- 对 gate 和 full_v2 按 `info.exit_status=RepeatedFormatError` 筛选。按顺序取带对象型 `extra.response` 的 assistant 或 FormatError 消息的最后三条，用上文截断规则计数。空参数是工具参数均为 JSON 空对象。其他轮是否解决读取同配置、同实例的 `grade.json` 中的 `resolved`。

### 重试上限

`4096` 依据无单步输出上限的 dev8 轨迹。该批次记录了 461 次有完成 token 的回复，最大 2344 token，超过 1024 token 的有 20 次。

## gate_v3 eval30 三轮结果

dev8 解决 6/8，评分错误 0，首发截断 6 次，重试 6 次，重试后仍截断 0 次。

输入及未命中 token 和耗时均为每题平均。耗时优先使用 Agent 墙钟时间，缺失时使用首尾轨迹事件间隔。评分错误按未解决计。

| 配置 / 轮次 | 解决数 | 输入 token | 未命中 token | 秒 | 首发截断 | 重试 | 重试仍截断 | 格式错误退出 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 14 / 13 / 12（13.00 ± 1.00） | 1,178,408 | 62,573 | 266.0 | 2 | 0 | 0 | 1 |
| budget_check | 22 / 19 / 22（21.00 ± 1.73） | 1,225,832 | 68,303 | 283.9 | 1 | 0 | 0 | 0 |
| gate | 19 / 23 / 20（20.67 ± 2.08） | 978,319 | 66,768 | 235.3 | 149 | 0 | 0 | 15 |
| gate_v3 | 22 / 22 / 22（22.00 ± 0.00） | 1,265,016 | 65,799 | 304.5 | 197 | 197 | 4 | 0 |
| base r1 | 14/30 | 1,130,460 | 56,523 | 248.8 | 0 | 0 | 0 | 1 |
| base r2 | 13/30 | 1,172,111 | 64,684 | 276.2 | 1 | 0 | 0 | 0 |
| base r3 | 12/30 | 1,232,653 | 66,513 | 272.9 | 1 | 0 | 0 | 0 |
| budget_check r1 | 22/30 | 1,214,126 | 67,275 | 274.3 | 0 | 0 | 0 | 0 |
| budget_check r2 | 19/30 | 1,233,744 | 66,688 | 288.9 | 0 | 0 | 0 | 0 |
| budget_check r3 | 22/30 | 1,229,625 | 70,946 | 288.5 | 1 | 0 | 0 | 0 |
| gate r1 | 19/30 | 986,216 | 66,299 | 230.7 | 57 | 0 | 0 | 7 |
| gate r2 | 23/30 | 980,936 | 64,328 | 225.5 | 37 | 0 | 0 | 3 |
| gate r3 | 20/30 | 967,806 | 69,678 | 249.7 | 55 | 0 | 0 | 5 |
| gate_v3 r1 | 22/30 | 1,403,120 | 70,272 | 329.6 | 74 | 74 | 1 | 0 |
| gate_v3 r2 | 22/30 | 1,289,203 | 66,285 | 283.8 | 45 | 45 | 1 | 0 |
| gate_v3 r3 | 22/30 | 1,102,724 | 60,839 | 299.9 | 78 | 78 | 2 | 0 |

### 提交门控

| 配置 / 轮次 | 触发 | 驳回原因 | 被驳回题数 | 驳回后解决 | 门控耗时占比 |
| --- | ---: | --- | ---: | ---: | ---: |
| gate r1 | 20 | smoke × 2、verification × 1 | 2 | 2 | 5.15% |
| gate r2 | 24 | smoke × 2、verification × 1 | 2 | 2 | 5.38% |
| gate r3 | 20 | verification × 1 | 1 | 1 | 4.88% |
| gate 三轮 | 64 | smoke × 4、verification × 3 | 5 | 5 | 5.13% |
| gate_v3 r1 | 26 | smoke × 2、verification × 1 | 1 | 1 | 4.79% |
| gate_v3 r2 | 28 | smoke × 2、verification × 2 | 2 | 1 | 4.73% |
| gate_v3 r3 | 27 | smoke × 2 | 1 | 1 | 4.11% |
| gate_v3 三轮 | 81 | smoke × 6、verification × 3 | 4 | 3 | 4.54% |

### 三轮主归因

| 配置 | 主归因 |
| --- | --- |
| base | BUDGET_EXCEEDED × 26、FORMAT_ERROR × 1、INCORRECT_FIX × 4、INVALID_PATCH × 15、LOCALIZATION_ERROR × 1、RESOLVED × 39、UNVERIFIED_SUBMIT × 4 |
| budget_check | BUDGET_EXCEEDED × 14、ENV_INFRA × 2、INCORRECT_FIX × 1、INVALID_PATCH × 1、LOCALIZATION_ERROR × 1、RESOLVED × 63、UNVERIFIED_SUBMIT × 8 |
| gate | BUDGET_EXCEEDED × 8、FORMAT_ERROR × 10、INCORRECT_FIX × 2、LOCALIZATION_ERROR × 1、RESOLVED × 62、UNVERIFIED_SUBMIT × 7 |
| gate_v3 | BUDGET_EXCEEDED × 10、ENV_INFRA × 1、INCORRECT_FIX × 1、RESOLVED × 66、UNVERIFIED_SUBMIT × 12 |

### 逐题配对符号检验

每题汇总三轮解决次数，用 gate_v3 减去对照。双侧精确符号检验使用非平局题目。

| 配对方向 | 胜 | 平 | 负 | 三轮合计解决差 | 双侧精确 p |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate_v3 vs budget_check | 4 | 23 | 3 | +3 | 1.0000 |
| gate_v3 vs gate | 5 | 22 | 3 | +4 | 0.7266 |
