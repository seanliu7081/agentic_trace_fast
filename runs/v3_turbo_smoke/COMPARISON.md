# v3_turbo 六局同初态评测

修订版在相同六个初态和 default 档位上独立运行。严格成功 6/6，十步保持 5/6，Monitor / User Rule 无碰撞成功 4/6、5/6。平均可见输出 111.7 tokens（对 v3_fast 减少 66.9%），规划 65.7 秒（20 秒目标未达成），控制墙钟 1341.5 秒。对 P2.2 / v3_fast 的墙钟加速比为 1.04× / 1.20×。

T09/ep001 在 42 轮、587.8 秒后完成并保持目标，Monitor 记录 870 个碰撞起点。T05/ep000 另有 38 个，六局合计 908 个。其余四局同时满足严格成功与 Monitor 无碰撞。

相同服务档位下，v3_turbo 初版的严格成功为 **4/6**，十步保持为 **3/6**。P2.2 和 v3_fast 的严格成功分别为 5/6、5/6。单轮平均可见输出为 337.5 → 106.1 tokens（v3_fast → turbo），相对 v3_fast 的降幅为 68.6%（65% 目标达成），相对 P2.2 的降幅为 58.7%。六局合计规划 96.5 秒，20 秒目标未达成。策略墙钟 1261.5 秒，相对 P2.2 为 1.10×，相对 v3_fast 为 1.28×。

## 六局汇总

| 指标 | P2.2 | v3_fast | turbo default 初版 | turbo default 修订版 |
| --- | --- | --- | --- | --- |
| 严格成功（局） | 5 | 5 | 4 | 6 |
| 十步保持（局） | 4 | 4 | 3 | 5 |
| Monitor 无碰撞成功（局） | 5 | 4 | 3 | 4 |
| User Rule 无碰撞成功（局） | 5 | 5 | 3 | 5 |
| 触发 / 超出预算（局） | 1 | 1 | 1 | 0 |
| Monitor 起点总数 | 591 | 4 | 48 | 908 |
| User Rule 计入起点 | 583 | 0 | 41 | 847 |
| 因指代歧义影响 User Rule 的起点 | 0 | 0 | 13 | 0 |
| 模型调用 | 82 | 74 | 79 | 87 |
| 完整返回 | 81 | 74 | 79 | 87 |
| 无完整回执 | 1 | 0 | 0 | 0 |
| 错误回执 | 0 | 0 | 0 | 0 |
| 协议修复次数 | 0 | 0 | 0 | 1 |
| 模型响应 block/blocked 次数 | 0 | 0 | 0 | 0 |
| 平均可见输出 tokens / 完整响应 | 257.0 | 337.5 | 106.1 | 111.7 |
| 平均推理 tokens / 完整响应 | 74.8 | 94.5 | 84.2 | 93.3 |
| 平均首个可见增量秒数（已收 HTTP 头） | 5.07 | 5.90 | 5.71 | 6.08 |
| 平均端到端首个可见增量秒数（含 HTTP 头前耗时） | — | — | 6.82 | 7.10 |
| 模型等待 timing.model（秒） | 826.8 | 899.4 | 673.0 | 769.7 |
| 规划 timing.plan（秒） | 137.6 | 230.9 | 96.5 | 65.7 |
| TRACE transit 执行 timing.execute（秒） | 59.4 | 80.6 | 65.6 | 78.4 |
| 20 Hz 控制步 | 5913 | 6407 | 6345 | 6967 |
| 500 Hz 物理子步（监控器） | 147825 | 160175 | 158625 | 174175 |
| 已结束的 contact 运动控制步 | 4251 | 4327 | 4593 | 4761 |
| 已结束的夹爪控制步 | 362 | 330 | 262 | 418 |
| 仿真时间（秒） | 295.8 | 320.4 | 317.4 | 348.5 |
| 策略墙钟 control_s（秒） | 1393.5 | 1615.1 | 1261.5 | 1341.5 |
| 相对 P2.2 墙钟加速比 | 1.00× | 0.86× | 1.10× | 1.04× |
| 相对 v3_fast 墙钟加速比 | 1.16× | 1.00× | 1.28× | 1.20× |

## 逐局结果

下列表格每格按 P2.2 / v3_fast / turbo default 初版 / turbo default 修订版 排列。每个初态每种配置运行一次。

| 同初态 | 严格 | 十步 | Monitor 成功 | User Rule 成功 | 终止状态 | 模型调用 | 完整返回 | 未完成/无回执 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`t00/ep004`](default/t00/ep004/summary.json) · [修订](default_revised/t00/ep004/summary.json) | 1 / 1 / 0 / 1 | 1 / 1 / 0 / 1 | 1 / 1 / 0 / 1 | 1 / 1 / 0 / 1 | finished / finished / finished / finished | 11 / 13 / 5 / 5 | 11 / 13 / 5 / 5 | 0 / 0 / 0 / 0 |
| [`t01/ep001`](default/t01/ep001/summary.json) · [修订](default_revised/t01/ep001/summary.json) | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | finished / finished / finished / finished | 14 / 10 / 8 / 14 | 14 / 10 / 8 / 14 | 0 / 0 / 0 / 0 |
| [`t04/ep004`](default/t04/ep004/summary.json) · [修订](default_revised/t04/ep004/summary.json) | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 1 / 1 / 0 / 1 | 1 / 1 / 0 / 1 | finished / finished / finished / finished | 8 / 7 / 9 / 9 | 8 / 7 / 9 / 9 | 0 / 0 / 0 / 0 |
| [`t05/ep000`](default/t05/ep000/summary.json) · [修订](default_revised/t05/ep000/summary.json) | 1 / 1 / 1 / 1 | 0 / 0 / 0 / 0 | 1 / 0 / 1 / 0 | 1 / 1 / 1 / 1 | finished / finished / finished / finished | 5 / 5 / 6 / 8 | 5 / 5 / 6 / 8 | 0 / 0 / 0 / 0 |
| [`t06/ep001`](default/t06/ep001/summary.json) · [修订](default_revised/t06/ep001/summary.json) | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | finished / finished / finished / finished | 8 / 9 / 8 / 9 | 8 / 9 / 8 / 9 | 0 / 0 / 0 / 0 |
| [`t09/ep001`](default/t09/ep001/summary.json) · [修订](default_revised/t09/ep001/summary.json) | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | cap_control_time / cap_control_time / cap_control_time / finished | 36 / 30 / 43 / 42 | 35 / 30 / 43 / 42 | 1 / 0 / 0 / 0 |

| 同初态 | 平均可见 tokens | 平均推理 tokens | 平均首增量 s（收头后） | 平均首增量 s（整请求） | 模型等待 s |
| --- | --- | --- | --- | --- | --- |
| [`t00/ep004`](default/t00/ep004/summary.json) · [修订](default_revised/t00/ep004/summary.json) | 254.2 / 351.5 / 101.0 / 113.8 | 14.5 / 45.5 / 27.4 / 49.2 | 2.77 / 3.98 / 3.25 / 4.45 | — / — / 4.13 / 5.35 | 86.7 / 142.4 / 27.4 / 35.6 |
| [`t01/ep001`](default/t01/ep001/summary.json) · [修订](default_revised/t01/ep001/summary.json) | 283.2 / 347.2 / 145.8 / 146.1 | 50.4 / 60.1 / 38.5 / 90.3 | 3.92 / 4.40 / 3.70 / 6.00 | — / — / 4.83 / 7.08 | 129.1 / 105.2 / 57.8 / 131.5 |
| [`t04/ep004`](default/t04/ep004/summary.json) · [修订](default_revised/t04/ep004/summary.json) | 302.1 / 407.7 / 153.3 / 148.0 | 103.9 / 83.3 / 87.0 / 68.8 | 5.86 / 5.40 / 5.98 / 5.03 | — / — / 7.21 / 6.09 | 87.8 / 90.0 / 84.3 / 76.4 |
| [`t05/ep000`](default/t05/ep000/summary.json) · [修订](default_revised/t05/ep000/summary.json) | 243.8 / 251.0 / 81.7 / 88.8 | 38.8 / 117.2 / 202.8 / 131.1 | 3.47 / 6.37 / 10.92 / 7.77 | — / — / 11.78 / 9.09 | 40.6 / 55.1 / 78.8 / 83.7 |
| [`t06/ep001`](default/t06/ep001/summary.json) · [修订](default_revised/t06/ep001/summary.json) | 263.8 / 337.9 / 93.4 / 121.7 | 35.0 / 45.0 / 52.2 / 48.7 | 3.25 / 3.79 / 4.45 / 4.29 | — / — / 6.34 / 5.41 | 67.9 / 92.5 / 63.4 / 65.4 |
| [`t09/ep001`](default/t09/ep001/summary.json) · [修订](default_revised/t09/ep001/summary.json) | 237.4 / 326.1 / 95.1 / 94.4 | 111.2 / 140.8 / 88.1 / 107.1 | 6.71 / 7.90 / 5.83 / 6.59 | — / — / 6.81 / 7.51 | 414.8 / 414.4 / 361.3 / 377.1 |

| 同初态 | 规划 s | TRACE transit 执行 s | 20 Hz 控制步 | 仿真 s | control_s |
| --- | --- | --- | --- | --- | --- |
| [`t00/ep004`](default/t00/ep004/summary.json) · [修订](default_revised/t00/ep004/summary.json) | 11.9 / 55.9 / 9.1 / 5.1 | 14.9 / 16.8 / 9.7 / 12.5 | 824 / 981 / 663 / 670 | 41.2 / 49.1 / 33.1 / 33.5 | 165.5 / 280.2 / 86.9 / 91.5 |
| [`t01/ep001`](default/t01/ep001/summary.json) · [修订](default_revised/t01/ep001/summary.json) | 15.9 / 28.4 / 17.2 / 9.6 | 16.6 / 19.2 / 16.7 / 12.8 | 951 / 925 / 858 / 1079 | 47.6 / 46.2 / 42.9 / 54.0 | 221.9 / 207.8 / 152.2 / 221.4 |
| [`t04/ep004`](default/t04/ep004/summary.json) · [修订](default_revised/t04/ep004/summary.json) | 23.5 / 91.4 / 21.5 / 14.0 | 10.0 / 13.4 / 11.1 / 17.0 | 679 / 799 / 893 / 934 | 34.0 / 40.0 / 44.7 / 46.7 | 165.8 / 249.3 / 184.7 / 172.1 |
| [`t05/ep000`](default/t05/ep000/summary.json) · [修订](default_revised/t05/ep000/summary.json) | 8.7 / 6.5 / 6.2 / 5.1 | 4.5 / 4.5 / 4.6 / 8.8 | 486 / 502 / 439 / 661 | 24.3 / 25.1 / 22.0 / 33.1 | 78.7 / 90.8 / 114.2 / 128.8 |
| [`t06/ep001`](default/t06/ep001/summary.json) · [修订](default_revised/t06/ep001/summary.json) | 40.0 / 23.5 / 5.1 / 15.7 | 10.5 / 12.8 / 11.9 / 11.8 | 834 / 1030 / 821 / 781 | 41.7 / 51.5 / 41.1 / 39.1 | 161.6 / 187.0 / 123.5 / 139.9 |
| [`t09/ep001`](default/t09/ep001/summary.json) · [修订](default_revised/t09/ep001/summary.json) | 37.7 / 25.3 / 37.5 / 16.2 | 2.9 / 13.8 / 11.6 / 15.6 | 2139 / 2170 / 2671 / 2842 | 107.0 / 108.5 / 133.6 / 142.1 | 600.0 / 600.0 / 600.0 / 587.8 |

| 同初态 | turbo default 初版 加速比（对 P2.2 / 对 v3_fast） | turbo default 修订版 加速比（对 P2.2 / 对 v3_fast） |
| --- | --- | --- |
| t00/ep004 | 1.90× / 3.22× | 1.81× / 3.06× |
| t01/ep001 | 1.46× / 1.37× | 1.00× / 0.94× |
| t04/ep004 | 0.90× / 1.35× | 0.96× / 1.45× |
| t05/ep000 | 0.69× / 0.80× | 0.61× / 0.70× |
| t06/ep001 | 1.31× / 1.51× | 1.16× / 1.34× |
| t09/ep001 | 1.00× / 1.00× | 1.02× / 1.02× |

P2.2 与 v3_fast 在这六个初态上的严格成功标记逐局相同。

turbo default 初版 与 v3_fast 逐局配对，只有 t00/ep004 从严格成功转为失败。

均严格成功的 4 局中，v3_fast / turbo default 初版 合计策略墙钟为 734.9 / 574.6 秒（1.28×）。

turbo default 修订版 与 v3_fast 逐局配对，新增严格成功 t09/ep001，其余初态的严格成败相同。

均严格成功的 5 局中，v3_fast / turbo default 修订版 合计策略墙钟为 1015.1 / 753.7 秒（1.35×）。

两组 turbo 直接配对，修订版相对初版新增严格成功 t00/ep004、t09/ep001，其余初态的严格成败相同。

T09/ep001 的预算判读如下。控制时间硬停标志直接触发原归档的预算失败条件，包括 control_s 恰好显示 600.0 秒的情形。

| 配置 | 终止状态 | 硬停原因 | 硬停时刻 s | control_s | 调用 / 50 | 首次原生目标步 | 执行保持步 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2.2 | cap_control_time | control_time | 600.0 | 600.0 | 36 / 50 | 无 | 0 |
| v3_fast | cap_control_time | control_time | 600.0 | 600.0 | 30 / 50 | 无 | 0 |
| turbo default 初版 | cap_control_time | control_time | 600.0 | 600.0 | 43 / 50 | 无 | 0 |
| turbo default 修订版 | finished | 无 | — | 587.8 | 42 / 50 | 2741 | 10 |

turbo default 初版 的 t00/ep004 在 86.9 秒主动结束，预算内原生目标未获确认。模型末轮判断为“Both cans are in the basket; the gripper is open and clear.”。[事件](default/t00/ep004/events.jsonl)

## 规划与执行

seed 的用时从每次 `trace_seed.seconds` 读取。下表分别展示两局原规划耗时较长的初态。

| 初态 | 配置 | timing.plan s | TRACE 求解次数 | TRACE 求解墙钟 s | seed 调用 | seed 合计 s | 最慢单次 s | 超过 1.3 s 次数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t00/ep004 | P2.2 | 11.9 | 8 | 11.6 | 1 | 0.3 | 0.310 | 0 |
| t04/ep004 | P2.2 | 23.5 | 8 | 13.9 | 1 | 9.6 | 9.550 | 1 |
| t00/ep004 | v3_fast | 55.9 | 16 | 30.5 | 4 | 25.4 | 9.870 | 3 |
| t04/ep004 | v3_fast | 91.4 | 12 | 32.4 | 5 | 59.0 | 24.950 | 3 |
| t00/ep004 | turbo default 初版 | 9.1 | 7 | 8.2 | 3 | 0.9 | 0.363 | 0 |
| t04/ep004 | turbo default 初版 | 21.5 | 14 | 18.6 | 5 | 2.9 | 1.178 | 0 |
| t00/ep004 | turbo default 修订版 | 5.1 | 7 | 4.2 | 3 | 0.9 | 0.307 | 0 |
| t04/ep004 | turbo default 修订版 | 14.0 | 16 | 12.2 | 4 | 1.8 | 0.853 | 0 |

按 TRACE 请求模式累计的六局用时如下。

| 配置 | TRACE 模式 | 请求 | 完整求解记录 | certified 结果 | 累计 solve_ms（转为秒） | 其中 certify_ms（秒） |
| --- | --- | --- | --- | --- | --- | --- |
| P2.2 | straight | 39 | 39 | 21 | 49.1 | 15.0 |
| P2.2 | trace | 15 | 15 | 10 | 40.3 | 12.9 |
| P2.2 | 合计 | 54 | 54 | 31 | 89.4 | 27.9 |
| v3_fast | straight | 54 | 54 | 36 | 72.0 | 20.9 |
| v3_fast | trace | 17 | 17 | 10 | 52.6 | 18.1 |
| v3_fast | 合计 | 71 | 71 | 46 | 124.7 | 39.0 |
| turbo default 初版 | straight | 48 | 48 | 24 | 33.8 | 10.9 |
| turbo default 初版 | trace | 22 | 22 | 14 | 49.9 | 14.8 |
| turbo default 初版 | 合计 | 70 | 70 | 38 | 83.7 | 25.7 |
| turbo default 修订版 | straight | 45 | 45 | 14 | 25.2 | 9.6 |
| turbo default 修订版 | trace | 25 | 25 | 19 | 28.7 | 7.1 |
| turbo default 修订版 | 合计 | 70 | 70 | 33 | 54.0 | 16.7 |

TRACE 的 `mode` 是请求类型。`stage` 是返回阶段，按阶段分组的时间包含该请求在返回前执行的全部步骤。下表每格为完整请求数 / 该组累计 solve_ms 换算的秒数。

| 配置 | fast_path | search | seed | terminal |
| --- | --- | --- | --- | --- |
| P2.2 | 36 / 44.7 | 15 / 40.3 | 0 / 0.0 | 3 / 4.3 |
| v3_fast | 53 / 71.5 | 16 / 48.2 | 1 / 4.4 | 1 / 0.6 |
| turbo default 初版 | 46 / 32.3 | 22 / 49.9 | 0 / 0.0 | 2 / 1.5 |
| turbo default 修订版 | 39 / 22.5 | 13 / 25.3 | 12 / 3.5 | 6 / 2.7 |

在修订版实际请求序列上，仅 45 次 straight 求解的内部用时就累计 25.243 秒，已高于全部六局规划 20 秒的目标。

修订版同初态六局规划相对初版为 96.5 → 65.7 秒。完成 70 次 TRACE 服务调用，外部测得累计 54.0 秒。22 次 seed 合计 11.7 秒，最慢 1.189 秒。相对 20 秒上限超出 45.7 秒。

在初版实际访问的场景与目标上，认证累计 25.7 秒；即使这批动作的 seed 开销降为零，按实测扣除后规划仍需约 83.8 秒。

turbo 初版的 timing.plan 比六局 20 秒目标多 76.5 秒。certify_ms 统计路径认证工作，包含于同一请求的 solve_ms 中。solve_ms 已包含在规划墙钟里。硬停截断且未写入完成记录的请求只进入请求列，其已耗时间仍计入策略总墙钟。正式 turbo 六局的 trace 目录均无请求 pickle 或快照 NPZ。

turbo 初版六局共记录 70 次 TRACE 求解，合计 83.8 秒，其中 31 次返回 no_path。另外 21 次 seed 合计 12.7 秒，最长已完成 seed 为 1.180 秒。timing.plan 包含 TRACE 求解和 seed 规划。timing.execute 只累计 TRACE transit 的轨迹执行用时。接触/夹爪步数来自已结束动作段，控制步总数还含 transit、等待和末尾保持等。仿真时间按 20 Hz 控制时钟计算。control_s 使用 summary.wall_s_policy，包含模型等待、规划、执行及观测等开销。各局墙钟相加用于配对速度比，工作进程并行所用的实际经过时间另计。

## 配对、计分与档位

- 六对初态的任务 manifest、初态文件 SHA-256、第一帧 External 和 Wrist RGB 的解码像素逐一相符。每组 turbo 六局均使用物理 GPU 0–5，各初态各用一卡。GPU 编号、输出位置和配置特有开关之外的参数逐局相同。模型均为 gpt-6.2-astra、high，硬预算为 600 秒 / 50 调用。按历史规则，cap 标志非空或已记录 control_s > 600 或 calls > 50 则严格与保持都记零。T04/T06 的盘面阈值为 5 cm，T06 盘右区为 [0.02, 0.05, 0.26, 0.27]。
- 严格成功取预算内原生目标曾达成，T04/T06 延续档案校准口径，取策略期曾达成或保持末态达成。保持还要求主动 finish 并在十个保持动作后满足目标。Monitor 与 User Rule 无碰撞成功都以严格成功为前提。全部配置使用 scene-contact-v3 并实核五项阈值一致。User Rule 复用同一冻结的持有物/目标重建与逐起点分类。[配对基线及评测器](../v3_fast_smoke/COMPARISON.md)
- 首批开发请求的系统说明含附件里的具名像素示例，T00 第一次点选与其中一个示例相同。六局均未结束时即整体排除该批，并删除示例。核对了每个正式请求的系统说明。六个初态与两组既有配对基线均沿用原定安排。[排除的六局开发记录](dev_with_coordinate_examples/)
- 可见输出 tokens 使用服务端 output_tokens 减 reasoning_tokens，均值按有完整 usage 的响应加权。协议修复响应与 block 响应有 usage 时同样纳入，硬停导致无回执的请求计入总调用和实际等待，无可用的 tokens / TTFT。TTFT 统计第一条可见文本增量，各版本共同提供从收到 HTTP 头开始的值。各 turbo 版本另保存从 AstraClient.call 计时开始的整请求 TTFT。timing.model 还覆盖请求准备、PNG 编码、网络等待、重试或校验。

| 配置 | 运行代码摘要 | 调用 | 发送档位 | 有效档位（完整回执） | 收头后 TTFT 样本 | 整请求 TTFT 样本 | 每次 512² PNG 数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2.2 | 581ed78daeb6111b | 82 | default × 82 | 历史回执未保存 | 81 | 0 | 2 |
| v3_fast | 1707234a5f020c79 | 74 | default × 74 | 历史回执未保存 | 74 | 0 | 4 |
| turbo default 初版 | f26552b02e035a62 | 79 | default × 79 | default × 79 | 79 | 79 | 2 |
| turbo default 修订版 | ed4cb6bc5a21a91a | 87 | default × 87 | default × 87 | 87 | 87 | 2 |

正式运行的 benchmark 提交为 `fe6a56bb37727e19def44122b5dae9691858725a`，记录器 SHA-256 为 `affebb923eb122edf53cee5f88b804739c87b4ea9eb1992987810195664a6ef7`。[启动日志](default_launcher.log)

独立快速档探针发出 `priority`，服务器回报 `default`，有效档位为 `default`。探针得到 default，本次六局主评测采用 default。[探针回执](tier_probe/01_turbo_service_probe.response.json)

本次六局是定向配对冒烟。多项协议、规划和执行器改动组合运行，模型采样以及不同轨迹长度均会影响耗时与成功率。[运行器](run_turbo.py) · [复算脚本](score_turbo.py) · [回归测试](../../tests/test_v3_turbo.py)

离线回归结果为 `158 passed in 16.71s`。[测试日志](offline_tests.log)

固定模型输出回放保留在线几何和整臂认证，绕过实际模型调用。按原轮次回放相同输出仍可执行出不同轨迹。这些探针独立于正式六局。[回放数据](planner_replays.json)

| 初态 | 对照版本 | 固定模型输出数 | 规划 s（初版 → 对照） | 控制步 | 原生目标 |
| --- | --- | --- | --- | --- | --- |
| T00/ep004 | 正式修订 `ed4cb6bc5a21a91a` | 5 | 9.066 → 4.722 | 663 → 622 | 0 → 0 |
| T04/ep004 | 中间开发 `852ece13772b08f6` | 9 | 19.222 → 15.747 | 893 → 936 | 1 → 1 |

固定指令的独立 MuJoCo 执行器探针中，上抬和下探各 64 mm 共 105 → 74 步，降幅 29.5%。快版近区实测最大位置导引为 5.0 mm。掌部接近障碍的两次探针均返回 `obstacle_clearance`。该探针采样早于持续受力分支最终收紧，最终分支另有 3 N 回归。[控制器探针](contact_probe.json)

修订版提交 `7cff033`，摘要 `ed4cb6bc5a21a91a`。逐请求核对了两版的模型系统指令和 strict schema 的 SHA-256，均一致。独立离线回归为 `170 passed in 19.27s`。[修订版测试](offline_revised_tests.log) · [修订版启动记录](default_revised_launcher.log)

[离线验证记录](OFFLINE.md) · [运行清单](cohort_manifest.json)

## 原仓库核验

以下命令的退出码均为 0，标准输出均为空。

```console
$ git -C /workspace/agentic_trace status --porcelain
$ git -C /workspace/agentic_trace diff
```
