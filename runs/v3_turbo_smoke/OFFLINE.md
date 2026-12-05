# 离线验证与运行设置

正式六局使用提交 `336f5f3`，运行时代码摘要 `f26552b02e035a62`。每局在各自的物理 GPU 0–5 上运行，进程内只看到对应的本地 CUDA 0。评测器记录的物体位姿和碰撞事件只用于事后评分。碰撞监控器版本及源文件摘要见[运行清单](cohort_manifest.json)。

## 回归测试

在项目现有环境中，四个既有测试文件共 110 项，新增 Turbo 测试 48 项，158 项通过。最终验证使用物理 GPU 4，该卡对应的正式局已结束。[测试输出](offline_tests.log) · [测试源码](../../tests/test_v3_turbo.py)

```bash
cd /workspace/agentic_trace_fast
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)" \
PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$PWD/runs/v3_turbo_smoke/.numba_cache" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 PYTHONPATH=src \
.venv/bin/python -B -m pytest -q tests/test_v3_fast.py tests/test_atrace_offline.py \
  tests/test_traceplan.py tests/test_solvers_retime.py tests/test_v3_turbo.py
```

- 用 T00 的初始手部姿态校验竖直方向、绕世界 Z 轴的旋转、四元数符号与周期。协议测试还覆盖错误定位、同轮绑定、跨轮静态锚点、双 RGB 默认值及深度图开关。多个匿名近邻点无法由已选抓取目标、名称或测点对应到被抓物体时，执行器保留歧义项。
- 正式执行入口在主线程用共同截止时间约束种子路径搜索和后处理，并为可中断的阻塞调用设置看门狗。阻塞目标回归要求整次 `add_seeds` 少于 1.3 秒，完整六局的实测最长值单列在主报告。
- CUDA 数值测试对随机及边界点检查原 Checker 与新查询结果，包括格外、排除对象、未知区、手持近场豁免和额外避障框。GPU 选中格子后沿用原近场精查。
- 执行器测试覆盖空抓中断、非空抓后同批继续、抓放后的锚点更新、25 N 力跳变停机及持续受力时虚拟目标相对实测末端不超过 5 mm。
- 在同一 MuJoCo 初态比较正运动学和雅可比。四组输入中最大绝对误差不超过 4.45×10⁻¹⁶，单次测试的 IK 用时从 123 ms 降到 49 ms。[运动学探针](kinematics_probe.json)
- 真实 64 mm 抬升并回落探针记录了 105 与 74 个控制步。该探针在持续受力分支最终收紧之前采样，最终分支另有 3 N 持续受力回归。完整成功率、规划时间及墙钟均取自主报告中的正式六局。[执行探针](contact_probe.json)

## 修订版

修订版提交 `7cff033`，运行时代码摘要 `ed4cb6bc5a21a91a`。修订增加了零分首候选的延迟筛选、已有种子路径的优先完整认证，以及同一静态场景紧邻重试内的精确查询复用。未通过认证的种子继续走原搜索。回归包共 170 项通过，包含原 110 项，以及两个新文件中的候选排序、完整密检和近场几何测试。复核时在上面的 pytest 命令末尾追加 `tests/test_turbo_certified_seeds.py tests/test_turbo_cell_candidates.py`。[修订版测试输出](offline_revised_tests.log)

T00 固定首版的五个模型输出，两个版本都执行在线近场和整臂认证。首版规划 9.066 秒，最终修订版 4.722 秒。两者严格任务都失败。更早返回的合格路径改变了轨迹，控制步数为 663 和 622。T04 固定九个输出时，首版耗时 19.222 秒，在中间开发版本上耗时 15.747 秒，两次完成原生目标。T04 这条回放与最终修订版的构建摘要不同。以上回放不计入正式模型调用或六局指标。[固定输出回放数据](planner_replays.json)

T04 三个固定真实规划输入重复按关、开、开、关运行，比较近场快径。第二次进程从磁盘加载编译缓存时，首次使用包含建表和查询为 31 ms；完全冷编译约 1.6 秒。限时种子规划独立使用原近场查询。两次试验中所有配对的规划结果、终点和样条摘要都一致。
