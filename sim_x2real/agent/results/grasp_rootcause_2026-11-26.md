# 真实 WALL‑X 抓取失败根因（2026-11-26，交给 Codex）

数据：4090 `shida/state/cases/` 下 r10、v6struct-1、v7agent-1、v8struct-1、g26s1/g26d1、v9*、v9grip5* 各局的 `traj.jsonl`
（`tips` = 每只夹爪两指尖中点，`gap` = 指间距）。复现脚本：
`bench/diagnostics/grasp_closes.py`（每次合爪时指尖相对最近物体的偏差及之后 30 帧的提升高度）、
`bench/diagnostics/reach_lift.py`（每个物体指尖最近距离与最大提升）。在 4090 上运行：
`cd /home/chase/LZX/shida/state/cases && python3 - < grasp_closes.py`。

## 结论

1. **下爪位置系统偏差（主因）。** 离物体 15 cm 内的合爪，指尖中点相对物体中心的中位偏差：
   右臂（127 次）x −1.6 cm（偏近机器人）、z +2.3 cm（偏高），提起 >3 cm 共 18 次；
   左臂（50 次）x −3.4 cm、z +2.5 cm，提起只有 1 次。
   胶带（外径 9 cm 的环、夹 1.6 cm 环壁）能容下这个偏差；方块 2.5 cm、电池约 3.2 cm、平放牌盒 1.8 cm 高、纸巾 2 cm 高都容不下。
   例：d3c1_v9grip5-1 第 7 帧右爪在红块中心上方 1.6 cm 处合拢，夹空。
   **怀疑部分偏差是仿真桥接造成的**：`mock_wallx/real_wallx.py` 的 `api_to_sim` 用常数 `HOME`（开机末端位置，lift 坐标系）
   和 `LIFT_X/LIFT_Z0` 把 WALL‑X 的绝对末端位置换算成仿真里的增量；这些常数没有和真机核对。真机上没有这一步换算。
2. **WALL‑X 开环执行。** 大量合爪发生在离任何物体 20–60 cm 处（空爪搬运）。
   d3c1_v9grip5-1 第 20 帧夹住红块（gap 2.8 cm = 块宽，块升高 1 cm），第 21 帧又张开；
   d2c6_v8struct-1 电池升高 4.8 cm 后在 gap 不变（4.5 cm）的情况下滑落。
3. **仿真外观差异（次要）。** 桌面已按官方照片改为绿色 `#2F9386`；物体外观尚未与实物逐一对比。

已排除：夹爪力度（oracle d3c1 在力度上限 200/20/5 N·m 下都夹得住，见 `hook/shida_case_runtime.py` GRIP_EFFORT 注释）。

## 建议的下一步（按优先级）

A. **验证换算偏差（仿真诊断，不改真机路径）。** 在 `api_to_sim` 里按臂加可配置的固定修正（如环境变量
   `WALLX_SIM_OFFSET_L/R`，起点：右 x +1.6 / z −2.3 cm，左 x +3.4 / z −2.5 cm），用 d3c1、d2c6、d1c3 各跑 2 次，
   与不加修正的结果对比。若提升明显，说明偏差主要来自换算：仿真里按校准后的常数重新评估 WALL‑X，
   现场优先用 `onsite_harness.calib_dump`（`<run-dir>/calib/`）核对真机开机末端位置。
B. **摆放与任务设计（用户决定）。** 牌盒竖放；方块可换就用 4–5 cm；单手物品放右臂一侧。
C. **Agent 抓取中检查。** 每个动作块用腕部相机问"物体在两指之间吗"，结合 gap 与物体宽度判定；
   夹空立即重发 pick up，不让空爪进入放置；试指令里指定手（"with the right hand"）。
D. **指令措辞对照**（"from the top"、"grasp the middle of …"），看下爪高度是否下降。

注意：4090 共享，只按 PID 停自己的进程，不要在 ssh 命令里用 `pkill -f`/`pgrep -f`；不要打印密钥文件。
