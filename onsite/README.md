# 现场移植：机器人 client → 我们的 Agent（DeepSeek）→ WALLX

新电脑部署从 [实机部署交接](../实机部署交接.md) 开始。本文保留既有流程和现场标定细节。

现场的连接方式（主办方《黑客松选手指南》）：

```
机器人上的 client（不能换） ──public_v2, sync──▶ 我们电脑上的 harness :8001 ──▶ wss://maas-api.x2robot.com/v1/vla/wallx
   WebUI 填 model_address = ws://<本机IP>:8001          ↑ Agent（DeepSeek）只改写 instruction
```

停止、回零、评分在 WebUI 上操作。默认配置下，harness 改写请求里的 `instruction` 并原样转发 WALLX 回包。赛方允许 harness 调整模型动作，使用同步模式可开启下文的合爪反馈。

## 文件

| 文件 | 作用 |
|---|---|
| `../official/participant-guide-demo/` | 主办方的 `participant-guide-demo.zip`（2026-11-24 从飞书下载，**未修改**）：`harness.py`、`test_harness.py`、任务模板 |
| `onsite_harness.py` | 现场 harness。复用官方的转发、校验、打包函数，接上我们的 Agent（`sim_x2real/agent/agent_proxy.py`） |
| `test_onsite.py` | 离线测试（不连机器人、不调真 API、不调 DeepSeek），写法和官方测试一致 |
| `smoke_client.py` | 假装成机器人 client，往 harness 发几帧观测，验证连到真 WALLX 和真 DeepSeek 的整条链路 |
| `make_keys.sh` | 生成 `~/.wallx_headers.json` 和 `~/.deepseek_key`，权限 600，全程不打印 key |
| `requirements.txt` | 官方依赖加上 Pillow。`.venv/` 已建好（Python 3.13） |

## 相比官方 demo 改了什么

| 官方 demo | 我们的 harness | 原因 |
|---|---|---|
| `VisionAgent` 每 N 次请求调一次大模型，调用期间机器人等着 | Agent 在后台线程跑。DeepSeek 思考时，先用当前指令继续请求 WALLX（规划出来之前直接发任务原文） | `deepseek-flash` 先推理再回答，每次 5–15 秒，规划加读色卡可能超过 30 秒 |
| 只看当前一帧，自己选下一条指令 | 用仿真里调好的 Agent：规划、看图检查每一步、失败先原地重试再重规划、最后整体检查 | 仿真对比实验 |
| 返回空指令就断开 | Agent 判定任务完成后断开（关闭码 1000），由操作员在 WebUI 结束 | 规则规定只能在 WebUI 停止 |
| — | 现场不生成任何回零动作（`AGENT_NO_HOME=1`）；失败后直接重发原指令 | 规则不允许另起控制；WALLX 也不认识“回到初始位置” |
| — | 手臂状态换算成相对开局位姿的偏移，夹爪按 API 量程归一化（G 1.526，H 4.6） | Agent 内部使用相对位姿和归一化夹爪状态 |

## 已经验证的

1. **离线测试：**
   - 官方 `test_harness.py` 5 项通过（4090 和本机 Mac 都跑过）；
   - 我们的 `test_onsite.py` 9 项通过，覆盖默认透传、超时、动作保护、标定取证和任务指令。
2. **仿真回归：** 加了现场开关之后，仿真里 4 个版本（base / local / task / vla）和 hybrid 的离线测试仍然全部通过。这些开关默认关闭，仿真行为不变。
3. **真服务冒烟测试（4090）：** 假 client → `onsite_harness.py` → 真 DeepSeek + 真 WALLX，连发 8 帧，每帧都收到 32 行动作，单帧 0.5–1.7 秒。第 1 帧在 DeepSeek 规划期间发出，用的是任务原文；之后改用 DeepSeek 规划出的 “put the pink tape roll into the brown box”。

## 现场操作步骤

### 单项盲测自测

在运行原厂容器的 EX001 主机上，从项目根目录启动所选的一项。每次独立运行，现场摆放决定本轮内容。

```bash
python3 onsite/run_demo.py demo3 --dry-run
onsite/.venv/bin/python onsite/run_demo.py demo3
```

入口为 `demo1`、`demo2`、`demo3`、`demo4`、`demo5`。摆好道具并在 WebUI 完成复位后，再按回车开始。D1、D3、D5 读取现场色卡，D2 按可见物品分类，D4 用掀开毛巾前后的画面识别露出的物品。D1 未摆色卡时只接受画面里唯一明确的胶带卷。裁判口头指定的额外限制需通过正式流程传入。

脚本使用独立的本机中继端口 8002，默认限时 480 秒，分别保存动作审计、推理日志和客户端日志到 `onsite/runs/`。可用 `--port` 或 `--seconds` 修改。按 Ctrl+C 结束本轮，复位和下一次摆场仍通过现场流程进行。凭据沿用实机部署交接中的文件路径，也可用 `WALLX_HEADERS_FILE` 和 `DEEPSEEK_KEY_FILE` 指定。

```bash
cd onsite
read -rs WALLX_KEY; export WALLX_KEY      # 粘贴现场发的赛事 key（不回显）；不设就用 .env 第 9 行
./make_keys.sh
export WALLX_HEADERS_FILE=~/.wallx_headers.json DEEPSEEK_KEY_FILE=~/.deepseek_key
.venv/bin/python -m unittest test_onsite.py                       # 先确认离线测试通过
.venv/bin/python onsite_harness.py --host <本机在机器人网络中的IP> --port 8001 --passthrough   # 基线：直连 WALLX
.venv/bin/python onsite_harness.py --host <本机IP> --port 8001 --variant vla                  # 再接上 Agent
```

在 WebUI 的“编辑模型配置”里，把 `model_address` 改成 `ws://<本机IP>:8001`（不能填 localhost），参数用 sync、EndPose，以及指南里给的 `infer_params`。每局的日志和图像保存在 `onsite/runs/<时间>/`。

D1 胶带和 D3 方块可通过 `--variant struct --grasp-feedback` 启用抓取反馈。harness 等待第一个明确目标，用腕图、末端位姿、夹爪角和请求包含的双臂关节角决定重抓或放置。同步会话增加 `--guard-actions` 可在模型合爪后保持动作块尾部，等下一次观测再继续。连续两次检测到张爪或夹空时重新检查抓取。修改块尾与 RTC 前缀续接冲突，因此该选项使用 WebUI 的 sync 模式。

现场基线与动作修正对照均可加 `--audit-actions`。harness 在转发前核对动作步数、双臂数组、有限值及 API 夹爪量程，异常时结束会话并由操作员在 WebUI 确认停止。每局的 `action_audit/<session>.jsonl` 记录原始动作、修改后的动作、各动作块的双臂位姿以及 Agent、WALL‑X 和转发各段耗时。首帧相机和标定采样记录在同名 `calib/<session>/`。4090 的现场链路仿真用 `ONSITE_AUDIT_ACTIONS=1` 开启对应选项。动作校验与逐块记录参考 [柏林站网关](https://github.com/leopoldforkl/squarex_hackathon_berlin/tree/2d41db65bd16095b7613e6d5eecb4d0a6181759e)。

现场链路仿真先保持双臂并等待头部和升降轴达到配置位，再把首帧交给读卡和任务规划。这个起步检查由 `onsite_sim.sh` 启用，可用 `WALLX_ONSITE_SETTLE=0` 做启动对照。实际机器人通过 WebUI 完成就绪步骤。

现场使用 G 型夹爪，物理最大张角为 **1.89 rad**。`public_v2` G 型夹爪观察和动作字段量程为 **0–1.526**。两项分别记录在开局标定数据中。机器人上的相机和机械臂标定文件位于 `/opt/xr/config/calibration`。harness 接入实机后记录首个可测机械臂动作和 `motion_elapsed_s`，正式计时以评测的动作起点为准。

## 现场才能确定、需要标定的

| 项目 | 现在的值 | 怎么定 |
|---|---|---|
| G 型夹爪 | `quanta_x1_pro/gripper-g` | 记录物理张角、API 读数与夹口尺寸的对应关系 |
| `AGENT_HOME_BASE_H` | 0.164 m（仿真值） | 开局夹爪离桌面的高度，用尺子量 |
| 抓空判断 | 夹爪先张开到 ≥0.15，再合到 ≤0.03，并保持 2 个动作块 | 在真机上看一次成功抓取和一次抓空时的夹爪读数 |
| `--fast-wait` | 1.0 s | 看现场网络延迟 |
| 头部视角 | 由主办方摆好 | 开局看头部相机能否看到整个桌面和色卡 |
| 用哪个版本 | 建议 `vla`（仿真三轮里最稳），备选 `hybrid` | 现场先跑直连基线，再在同一场景下对比 |

### 到场首轮

1. 用 WebUI 建立同步会话，先加 `--passthrough --audit-actions` 录初始数据。用官方就绪操作实测左右臂开机参考位姿、升降高度、桌边间隙及完整头部视野。柏林站就绪示例是针对臂的中性坐标系和其比赛平台，现场以量子一号 Pro 的实测坐标与视野定值。
2. 从 `/opt/xr/config/calibration` 取头部及腕部标定。核对 RGB 与深度是否对齐，记录内参、相机到机器人基座外参、深度单位、相机与关节的时间戳。用桌面和量过位置的方块测回投误差，双臂各做一次桌面上方的末端位置跟随测量。现场 RGB‑D 合爪修正等这项核对通过后再开。
3. 两臂分别录一次空合爪和一次抓起方块。测 G 型夹爪的开度对实际夹口宽度，核对夹口、腕图和关节状态能否区分夹空、稳定提升、主动开爪与搬运滑落。后续对照沿用同样的道具、摆位和时间预算，记录首次失手发生在哪一步。
4. 每个 Demo 首先核对最容易失分的动作。D1 同条件对照去芯丝带卷直立和平放，确认越过盒沿和整卷入盒。D2 核对小物体在搬运中是否滑落、空瓶是否能直立放盘。D3 核对小方块放到顶层后稳定三秒。D4 用平放去芯丝带卷，检查布边可见与掀巾后是否误带物品。D5 用两条 400 × 300 mm 毛巾，核对桌面对折一次、按色序逐条入盒和松手后外缘是否全在盒内。
5. 若找到可直接使用的残差策略，先离线跑同一份观测和真实 WALL‑X 原始动作，确认其坐标系、夹爪量程、动作步数、修正幅度和延迟。实机先做同场景、同预算的直连与残差对照，随后再扩到全套 Case。

## 风险

- 仿真里 WALLX 的抓取成功率不代表真机。WALLX 是用真实画面训练的，真机上可能更好，但我们的检查阈值是在仿真里定的。
- Agent 判定完成后只会断开连接，机器人要由操作员在 WebUI 停止。
- 仿真里的取巧（毛巾抓取辅助、可动箱子、mock WALLX）都不在这条链路上，现场不受影响。


新版 D3 与 D5 的现场任务文本请包含色卡规则。D3 写明从左到右两两成堆，D5 写明逐色对折一次和松爪入盒。现场 Agent 会等到读出色卡再发第一条物体指令。读卡超时或两轮读取均失败时，harness 结束本次会话，由操作员在 WebUI 停止并复核画面。
