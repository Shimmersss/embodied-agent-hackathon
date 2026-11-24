# 现场移植：机器人 client → 我们的 Agent（DeepSeek）→ WALLX

现场的连接方式（主办方《黑客松选手指南》）：

```
机器人上的 client（不能换） ──public_v2, sync──▶ 我们电脑上的 harness :8001 ──▶ wss://maas-api.x2robot.com/v1/vla/wallx
   WebUI 填 model_address = ws://<本机IP>:8001          ↑ Agent（DeepSeek）只改写 instruction
```

停止、回零、评分都只能在 WebUI 上做。harness 只改写请求里的 `instruction`，WALLX 的回复原样转回 client。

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
| — | 手臂状态换算成“相对本局开始时位姿的偏移”，夹爪除以 1.526（H 夹爪除以 4.6） | Agent 内部用的是这种格式 |

## 已经验证的

1. **离线测试：**
   - 官方 `test_harness.py` 5 项通过（4090 和本机 Mac 都跑过）；
   - 我们的 `test_onsite.py` 4 项通过：DeepSeek 慢时不阻塞机器人、回复逐字节原样转发、只改 instruction、完成后用 1000 断开、上游超时用 1011 断开而不是重放旧动作、状态换算正确。
2. **仿真回归：** 加了现场开关之后，仿真里 4 个版本（base / local / task / vla）和 hybrid 的离线测试仍然全部通过。这些开关默认关闭，仿真行为不变。
3. **真服务冒烟测试（4090）：** 假 client → `onsite_harness.py` → 真 DeepSeek + 真 WALLX，连发 8 帧，每帧都收到 32 行动作，单帧 0.5–1.7 秒。第 1 帧在 DeepSeek 规划期间发出，用的是任务原文；之后改用 DeepSeek 规划出的 “put the pink tape roll into the brown box”。

## 现场操作步骤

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

## 现场才能确定、需要标定的

| 项目 | 现在的值 | 怎么定 |
|---|---|---|
| 夹爪型号 | `quanta_x1_pro/gripper-g`（行程 1.526） | 看工位上的实机；H 夹爪改成 `gripper-h` |
| `AGENT_HOME_BASE_H` | 0.164 m（仿真值） | 开局夹爪离桌面的高度，用尺子量 |
| 抓空判断 | 夹爪先张开到 ≥0.15，再合到 ≤0.03，并保持 2 个动作块 | 在真机上看一次成功抓取和一次抓空时的夹爪读数 |
| `--fast-wait` | 1.0 s | 看现场网络延迟 |
| 头部视角 | 由主办方摆好 | 开局看头部相机能否看到整个桌面和色卡 |
| 用哪个版本 | 建议 `vla`（仿真三轮里最稳），备选 `hybrid` | 现场先跑直连基线，再在同一场景下对比 |

## 风险

- 仿真里 WALLX 的抓取成功率不代表真机。WALLX 是用真实画面训练的，真机上可能更好，但我们的检查阈值是在仿真里定的。
- Agent 判定完成后只会断开连接，机器人要由操作员在 WebUI 停止。
- 仿真里的取巧（毛巾抓取辅助、可动箱子、mock WALLX）都不在这条链路上，现场不受影响。
