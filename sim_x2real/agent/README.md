# agent：DeepSeek 驱动的任务 Agent（接 WALLX）

比赛形式是“零样本调用 WALLX + 自己搭 Agent”，所以这里搭的是 Agent 本身：拆任务、看图判断每一步是否完成、失败后重新规划。
Agent 里调用的大模型是 DeepSeek。WALLX 后端有两种：调试动作用的 `mock_wallx.py`（单步模式），以及 11-24 接上的真 WALLX（`mock_wallx/real_wallx.py` 转接主办方 API）。

## 调用链

```
X2Real（ManaEnv）
  └─ 官方网关 wallx_quanta_x1_whole_body :8001
       └─ agent_proxy.py :8002     ← Agent：每次请求都带三路相机图像
            └─ WALLX 后端 :8003     ← mock_wallx.py（SHIDA_MOCK_MODE=atomic），或 real_wallx.py（SHIDA_BACKEND=real）
```

Agent 把网关发来的请求原样转发给 WALLX，只把 `instruction` 从整句任务换成当前子指令。
它**不读仿真内部状态**，只看相机图像，所以同一套代码可以直接用在真 WALLX 和真机上。

## 工作流程

1. **等待（约 3 秒）：** 开局头部还是平视，色卡只露出一角，所以先让手臂保持原位，等头低下来再看。
2. **读色卡（任务提到色卡时）：** 先让 DeepSeek 在头部图像里框出色卡，裁剪放大到 640 px 再读色带，读到两次结果一致才采用。
   框的位置不准或卡不完整时，改用归一化坐标重新定位，再不行就把画面分成四块逐块放大查找。
3. **规划：** 任务原文 + 头部图像 + 色卡读数 → 子指令列表。每条子指令都附带原子动作代码（G1/P2/P3/D1/M1）和看图判断成功的标准。
4. **执行与检查：** 遇到以下任一情况，就用头部和对应手腕相机的图像让 DeepSeek 判断当前这一步“完成 / 进行中 / 失败”：
   - 每隔 6 个动作块（约 6.4 s）；
   - 手臂连续 11 个动作块（约 12 s）没有动；
   - 这一步用满 40 个动作块（约 43 s）。
5. **恢复：** 某一步失败时，用三路相机的当前图像重新规划剩余步骤（重新抓取、把碰歪的东西放回去、跳过已经满足的步骤）。
   重复发出同一条指令时会加上前缀“Try again:”，让 WALLX 知道这是重新开始。整局最多恢复 8 次。
6. **整体检查：** 计划全部执行完后，对照完整任务再检查一遍，没完成就继续补救。

## 文件

| 文件 | 作用 |
|---|---|
| `agent_proxy.py` | Agent 主程序（websocket 中间层、状态机） |
| `prompts.py` | 规划、检查、恢复三种角色的提示词；子指令句式固定在 `GRAMMAR` 里 |
| `card.py` | 色卡定位 → 放大 → 多次读取 |
| `deepseek.py` | DeepSeek 客户端（只用标准库）。`deepseek-flash` 能看图，`deepseek-v4-pro` 只支持文字 |
| `restart_agent_services.sh` | 启动 mock（8003）、Agent（8002）、网关（8001） |
| `run_agent.sh` | `run_agent.sh <tag> d1 d2 ...` 依次跑，日志和图像保存在 `shida/state/agent_<d>_<tag>/` |
| `summ.py` | 汇总一轮的子指令、判断、恢复、注入的故障和得分 |

DeepSeek key 在 4090 上的 `/home/chase/LZX/shida/agent/.deepseek_key`（权限 600），不进日志。

## 模拟 WALLX 的单步模式（`mock_wallx.py`，`SHIDA_MOCK_MODE=atomic`）

- 每收到一条子指令，就执行一个对应的动作：抓取、放到盒里 / 盘上 / 方块上、掀毛巾、回零。
  执行完保持最后的姿态不动，**不会报告成功与否**，成败只能由 Agent 看图判断。
- 抓取不再自动重试（重试交给 Agent）。
- `SHIDA_FAIL_RATE=0.25` 会随机注入两种故障，用来测试 Agent 能否发现并恢复：
  - 抓取时夹爪停在物体上方 4.5 cm 处合拢，抓空；
  - 搬运途中松手，物体滑落。
- 它仍然读取物体的真实位姿来规划动作，这一点和脚本版一样，所以抓取成功率不代表真 WALLX 的水平。
  这里要测试的是 **Agent 这一层**。

## 运行

```bash
ssh -p 6022 chase@www.shimmer.help
cd /home/chase/LZX
shida/agent/run_agent.sh a5 d3 d1                       # 不注入故障
SHIDA_FAIL_RATE=0.25 shida/agent/run_agent.sh f1 d1     # 注入故障
python3 shida/agent/summ.py shida/state/agent_d1_a5    # 查看汇总
```

接真 WALLX（11-24 起）：

```bash
SHIDA_BACKEND=real shida/agent/run_case.sh r1 d1c1            # 仿真每次执行 WALLX 给的 32 行
SHIDA_BACKEND=real WALLX_EXEC=8 shida/agent/run_case.sh r1 d1c1   # 每次只执行 8 行，开启 RTC，Agent 的计时按比例放大
```

`real_wallx.py` 做的转换：
- 手臂状态从仿真的“相对复位位姿”换成 `lift_link` 坐标系下的绝对位姿（API 的训练工作空间是 x −0.12…0.90、y ±0.72、z −0.25…0.85 m，按地面坐标系会被判为超范围）；
- 夹爪 0–1 对应 API 的 0–1.526（G 夹爪）；
- 头部固定低头 0.45 rad、升降固定 0.379 m，只让 WALLX 控制双臂；
- “Return both arms to the home position.” 不发给 WALLX，由转接层自己慢速回到复位位姿；
- websocket 必须关闭压缩，否则服务器返回 502。
WALLX key 在 4090 上的 `/home/chase/LZX/shida/agent/.wallx_key`（权限 600），不进日志。每次请求记录在 case 目录的 `wallx_log.jsonl`。
