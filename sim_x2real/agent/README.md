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

D1/D3 的 `struct` 可用 `AGENT_GRASP_FEEDBACK=1` 启用抓取反馈。夹爪闭合后，Agent 用两帧新腕图和实测末端抬升确认抓持，再发送持物放置指令。32 行同步仿真可截住闭爪后的动作，并限制确认前的搬运。RTC 下根据相邻请求的观测切换指令。

仿真可用 `SHIDA_GRASP_SENSORS=1` 增加两臂关节角和实测夹口间距，以及 `SHIDA_HEAD_DEPTH=1` 增加头部深度。双指连续闭空会重抓。腕图未看到目标时，可以用头部目标颜色、指尖附近的深度高度和实测夹口间距共同确认。`AGENT_GRASP_INLINE=1` 在首次抓取和第一次重试沿用完整放置指令，连续失败时改用单独的重抓指令。`AGENT_TAPE_GRASP_RIM=outer` 可用于丝带卷外圈提示对照。

仿真中的既有对照用 `SHIDA_MAX_WALL_S=480` 从首个评分采样计时。正式口径对照增加 `SHIDA_WALL_CLOCK_START=motion`，以首次在观测中测得关节动作作为起点。`motion_start_episode_s` 记录启动用时，`wall_elapsed_s` 是评分采样时间，`wall_stop_s` 是停机检查时间。

`WALLX_RECV_TIMEOUT_S` 控制仿真桥接等待动作块的单次时长，超时后仍按原策略重新连接。默认 90 秒。

仿真 `struct` 可用 `AGENT_WAIT_FOR_PLAN=1` 在首个子指令生成前保持当前位姿，用于对照题目原文在规划期间是否会引发提前操作。

仿真对照可用 `AGENT_CONFIRM_HOLD=1` 在首次确认已完成的子步骤后保持位姿，直到下一次复核。`AGENT_VISUAL_ORDER=1` 允许 D2、D4 在任务允许自由排序时根据当前画面选择先处理的目标。`AGENT_GRASP_RELEASE_RECOVERY=1` 在已确认抓持后连续观测到张爪或夹空时，重新开启抓取检查。桥接可用 `WALLX_USE_HISTORY=1` 为每个连接启用官方 API 的观测历史。

`AGENT_RGBD_ALIGN=1` 在真实 WALL‑X 的仿真 struct 链路启用合爪修正。同步配置使用 `WALLX_RTC=0`、`SHIDA_HEAD_DEPTH=1`、`AGENT_HEAD_DEPTH_TRACE=1`、`SHIDA_GRASP_SENSORS=1`。`WALLX_EXEC` 应与仿真的 `execute_horizon` 一致。控制使用注册后的头部 RGB‑D、单臂末端姿态和实测指尖中点，把得到的接触偏差转换到升降轴坐标系，限制单个观测周期的修正行程。提起后用新腕图、夹口和关节运动复核抓持。若目标被挡或多个候选接近，保留模型动作。`rgbd_trial_audit.py` 单独读取仿真轨迹，计算合爪偏差和物体抬升，用于复盘。

`AGENT_RGBD_CARRY_Z=1` 可独立对照盘外提前降爪。在抓持确认且头部 RGB‑D 唯一定位到目标盘时，夹爪进入盘内前保持离桌高度和夹持。到盘后的落放仍由 WALL‑X 执行。

`AGENT_RGBD_BLOCK_STATIONARY_CLOSE=1` 可单独对照原地空合爪。目标定位明确且预计合爪离目标过远时，如果模型要求合爪而末端平移不足 7 mm，只保持当前夹口，模型计划的位置和朝向照常执行。

`AGENT_RGBD_MEASURED_PREGRASP=1` 试验用实测开口补充归一化夹爪状态。夹口仍至少 18 mm 且模型计划明显收紧时，即使归一化开口低于 0.18，也进行接触点检查。目标定位明确且预计合爪点过远时，保留模型的腕部轨迹并推迟收紧。`AGENT_RGBD_RING_CARRY=1` 在确认抓住丝带卷并提升后，试验拦住搬运中的小幅张爪。夹口连续两次收缩至 12 mm 以下、比抓稳时窄至少 7 mm，且没有主动松爪时，触发重新抓取。两项均默认关闭。

`AGENT_VLM_GROUND=1` 在已经启用 RGB‑D 的 struct 同步仿真中打开视觉定位试验，范围为电池和按颜色命名的方块。每个目标最多用 `AGENT_MODEL` 在后台请求两次头图框选。动作回路用当前注册深度复核框内的唯一候选和世界坐标连续性。定位有效时，复用接触点修正，并在预计已对准、实测指尖仍偏离时延迟合爪。结果及动作来源记录在 `vlm_ground_*`、`vlm_close_deferred` 和原有 RGB‑D 事件中。默认关闭。

`AGENT_RGBD_ADVANCE_OPEN_PREFIX=1` 为上述同步仿真保留被短执行窗口截掉的张爪意图。电池和方块步骤中，已测得空爪且指尖距桌面至少 40 mm 时，可把紧接的持续张爪从未执行尾部渐进带入前缀。这里只修改夹爪列，保留原有腕部动作。下一帧记录实测夹口。此试验默认关闭，独立于 DeepSeek 定位开关。

`AGENT_VLM_ACTIVE_ALIGN=1` 在 DeepSeek 和 RGB‑D 均启用的 8 行同步仿真中，选择离已核验方块接触点较近的一臂，主动修正前缀 XYZ。下一观测核对实际指尖相对接触点的 XYZ。实测误差在 11 mm 内、夹口至少 28 mm，且 WALL‑X 提出合爪时，短暂保持腕位执行合爪。视线丢失时需要当前深度重新确认接触点。前缀、实测和合爪分别记录为 `vlm_active_prefix`、`vlm_active_measured` 和 `vlm_active_close`。默认关闭。

`AGENT_VLM_ACTIVE_DEPTH_FALLBACK=1` 允许在 DeepSeek 已返回一次结果、当前无可用框选时，用连续两次唯一且相距不超过 10 mm 的 RGB‑D 接触点启动同一对准流程。启动来源记录于 `vlm_active_arm`。默认关闭。

`AGENT_RGBD_WRIST_LIMIT=1` 使用仿真第 6 关节限位和实测旋转轴，在低位接近方块且腕轴接近限位时，小幅向关节余量更大的一侧调整腕部朝向。继续用实测指尖执行 11 mm 合爪门槛。`AGENT_RGBD_WRIST_RECHECK=1` 在头部深度暂时丢失时，腕图目标位置连续且实测关节变化较小，可以短时保持最近已验证的张爪末端目标。两项默认关闭。恢复合爪需要当前三维接触点。

`real_wallx.py` 做的转换：
- 手臂状态从仿真的“相对复位位姿”换成 `lift_link` 坐标系下的绝对位姿（API 的训练工作空间是 x −0.12…0.90、y ±0.72、z −0.25…0.85 m，按地面坐标系会被判为超范围）；
- G 型仿真归一化夹爪 0–1 对应公开 API 字段 0–1.526。现场 G 型的物理最大张角为 1.89 rad；
- 头部固定低头 0.24 rad、升降固定 0.379 m，只让 WALLX 控制双臂；
- “Return both arms to the home position.” 不发给 WALLX，由转接层自己慢速回到复位位姿；
- websocket 必须关闭压缩，否则服务器返回 502。
WALLX key 在 4090 上的 `/home/chase/LZX/shida/agent/.wallx_key`（权限 600），不进日志。每次请求记录在 case 目录的 `wallx_log.jsonl`。


## 新版 D3 / D5

任务文本包含新版规则时，Agent 等色卡步骤生成后才开始操作。D3 为每组独立生成底块和顶块指令，并复核盘内左右位置与组内支撑。D5 为卡中每种颜色生成一次对折和一次入盒，确认整条毛巾松爪后都在盒内再进到下一种颜色。复核发现折层被掀开时恢复当前折层。真实 WALL‑X 的主动抓取反馈按原配置启用，D5 的折叠和入盒使用多视图状态复核。
