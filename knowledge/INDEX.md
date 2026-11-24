# 模型库索引 / Knowledge Index

石大极客队 · BRIGHT 2026 具身智能黑客松（深圳站）。本目录整理主办方资料，供开发 harness / agent 时查阅。
整理日期：2026-11-22。原文以飞书链接为准，下列内容是摘要，密钥一律不写入本目录。

## 资料来源

| # | 文档 | 链接 | 本地笔记 |
|---|---|---|---|
| 1 | WALLX-API 教程使用文档 | https://x2-robot.feishu.cn/wiki/X8USwAP6ci1Eu4kP5rEcKAoonGc | [01_wallx_api.md](01_wallx_api.md) |
| 2 | 石大极客队 评测集（A 榜） | https://x2-robot.feishu.cn/wiki/DIYcwxyasi6GT1kYRCpcTqolnrc | [02_a_board.md](02_a_board.md) |
| 3 | 自变量黑客松选手指南 | https://x2-robot.feishu.cn/wiki/BZlUwTVs1iqrIHkQZi2ckMy5n1g | [03_participant_guide.md](03_participant_guide.md) |
| 4 | X2Real 官方仿真 + Policy Space 网关（GitHub） | https://github.com/X-Square-Robot/x2real | [04_x2real_sim.md](04_x2real_sim.md) |
| — | 比赛规则（附录一原子动作库等） | https://x2-robot.feishu.cn/wiki/YuU6w9ppeiDjd9kLWwVcTlzsnnh | [../submission/atomic_action_library.md](../submission/atomic_action_library.md) |
| — | 报名推文（2026-10-30） | https://mp.weixin.qq.com/s/81kiUSAYhD4wJYRzTJc_Eg | 见下方“比赛形式” |

## 模型与服务

| 名称 | 类型 | 接入 | 要点 | 详见 |
|---|---|---|---|---|
| WALL-X（`wall-x`，版本 `2610-dualhead-v2`） | VLA 动作模型 | `wss://maas-api.x2robot.com/v1/vla/wallx`，握手头 `Authorization: Bearer <key>` | 零样本、不微调；输入三路相机 JPEG + 双臂末端位姿与夹爪 + 一条指令；输出双臂未来 32 帧末端位姿与夹爪，帧间隔 0.0337 s | 01 |
| WAM | 世界-动作模型 | 推文提到会提供，三份文档均未给出接口 | — | 待主办方提供 |
| 视觉 agent（自选） | VLM | 任意兼容 Chat Completions、支持 `image_url` 的服务（`AGENT_CHAT_URL`、`AGENT_API_KEY`） | 读三路画面与状态，返回 `{"instruction", "reason"}` | 03 |
| 机器人 client + WebUI | 平台 | `http://机器人IP/`，“本地环境”登录 | 负责采集观测、执行动作、停止 / 回零、评分；harness 不能替代停止 | 03 |

## 比赛形式（推文 + 选手指南）
- 主办方提供已部署的量子1号 Pro、WebUI、推理 client 和 WALLX API。选手不采集数据、不微调，自行设计任务，用 agent + harness 把规划、判断、反馈与 VLA 的动作结合起来。
- 调用链：`机器人 client ↔ 自己的 harness ↔ WALLX API`。harness 收到 client 的观测，由 agent 改写当前子指令 `instruction` 后转发给 WALLX，再把动作原样返回给 client 执行。
- 本队机型：`quanta_x1_pro/gripper-g`（G 夹爪，开合范围 [0, 1.526]）。控制方式 EndPose，推理方式 sync。

## 本队评测要点（详见 02）

| Demo | K（锁定） | 满分 = 60 × K | 判分要点 |
|---|---|---|---|
| D1 按色序拣选胶带装盒 | 2.0 | 120 | 卷整体在盒内；按提示纸自上而下的顺序 |
| D2 桌面垃圾分类 | 2.1 | 126 | 物品整体在对应盘内；饮料瓶立着；分类以提示卡为准 |
| D3 按色序堆叠小方块 | 2.3 | 138 | 提示纸自上而下 = 塔从下到上；底块在盘内；松手 3 秒不倒 |
| D4 掀开毛巾取物收纳 | 2.8 | 168 | 毛巾完全离开物品、放在桌面一侧；四件都在盒内 |
| D5 按色序折叠毛巾并收纳 | 3.6 | 216 | 四角展开、无 >50 mm 折角；每次对折边缘偏差 ≤30 mm；折好整体入盒 |

## 待向主办方确认（文档之间有出入）
1. **图像格式：** 01 说可以直接发 JPEG 字节（推荐），也可以发 Base64；03 说必须是 JPEG Base64，不能用原始字节。
2. **H 夹爪范围：** 01 为 [0, 4.6]，03 为 [0, 5.5]（本队用 G 夹爪，影响不大）。
3. **插值倍率：** 01 的同步示例为 `interpolate_multiplier=7`，03 为 8。
4. **选手指南示例的机型：** 03 写的是“Desktop G 夹爪”，示例里却填 `quanta_x1_pro/gripper-g`。需要确认 `robot_type` 填什么。
5. **仿真：** 03 提到“仿真指南附带的网关和执行配置”，说明有官方仿真接入方式，需要索取该指南。
6. **WAM 模型：** 推文提到但没有接口文档。
7. **评测集确认：** 02 要求邮件回复确认或指出问题，确认后锁定。D5 建议改用 ≤400×300 mm 的小毛巾。
