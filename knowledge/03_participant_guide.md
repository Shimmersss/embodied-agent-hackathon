# 03 自变量黑客松选手指南（摘要）

来源：https://x2-robot.feishu.cn/wiki/BZlUwTVs1iqrIHkQZi2ckMy5n1g（读取于 2026-11-22）。附件 `participant-guide-demo.zip`（7.52 KB）需要在飞书中下载，包含：
- `local_my_task_benchmark.json`：单 Case 任务模板
- `harness.py`：同步 harness，带可替换的 `VisionAgent`
- `requirements.txt`
- `test_harness.py`：离线协议测试，不需要机器人和真实 API

## 主办方提供
已部署的量子1号 Pro、WebUI、推理 client 和 WALLX API。现场会提供机器人 IP、WebUI 地址和赛事 API key。选手不要更换 client，也不要另起一套机器人控制进程。

## 建议的首次运行顺序
1. 定义一个任务和一个测试 Case，写好任务 JSON。
2. 在 WebUI 配置并验证 WALLX 直连推理。
3. 启动本地 harness，验证 client 经 harness 转发到 API。
4. 接入自己的 agent，根据相机画面和机器人状态更新指令。
5. 在相同场景下比较直连和 harness 的表现，逐步改进规划、恢复与完成判断。

## 任务 JSON
- **位置：** 机器人宿主机 `/home/xr/diversity/local_<任务ID>.json`（任务 ID 只用小写字母、数字、`_`、`-`）。文件名去掉 `.json` 后就是 `collection_id`。
- **上传：** `scp local_xxx.json xr@<机器人IP>:/home/xr/diversity/`，然后在 WebUI“任务管理”页刷新。
- **主要字段：**
  - `mode: "benchmark"`、`task_name`
  - `model.config_name`、`model.model_address`、`model.robot_type`、`model.mode_type`（EndPose）、`model.infer_type`（sync）、`model.infer_params`
  - `data[]`：每个 Case 有 `case_id`、`instruction`（必填）、`image_path`、`env_description`、`scores_dict`、`timeout`（秒）
- `env_description` 和评分项不会自动交给 agent；需要时由 harness 自己读取。
- 用 WebUI“编辑模型配置”保存的设置存在 `/home/xr/diversity/local/state/model_overrides.json`，优先级高于任务 JSON 里的 `model`。恢复默认可能会清掉 key。

## 同步 client 参数（量子1号 Pro，G 夹爪）

```json
{"action_horizon": 32, "control_dt": 0.005, "interpolate_multiplier": 8,
 "async_params": {"api_schema": "public_v2", "embodiment": "quanta_x1_pro/gripper-g",
                  "normalization": "provided", "control_context": "masked"}}
```

## WebUI 评测流程
1. 浏览器打开 `http://机器人IP/`，在登录页选择“本地环境”。
2. 在“任务管理”中选择任务，进入“PD 数据采集”页并选中 Case。
3. 点“编辑模型配置”，填写模型地址、EndPose、sync 和上面的参数。
4. 点“开始测评推理模式”，观察机器人执行。
5. 点“结束测评推理模式”，填写各项评分，再点“提交评分”。

停止、回零和评分都只能通过 WebUI / 平台完成。

## harness 与 agent
- **启动：** `python harness.py --host <本机在机器人网络中的IP> --port 8001 --passthrough`，然后在 WebUI 把 `model_address` 改成 `ws://<本机IP>:8001`。注意不能填 localhost。
- **鉴权：** 云端 WALLX 的鉴权由 harness 通过 `WALLX_HEADERS_FILE` 提供（文件权限设为 600）。client 连接 harness 时不带云端 key。
- **视觉 agent：**
  - `VisionAgent.decide()` 调用兼容 Chat Completions 的 VLM，需要支持 `image_url` 图像输入；环境变量 `AGENT_CHAT_URL`、`AGENT_API_KEY`。
  - 输入：总目标、三路画面、机器人状态、上一条指令、最近的指令历史。
  - 输出：`{"instruction": ..., "reason": ...}`。
  - `--agent-every 4` 表示每 4 次模型请求重新规划一次。
- **超时：** agent 10 s；WALLX 单次收发 60 s。agent 返回空、无法解析或超时时，demo 会关闭会话，需要在 WebUI 手动结束。
- **注意：** 文本里的“停止 / 完成”不能控制机器人；任务超时、WebUI 评分和 API 回复都不能替代你自己的完成检测。

## harness 值得改进的方向（原文表格）
- **子目标选择：** 依据当前画面决定下一步，不要每次从第一步重来。
- **记忆与上下文：** 记录已完成阶段、失败原因、物体状态和尝试次数。
- **反馈与恢复：** 区分抓空、掉落、放置失败，限制重试次数并重新规划。
- **调度与延迟：** 控制 agent 调用频率，减少重复的视觉分析。
- **完成与停止：** 按成功条件判断结束，并联动平台的停止与任务生命周期。
- **可复现性：** 固定 Case、版本、提示词和初始场景，保存结构化日志；与直连基线对比。

## 协议补充（与 01 不一致的地方）
- `observation.images` 三路都要是 **JPEG Base64**（可带 `data:image/jpeg;base64,` 前缀），“不能用原始 JPEG bytes”。01 的说法相反。
- H 夹爪范围写作 [0, 5.5]，01 写作 [0, 4.6]。
- 响应的每臂 32 行，**第 31 行重复第 30 行**。
- 仿真要用“仿真指南附带的网关和执行配置”，不能和实机配置混用。说明存在官方仿真接入方式，需向主办方索取仿真指南。
- 错误响应可能是字符串，也可能是对象；遇到错误要停止本轮动作处理，不要重放缓存的动作。
