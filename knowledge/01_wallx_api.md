# 01 WALLX-API 教程使用文档（摘要）

来源：https://x2-robot.feishu.cn/wiki/X8USwAP6ci1Eu4kP5rEcKAoonGc（读取于 2026-11-22）。文中几张参数表（任务级字段、infer_params、async_params、algorithm 取值）是内嵌表格，访客视图下没有读到，需要登录后在原文查看。

## 1. 连接
- 地址 `wss://maas-api.x2robot.com/v1/vla/wallx`；WebSocket 握手头 `Authorization: Bearer <key>`，key 由官方提供，放在环境变量 `WALLX_API_KEY`。
- 消息格式：二进制 MessagePack，配合 `msgpack-numpy`。依赖 `websockets`、`msgpack`、`msgpack-numpy`，Python 3.10 及以上。
- 连上后第一帧是握手 metadata，先读掉：`model == "wall-x"`，`model_version == "2610-dualhead-v2"`。
- 第一次推理会做 CUDA 图预热，读超时要留到数十秒（示例 60 s）。

## 2. 本体（embodiment）

| 机器人 | embodiment | 夹爪范围 |
|---|---|---|
| 量子1号 Pro，G 夹爪 | `quanta_x1_pro` 或 `quanta_x1_pro/gripper-g` | [0, 1.526] |
| 量子1号 Pro，H 夹爪 | `quanta_x1_pro/gripper-h` | [0, 4.6] |
| 桌面主从，G / H 夹爪 | `teletwin_desktop/gripper-g`、`teletwin_desktop/gripper-h` | 同上 |

- 后缀必须小写（`gripper-G` 会报错）。
- `normalization` 固定为 `"provided"`；不要传 `dof_mask`、`normalizer`、`robot_id`。
- 量子1号的头部、升降、底盘动作没有充分测试，建议只用双臂。这三项状态可以随请求发送，再用 `return_body` 关掉对应动作，例如 `{"car_pose": false, "head_pose": false, "lift": false}`。

## 3. 请求字段（同步）

| 字段 | 形状 | 说明 |
|---|---|---|
| `embodiment` | 字符串 | 见上表 |
| `normalization` | 字符串 | 固定 `provided` |
| `instruction` | 字符串 | 这一步要做的事，不能为空 |
| `observation.images.front` / `left_wrist` / `right_wrist` | JPEG | 脸部相机和左右腕相机，三路都要，且是同一时刻 |
| `observation.state.left_ee` / `right_ee` | `position`[3]（米）、`rotation_rpy`[3]（弧度）、`gripper`[1] | 本体坐标系下的绝对量；R = Rz(yaw)·Ry(pitch)·Rx(roll) |
| 可选：`state.head_pose`[2]、`state.lift`[1]、`state.car_pose`[3] | — | `car_pose` 是速度 [vx, vy, wz]，不是位姿 |
| 可选：`observation.extra_state` | — | `follow1/2_joints`、电流、末端力矩等，client 会自动带上 |

- **画面方向：** 画面左侧是机器人的右臂。
- **图像格式：** 推荐直接发 JPEG 字节（MessagePack bin），也接受 Base64 字符串（可带 `data:image/jpeg;base64,` 前缀）。注意选手指南（03）的说法相反，见 INDEX 的待确认项。

## 4. 响应
- `{"embodiment", "actions": {"left_ee": {...}, "right_ee": {...}}}`。每臂 `position`[32, 3]、`rotation_rpy`[32, 3]、`gripper`[32]；两臂同一下标是同一时刻。
- 时间参数：`action_horizon = 32`，帧间隔 `row_dt_s = 0.0337` 秒，即一段约 1.08 秒。
- 出错时返回 `{"error": {"code", "message"}}`。

## 5. RTC 异步模式（衔接相邻两段预测）
- 每轮只下发 6 帧（约 0.2 s），然后用新观测再请求。
- 从第二轮起，请求带上 `use_rtc: true`、`inference_delay`（1–4，桌面主从用 4；填 5 或以上返回 `rtc_delay_exceeds_training`）和 `prev_action_chunk`。
- `prev_action_chunk` 的构造：保留上一轮的第 0 帧，再接上第 6 帧及以后的帧；服务端会丢掉第 0 帧。
- `rtc_mode`、`num_flow_steps` 可选，默认按 `training_time`。

## 6. 常见错误
- `unknown_embodiment`：embodiment 名称不对，或大小写错误。
- `missing_field`：instruction 为空，或缺某一路相机，或缺某臂的状态。
- `image_decode_failed`：图像不是合法 JPEG。
- `mixed_schema`：同时写了 `embodiment` 和 `norm_key`，或同时写了 `observation` 和 `views`。
- `normalization_conflict`：用 `provided` 却又传了 `normalizer`，或姿态写成了 `rotation_6d`。

## 7. 机器端 client 与常用命令（量子1号 Pro）
- client 容器：`docker exec -it desktop_client-robot_client-1 bash`（容器名以网页上显示的为准）。Orin 机器的镜像版本要 ≥ v00.13.11。
- 同步推理启动：

```bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh --attach --model-address <地址> --infer-type sync --instruction "put the spoon into the bowl" --embodiment quanta_x1_pro/gripper-g --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":7,"async_params":{"algorithm":"sync","api_key":"<API_KEY>"}}' --home-on-stop
```

- 只动双臂时加 `--return-body '{"car_pose":false,"head_pose":false,"lift":false}'`。
- 同步模式的行为：每次请求一段 32 步，执行完再请求下一段，中间停顿一个推理耗时。
- 双臂回零（mode 9 → 1）：`ros2 service call /realtime_controller_manager/switch_controller_mode protocol/srv/SwitchControllerMode "{mode: 9}"`，然后同样命令把 `mode` 改为 1。
- 升降高度：先切换到 `lift_absolute_movej_controller`，再向 `/lift_position_controller/commands` 发布目标高度（如 0.40 m）。查看当前高度：`ros2 topic echo --once /lift/joint_states`。头部建议不要动。

## 8. harness 示例结构（第五节）
连接关系为 `client ↔ harness ↔ WALLX`。处理流程依次是：接收 client 观测 → 处理（可在这一步把 instruction 改成当前子目标）→ 发给 API → 接收预测 → 校验形状与夹爪范围 → 原样返回 client。client 端的 `--model-address` 填 `ws://<自己电脑的IP>:8001`。
