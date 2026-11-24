# 04 X2Real 官方仿真与 WALLX 接入（调研笔记，2026-11-22）

## 仓库
- X2Real：https://github.com/X-Square-Robot/x2real（检查版本 7ed53b4，2026-11-13）
  - 基于 Isaac Sim **6.0.1**、Isaac Lab 和 Arena，Python 3.12。
  - 仿真资产约 **2.9 GB**（1687 个文件），托管在 HuggingFace `x-square-robot/x2real-assets`。
  - 技术报告：仿真与真机评测分数的线性相关系数为 0.84。
  - 有 `quanta_x1_mobile` 板（Quanta X1 移动操作，3 个 ID case）。也支持 ArtiXon Arm-6A、ARX R5、Franka。
  - 自带 `manaenv/defination/serving/wallx_websocket@v1.0.0.yaml`：`client_kind: wallx`，连接本机 `127.0.0.1:44257` 上的策略服务。
- Policy Space（策略网关，协议 v2，WebSocket + msgpack）：https://github.com/X-Square-Robot/policy-space
  - `policies/wallx/wallx_quanta_x1_whole_body`（Wall-X-preview，Quanta X1）：
    - 把原生 Wall-X 服务转成 X2Real 的 `mobile_semantic_20d@1` 动作格式；
    - action_horizon 为 32；
    - 20 维布局：`follow1_pos[7] | follow2_pos[7] | velocity_decomposed_odom[3] | lift[1] | head_pos[2]`。
  - 网关用 `views` 格式请求原生服务：三路图分别是 `camera_front`、`camera_left`、`camera_right`，均为 JPEG Base64。
  - 原生地址可以用 `WALLX_NATIVE_ENDPOINT` 改成任意 ws/wss 地址，但代码里**连接时不带鉴权头**。
- 比赛的 WALLX 云端 API 同时支持 `observation` 和 `views` 两种格式（错误码 `mixed_schema` 说明了这一点）。所以只要给网关补上 `Authorization: Bearer <key>` 握手头，**理论上 X2Real 就能用比赛同款的云端 WALLX 驱动仿真里的量子1号**。这一点需要拿到 key 后实测，`views` 格式是否还需要 `norm_key` 也待确认。

## 4090 主机现状（`ssh -p 6022 chase@www.shimmer.help`）

| 项目 | 现状 | 是否满足 X2Real |
|---|---|---|
| 系统 | Ubuntu 24.04.3 | ✓ |
| GPU | RTX 4090，24 GB，当前空闲 | ✓ |
| 驱动 | 595.99.02，CUDA 13.2 | ✓（不低于 595.58） |
| CPU / 内存 | 32 核，31 GB | 内存处于下限附近 |
| 磁盘 | 1.8 TB，**剩余约 60 GB（已用 97%）** | 偏紧，需要约 30 GB 以上 |
| 已有 Isaac | 本机安装 Isaac Sim 5.1.0；docker 镜像 `isaac-sim:6.0.0-dev2`；多套 IsaacLab | 版本不对，需要 6.0.1 |
| 其他 | 多人共用：有正在运行的 foundationpose 容器，以及 genie-sim 镜像 | 安装时不要影响他人 |
| 工作目录 | `/home/chase/LZX`（已有 kuavo_vla，1.5 GB） | 新建子目录 `x2real/` |

## 部署结果（2026-11-23，已完成）

- 安装位置：`/home/chase/LZX/x2real`，uv 环境 `.venv/manaenv`（Isaac Sim 6.0.1、IsaacLab / Arena 的 x2real 分支、ManaEnv）；Policy Space 网关单独装在 `.venv/ps`。
- **资产：** HuggingFace 上的资产已更新到 43 GB。只解压了 X2Real 用得到的非 `navigation` 部分（4064 个文件，9.1 GB），因此与仓库 manifest 的版本号对不上；X2Real 运行时不校验 manifest。
- **安装时绕过的问题：**
  - IsaacLab 依赖里 Newton 指向公司内网 GitLab，改用本地镜像 `newton_mirror.git`；
  - uv 虚拟环境里的 python 是软链接，官方安装脚本会把它解析成系统解释器，改为复制解释器本体；
  - 6 处依赖版本冲突，逐个调整。
- **NVIDIA Omniverse EULA：** 用户已同意，运行时设置 `OMNI_KIT_ACCEPT_EULA=YES`。
- **零动作测试：** 用官方模板跑 `quanta_x1_mobile` 板通过，三路相机视频正常。
- **D1–D4：** 已搭成 X2Real 场景，由模拟 WALLX 驱动；过程与结果见 [../sim_x2real/README.md](../sim_x2real/README.md)。
- **梯子：** 已停用并删除。
