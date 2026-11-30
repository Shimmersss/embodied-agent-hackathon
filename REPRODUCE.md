# 复现教程

2026-11-30 比赛结束后，本机和 4090 上的运行环境都已删除。被删的包括：虚拟环境、X2Real 安装和资产、仿真状态与运行记录、视频、密钥。本仓库只保留代码、文档和这份教程。按下面的步骤可以从零重建。

- 视频、比赛素材和离线依赖不在仓库里，在 [GitHub Release](https://github.com/Shimmersss/embodied-agent-hackathon/releases/latest) 的部署 ZIP 中。
- 规则和成绩见 [官方 A 榜](官方文档/石大极客队%20评测集（A%20榜）.md)、[复盘 HTML](WALL-X_调试复盘与后续路线_2026-11-27.html) 和 [WORKLOG](WORKLOG.md)。

| 部分 | 目录 | 运行在哪 | 第几节 |
|---|---|---|---|
| MuJoCo 脚本仿真，产出提交视频 | `sim/` | Mac / Linux，CPU | 1 |
| 官方 X2Real 仿真 + 真实 WALL‑X + Agent | `sim_x2real/` | Linux + RTX 4090 | 2 |
| 现场 harness（量子一号 Pro 真机） | `onsite/`、`wallx_serial_harness/` | 现场电脑 | 3 |

---

## 1. MuJoCo 仿真（`sim/`）

环境：Python 3.12。

```bash
cd sim
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python build_robot.py      # URDF -> robot/quanta.xml，只需一次
.venv/bin/python tasks/d1.py         # 依次运行 d1.py … d5.py
```

- 输出在 `sim/videos/`：`Dn_*.mp4` 是头部相机第一视角视频，`Dn_*.json` 是判定结果和事件记录。
- 机器人模型取自官方 SDK 的 `urdf/quanta_x1/ex001_robot.urdf`，已放在 `sim/robot/`。
- 细节见 [sim/README.md](sim/README.md)。

## 2. 官方 X2Real 仿真 + 真实 WALL‑X（`sim_x2real/`）

### 2.1 机器与版本

原环境的配置如下：

- 硬件和系统：RTX 4090，驱动 595.99，Ubuntu 24.04.3，系统 Python 3.12.3。
- 磁盘：需要约 60 GB。其中 X2Real 的 `.venv` 28 GB，资产 9.1 GB，资产下载临时占用约 43 GB，解压后可删。
- 所有文件放在一个工作目录里，下文记作 `$W`。原环境是 `/home/chase/LZX`，脚本里写的也是这个路径，换机器时整体替换即可。
- 用到的上游版本：

| 组件 | 来源 | 版本 |
|---|---|---|
| X2Real | `https://github.com/X-Square-Robot/x2real.git` main | `7ed53b4`（2026-11-13） |
| IsaacLabArena | `https://github.com/X-Square-Robot/IsaacLabArena.git` | `a7d8096` |
| policy-space | `https://github.com/X-Square-Robot/policy-space.git` | `6825ed0` |
| Newton | `https://github.com/X-Square-Robot/Newton.git` 的 `x2real` 分支 | 本地镜像的 `publication` 分支，`4465fd5` |
| 资产 | HF 数据集 `x-square-robot/x2real-assets` | 2026-11-22 版 |

### 2.2 安装 X2Real

安装脚本都在 [sim_x2real/deploy/](sim_x2real/deploy/)，是从 4090 原样拷下来的。

1. **装 uv。** 装到 `~/.local/bin/uv`。非登录 ssh 里它不在 PATH 上，脚本里会自己加。
2. **拉源码。** 运行 `deploy/get_sources.sh`：克隆 X2Real，然后执行 `python3 install.py --sources-only` 拉取 `3rd/` 下的 IsaacLabArena 和 policy-space。脚本第一行引用的 `proxy/env.sh` 已经不存在；GitHub 能直连的话，删掉这一行即可。
3. **Newton 镜像（必须做）。** IsaacLab 的 pyproject 把 Newton 指向内网地址 `ssh://git@gitlab.zbl.local:50022/mana/engine/newton.git`，外部拉不到。解决办法：
   ```bash
   git clone --bare https://github.com/X-Square-Robot/Newton.git $W/newton_mirror.git
   git -C $W/newton_mirror.git branch publication x2real   # 让 publication 分支等于 GitHub 的 x2real
   ```
   然后运行 `deploy/run_install.sh`。它用进程级的 `GIT_CONFIG_*` insteadOf 把内网地址改写到本地镜像，同时指定阿里云 PyPI 镜像，最后执行 `install.sh --uv manaenv --skip-source-update --skip-verify`，环境装在 `x2real/.venv/manaenv`。不要加 `uv --no-cache`，否则会经由 `/tmp` 再占一倍空间。
4. **资产。** 先运行 `deploy/get_assets.sh`，通过 hf-mirror 下载到 `$W/x2real_assets_dl`；再运行 `python3 deploy/extract_assets.py`，校验每个分片的 sha256，只解出 `navigation/` 以外的文件（约 4064 个，9.1 GB）到 `x2real/assets`，解完删掉分片。资产清单的哈希对不上，但 X2Real 不校验，可以忽略。
5. **冒烟测试。** 先启动官方网关和 mock（见 2.4），再运行 `deploy/smoke.sh`，跑官方的 `move_bottle_to_bin`；看到 `SMOKE_EXIT=0` 就说明安装可用。`deploy/probe.sh` 是加载了我们 hook 的同一测试。

官方仓库的文件一个都不改。我们新增的东西只有两类：
- `manaenv/defination/shida*` 下的任务配置；
- 通过 `MANAENV_DEPENDENCY_SITE_PACKAGES=$W/shida/hook` 加载的资产和钩子。

### 2.3 部署本仓库的代码

4090 上的目录结构和仓库目录的对应关系：

| 仓库路径 | 4090 路径 |
|---|---|
| `sim_x2real/agent/` | `$W/shida/agent/` |
| `sim_x2real/hook/` | `$W/shida/hook/` |
| `sim_x2real/mock_wallx/` | `$W/shida/mock_wallx/` |
| `sim_x2real/shida_x2real/{make_assets.py,gen_cases.py,gen_tasks.py,run_all.sh}` | `$W/shida/` |
| `sim_x2real/shida_x2real/defination/shida/` | `$W/x2real/manaenv/defination/shida/`；其中的 `physx_gpu.yaml` 还要复制一份到 `$W/shida/` |
| `sim_x2real/bench/` | `$W/bench/` |
| `onsite/` | `$W/onsite_e2e/onsite/`（只在端到端测试时用） |

```bash
R=<本仓库>; W=<工作目录>
rsync -a --exclude __pycache__ --exclude results $R/sim_x2real/agent/      $W/shida/agent/
rsync -a --exclude __pycache__ $R/sim_x2real/hook/        $W/shida/hook/
rsync -a --exclude __pycache__ $R/sim_x2real/mock_wallx/  $W/shida/mock_wallx/
cp $R/sim_x2real/shida_x2real/*.py $R/sim_x2real/shida_x2real/run_all.sh $W/shida/
rsync -a $R/sim_x2real/shida_x2real/defination/shida/ $W/x2real/manaenv/defination/shida/
cp $R/sim_x2real/shida_x2real/defination/shida/physx_gpu.yaml $W/shida/
cd $W/shida && $W/x2real/.venv/manaenv/bin/python make_assets.py   # 生成道具 USD 到 $W/shida/assets_usd/
```

Agent 和桥接跑在系统 Python 3 上，需要装 `websockets`、`msgpack`、`msgpack-numpy`、`numpy`、`Pillow`、`scipy`。

### 2.4 密钥

每个密钥文件第一行是密钥本身，权限设为 `chmod 600`，不要打印，也不要提交进仓库。

| 文件 | 用途 | 对应的环境变量 |
|---|---|---|
| `$W/shida/agent/.wallx_key` | WALL‑X API（`wss://maas-api.x2robot.com`，public_v2） | `WALLX_KEY_FILE` |
| `$W/shida/agent/.deepseek_key` | Agent 用的 DeepSeek | `DEEPSEEK_KEY_FILE` |
| `$W/shida/agent/.gpt_key` | 可选，备用 VLM | 同上，并设 `DEEPSEEK_TOKEN_PARAM=max_completion_tokens` |
| `$W/onsite_e2e/.wallx_headers.json` | 现场 harness 端到端测试 | `WALLX_HEADERS_FILE` |

### 2.5 运行

```bash
cd $W
# 真实 WALL‑X + struct Agent，每局 8 分钟墙钟预算
SHIDA_BACKEND=real AGENT_VARIANT=struct shida/agent/run_case.sh <标签> d1c1 d3c3 d5c3
# 用特权位姿驱动的脚本 mock（oracle），只用来检查场景、协议和评分是否通
AGENT_ORACLE=1 shida/agent/run_case.sh <标签> d1c1
```

- **调用链：** X2Real → 官方网关 `wallx_quanta_x1_whole_body`（127.0.0.1:8001）→ 8002 端口上的 mock 或 `real_wallx.py` 桥接（并行槽位用 8003 和 8013）。`run_case.sh` 会自动占用空闲的槽位 a 或 b。
- **结果位置：** 每局的 API 动作、轨迹（`traj.jsonl`）和评分在 `$W/shida/state/cases/<case>_<标签>/`。设 `SHIDA_VIDEO=1` 可以录三路画面。
- **共享机器：** 只能按 PID 停自己的进程；不要在 ssh 命令里用 `pkill -f` 或 `pgrep -f`，它们会匹配到 ssh 自身的 shell。

### 2.6 关键坑（真实 WALL‑X）

- Python 的 `websockets` 必须设 `compression=None`，否则服务端返回 HTTP 502。
- 状态要用 lift_link 坐标系：开机末端位置约为 (0.349, ±0.266, 0.181)，rpy 为 0。用地面坐标系会被判为超出训练分布（OOD）。
- 夹爪：仿真里 0（闭）到 1（开）乘以 1.526 得到 API 的值（G 夹爪）。真机的物理最大张角是 1.89 rad，由 `onsite_harness` 单独处理。
- 头部俯仰 0.24 rad；桌面颜色 sRGB `#2F9386`，Case 6 用深灰桌垫。
- 每次推理约 0.6–1.0 s，第一次约 3 s。
- 抓取失败的根因分析见 [grasp_rootcause_2026-11-26.md](sim_x2real/agent/results/grasp_rootcause_2026-11-26.md)，更多见 [sim_x2real/README.md](sim_x2real/README.md) 和 [sim_x2real/agent/README.md](sim_x2real/agent/README.md)。

## 3. 现场 harness（量子一号 Pro 真机）

按 [实机部署交接.md](实机部署交接.md) 操作，内容包括安装、授权、WebUI、首轮验收和标定。入口是 `onsite/onsite_harness.py`，串行 harness 在 [wallx_serial_harness/](wallx_serial_harness/README.md)。依赖见 `onsite/requirements.txt`，Python 3.13 可用。
