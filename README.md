# 石大极客队 · Embodied Agent Hackathon

面向量子一号 Pro 的 WALL‑X Agent、五个 Demo 的仿真和评测，以及现场 WebSocket harness。

- [复现教程](REPRODUCE.md)：比赛结束后（2026-11-30）本机和 4090 的运行环境已删除，按它从零重建 MuJoCo 仿真、X2Real + 真实 WALL‑X 和现场 harness。
- [实机部署交接](实机部署交接.md)提供安装、授权、WebUI 配置、首轮验收和传感器标定步骤。
- [私有 Release](https://github.com/Shimmersss/embodied-agent-hackathon/releases/latest)提供完整部署 ZIP，包含比赛素材、视频、关键取证和离线 Python 依赖。
- [官方 A 榜](官方文档/石大极客队%20评测集（A%20榜）.md)和[复盘 HTML](WALL-X_调试复盘与后续路线_2026-11-27.html)记录规则、仿真成绩和故障根因。
- [WORKLOG](WORKLOG.md)记录策略变动、验证和交接状态。

实机入口为 `onsite/onsite_harness.py`。WALL‑X 与视觉服务的凭据由部署电脑单独配置。先通过官方 WebUI 完成直连验收，再在相同设置下接入 `struct` Agent。
