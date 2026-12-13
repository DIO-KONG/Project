# Member B — 个人工作区文档（请重命名目录为你的英文名/ID）

> 建议认领角色：**60 FPS CG 前端与 Shader 合成器**（技术栈：**WebGL2 + Three.js + Vite + TypeScript**；项目文档仅规定高层方向、物理边界与 `docs/protocol.md` v0.2 契约，**具体前景形态、CG 算法选型与视觉风格完全由负责人与团队讨论后自主决定**，Agent 须积极沟通确认）。

## 1. 本地环境记录（请填写后同步简要条目到根目录 `AGENTS.md`）
- **操作系统**：`TODO (Windows / macOS / Linux)`
- **GPU / 浏览器**：`TODO`
- **前端与本地环境**：`./.venv`（Python 3.12，用于跑 Mock Server）+ `client/`（**WebGL2 + Three.js + Vite + TypeScript**，Node.js >= 20 LTS）

## 2. 离线开发工作流（无需 Colab 凭据）
1. 阅读通用指南与架构边界：[`../guidance/00_INDEX.md`](../guidance/00_INDEX.md)、[`../guidance/05_ARCHITECTURE_DECISION_RECORD.md`](../guidance/05_ARCHITECTURE_DECISION_RECORD.md) 与 [`../guidance/03_TEAM_DEV_SETUP.md`](../guidance/03_TEAM_DEV_SETUP.md)。
2. 核对通信协议：[`../protocol.md`](../protocol.md)（v0.2）。
3. 本地启动 Mock 推流服务器（0 算力消耗，协议与真机 `server/ws_server.py` 100% 对齐）：
   ```bash
   ./.venv/bin/python scripts/mock_server.py
   ```
4. 需要真实 Colab G4 联调时，微信联系 Wenhao 启动云端服务，并将前端 WebSocket 地址切至 `wss://colab.diokong.com/v1/realtime_video/generate`。

## 3. 个人开发与排障笔记
- （在此记录关键 Shader 推导、帧调度参数调优与待同步到 `AI_Usage_Log.md` 的事项）
