# Member B — 个人工作区文档（请重命名目录为你的英文名/ID）

> 建议认领角色：**60 FPS CG 前端与 Shader 合成器**（技术栈已定：**WebGL2 + Three.js + Vite + TypeScript**；具体模块划分、3D 前景与 Shader 效果由负责人自行合理安排，只需遵守 `docs/protocol.md` 协议契约）。

## 1. 本地环境记录（请填写后同步简要条目到根目录 `AGENTS.md`）
- **操作系统**：`TODO (Windows / macOS / Linux)`
- **GPU / 浏览器**：`TODO`
- **前端与本地环境**：`./.venv`（Python 3.12，用于跑 Mock Server）+ `client/`（**WebGL2 + Three.js + Vite + TypeScript**，Node.js >= 20 LTS）

## 2. 离线开发工作流（无需 Colab 凭据）
1. 阅读通用指南：[`../guidance/00_INDEX.md`](../guidance/00_INDEX.md) 与 [`../guidance/03_TEAM_DEV_SETUP.md`](../guidance/03_TEAM_DEV_SETUP.md)。
2. 核对通信协议：[`../protocol.md`](../protocol.md)。
3. 本地启动 Mock 推流服务器（0 算力消耗，模拟 16 FPS 神经帧 + 3D 雷达点云）：
   ```bash
   ./.venv/bin/python scripts/mock_server.py
   ```
4. 需要真实 Colab G4 联调时，微信联系 Wenhao 启动云端推理与转发。

## 3. 个人开发与排障笔记
- （在此记录关键 Shader 推导、帧调度参数调优与待同步到 `AI_Usage_Log.md` 的事项）
