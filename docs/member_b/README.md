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
   # 合成渲染模式
   ./.venv/bin/python scripts/mock_server.py
   # 或使用 Wenhao 导出的 G4 真机录包离线循环回放（调优空间锐化/光色耦合/3D 雷达推荐）
   ./.venv/bin/python scripts/mock_server.py --replay recordings/g4_v2_default/recording.msgpack --fps 16
   ```
4. 需要真实 Colab G4 联调时，先用浏览器或 `curl https://colab.diokong.com/health` 确认 `"warm": true`（未开启可微信联系 Wenhao 启动），再将前端 WebSocket 地址切至 `wss://colab.diokong.com/v1/realtime_video/generate`。

### 与后端对接必知（2026-12-14 更新）
- **错误消息处理**：若 `init` 上传的首帧不是严格 `16:9`（或深度格式错误），服务端（含 `mock_server.py`）会返回 `{"type": "error", "code": "invalid_first_frame | invalid_first_depth", ...}` 且不发 `ready`，前端务必处理 `type == "error"` 以防卡死。
- **HTTP `/health` 探活**：真机与 `mock_server.py` 均在同端口提供 `GET /health`（`/healthz`）JSON 接口（含 `warm`、`engine`、`recon_backend`、`vram_used_gb` 等），联调前可 1 秒确认后端就绪状态；离线 `--replay` 模式下 `ready.engine == "replay"`（并附带 `source_engine`）。
- **开局 `1.0 s` 校准微运镜**：每次 `init` / `reset`（不含动态 `prompt` 切换）后前 `1.0 s`，服务端执行确定性侧移校准并忽略玩家输入（结束时自动清零鼠标增量），前端可按需显示 1 秒校准提示。
- **同步与同尺度位姿**：`frame.ack_event_id`、逐 latent `pose_c2w` 及与 `points_xyz` 同尺度对齐的 `pose_map_c2w` 均已在真机就绪；Three.js 相机 `vFOV` 可选参考 `~58.7°`（对应 `hFOV ≈ 90°`）以匹配背景透视。

## 3. 个人开发与排障笔记
- （在此记录关键 Shader 推导、帧调度参数调优与待同步到 `AI_Usage_Log.md` 的事项）
