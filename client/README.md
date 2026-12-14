# `client/` — 本地 60 FPS CG 前端与混合渲染管线

- **技术栈**：**WebGL2 + Three.js + Vite + TypeScript**（跨平台浏览器运行，Node.js >= 20 LTS）。
- **方向指导与设计自主权**：本目录与 [`docs/guidance/05_ARCHITECTURE_DECISION_RECORD.md`](../docs/guidance/05_ARCHITECTURE_DECISION_RECORD.md) **仅规定高层方向、物理边界与通信契约（[`docs/protocol.md`](../docs/protocol.md) v0.2），不对具体游戏设计、3D 前景造型或 CG 算法选型做硬性规定**。任何 Agent 在编写前端实现前，须先与线 B 负责人积极沟通确认细节。
- **联调入口**：
  - 离线开发（0 CU）：`ws://127.0.0.1:30000/v1/realtime_video/generate`（运行 `./.venv/bin/python scripts/mock_server.py`）
  - 真机联调：`wss://colab.diokong.com/v1/realtime_video/generate`（由 Wenhao 启动 Colab G4）

## 高层方向参考（具体算法与视觉风格由线 B 自主选择）
- **异步背景画布（2 三角形全屏 Quad）**：异步 Ring Buffer 接收并解码原生 `16–20 FPS`、`832×464` WebP 帧为 GPU 纹理，**永不阻塞 60 Hz 渲染循环**；可按需搭配客户端延迟掩盖（如 2D Homography）与轻量纯 GLSL 空间清晰化（如 5-tap AMD CAS，轻薄本核显 `< 0.5 ms`）。
- **相机空间 3D 光栅化前景**：仅在相机空间渲染 3D 前景模型（方向参考：第一人称机甲座舱/仪器等，天然规避背景缺 Z-buffer 与世界系断裂问题），手写自定义光照 GLSL Shader（可选结合每帧背景全局白平衡/光色分析驱动前景光照）。
- **独立 3D 几何视口**：消费 `map_update`（`points_xyz`、`points_rgb`、`pose_map_c2w`、`collision_risk`、`explored_ratio`），以 `LingBot-Map 2.0` 坐标系渲染 3D 点云雷达/视锥体；碰撞信号建议做多帧平滑软告警而非硬卡墙。
- **强制实时性能 HUD**：常驻展示 Render FPS、Neural FPS、Chunk Gen ms、Buffer Depth 与实时输入高亮（1.0× 演示视频必现）。

## 避坑红线（基于实测物理约束）
- 不做客户端 4× RIFE/光流强行插帧，不依赖 NVIDIA DLSS；
- 不在神经背景地面中放置世界系 3D 实体（`LingBot-World` 无逐帧 Z-buffer 且实测存在 12.6% Action-Geometry Slip）。

## 与后端对接必知（2026-12-14 更新）
- **显式处理 `type == "error"`**：非 `16:9` 首帧或非法 `first_depth_m` 会触发服务端返回 `{"type": "error", "code": "invalid_first_frame | invalid_first_depth", ...}`（不发 `ready`、不断连），切勿只等 `ready` 造成阻塞；
- **开局 `1.0 s` 确定性校准微运镜**：`init` / `reset` 后前 `1.0 s` 服务端执行纯平移侧移校准并忽略玩家输入（`dynamic_prompt` 不触发，结束后清零累积鼠标增量）；
- **同步与同尺度信号**：`frame.ack_event_id` 与逐 latent `pose_c2w` 已就绪，`map_update.pose_map_c2w[:3, 3]` 与 `points_xyz` 严格同尺度对齐，碰撞信号已含 360°+前向平滑（Three.js 前景相机 `vFOV` 可选参考对齐 `~58.7°` / `hFOV ≈ 90°`）。

> 提醒：所有核心 CG 文件须包含清晰数学推导与坐标系约定注释，确保答辩可独立推导。
