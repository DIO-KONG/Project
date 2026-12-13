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

> 提醒：所有核心 CG 文件须包含清晰数学推导与坐标系约定注释，确保答辩可独立推导。
