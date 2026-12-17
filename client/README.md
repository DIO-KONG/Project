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

## 快速运行与构建
```bash
# 1. 启动离线 Mock 推流端（支持真实 OpenCV SE(3) 与静态 3D 地标；可选加 --enable-intro-sweep 测试 1s 校准）
./.venv/bin/python scripts/mock_server.py --fps 16

# 2. 启动前端开发服务器（浏览器打开 http://localhost:5173，加 ?ws=wss://colab.diokong.com/v1/realtime_video/generate 可直连 G4）
cd client && npm install && npm run dev

# 3. 严格 TypeScript 校验与生产构建
cd client && npm run build
```

## 模块结构与操作热键
- [`src/core/camera_se3.ts`](src/core/camera_se3.ts)：OpenCV $SE(3)$ 相机运动学（$\le 45^\circ/\text{s}$ 限幅、4 潜帧外推、`event_id` 姿态历史与开局 1.0s 校准零顿挫同步）
- [`src/core/ring_buffer.ts`](src/core/ring_buffer.ts)：有序异步 `ImageBitmap` 解码队列、自适应 16 Hz Pacer 与安全 GPU 纹理释放
- [`src/render/background_pass.ts`](src/render/background_pass.ts)：逐像素 $H = K \Delta R K^{-1}$ 旋转时间扭曲与 5-tap AMD FidelityFX CAS 锐化
- [`src/render/light_sampler.ts`](src/render/light_sampler.ts) + [`src/render/foreground_pass.ts`](src/render/foreground_pass.ts)：16×9 背景光色采样耦合 + 相机空间机甲座舱（Blinn-Phong + 半球光 + Schlick Fresnel）
- [`src/render/radar_pass.ts`](src/render/radar_pass.ts)：OpenCV → Three.js ($B=\mathrm{diag}(1,-1,-1)$) 3D 点云雷达、动态 `d_ref` 比例环与轨迹视锥
- **热键**：`WASD` 移动、`Q/E` 升降、`Shift` 冲刺、点击画布锁定鼠标转头、`M` 切换控制模式（`SE(3)` / `KEYS`）、`C` 开关 CAS 锐化、`F` 开关机甲座舱、`R` 热重置

## 2026-12-18 真机试玩反馈与后续迭代建议（备忘，暂未实施）
- **5-tap CAS 锐化已验证有效**：`832×464` 真机流下观感清晰度有明显提升，继续保留。
- **体验级延迟缓解（操纵杆先动、画面后动）**：实测端到端延迟约 `1.0–1.5 s`（峰值 `~2000 ms`），后续可结合驾驶舱操纵杆/姿态仪即时联动动画吸收体感延迟，并优化鼠标限幅拖尾与 Ring Buffer 低水位。
- **座舱 3D 资产升级**：当前 `foreground_pass.ts` 中的程序化几何仅作管线验证占位，待游戏设计侧（Member C）物色可用泰坦/机甲驾驶舱 `.glb` 模型后替换。
- **雷达图形态升级**：因方案 A 点云聚焦当前 FOV，左下角独立方形小地图偏突兀，后续建议改为嵌入驾驶舱仪表台的**扇形/驾驶舱雷达图**。
- **前景光照策略**：先沿用当前 `16×9` 背景光色耦合方案继续结合正式首帧验证效果；若表现不够理想，再回退/补充前端内置机甲座舱光源。
