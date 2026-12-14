# Member B — 个人工作区文档（Anran）

> 建议认领角色：**60 FPS CG 前端与 Shader 合成器**（技术栈：**WebGL2 + Three.js + Vite + TypeScript**；项目文档仅规定高层方向、物理边界与 `docs/protocol.md` v0.2 契约，**具体前景形态、CG 算法选型与视觉风格完全由负责人与团队讨论后自主决定**，Agent 须积极沟通确认）。

## 1. 本地环境记录
- **操作系统**：Windows 11 + WSL2 (Ubuntu)
- **GPU / 浏览器**：NVIDIA GeForce RTX 5060 Laptop GPU / Microsoft Edge
- **前端与本地环境**：`./.venv`（Python 3.12，用于跑 Mock Server）+ `client/`（WebGL2 + Three.js + Vite + TypeScript，Node.js v24.22.2 / npm v11.19.1）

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

### 应该已经完成以上四点的修改了

## 3. 负责模块
1. SE(3) 相机控制（camera_se3）
2. 异步 Ring Buffer / Pacer
3. 延迟隐藏（Homography / 帧插值）
4. 60 FPS CG 前端（Three.js + WebGL2）
5. GLSL 后处理 Shader
6. 实时 HUD（FPS / Chunk 延迟 / Buffer 深度）

## 4. 个人开发与排障笔记

### 4.1 核心功能实现清单（对应作业 Rubric，已对齐 protocol v0.2）

- **异步 Ring Buffer / 16Hz Frame Pacer**：基于 WebSocket + MessagePack 解码；生产者线程缓存 `ImageBitmap`，渲染循环保持 60 FPS+，但按 16 Hz 节拍消费视频帧，避免一个 chunk 的 16 帧瞬间播完导致画面冻结。
- **显存安全与生命周期**：使用 `displayedBitmap` 保存当前已提交渲染的帧；新帧替换纹理并完成渲染后，再对上一帧调用 `.close()`，修复了 `texSubImage2D: source data detached` 黑屏报错与长时间运行显存泄漏。
- **混合 CG 渲染 (Hybrid CG Compositing)**：正交相机渲染全屏神经视频背景，透视相机渲染 3D 前景层；通过 `renderer.clearDepth()` 实现背景与 3D 前景的深度隔离叠加。
- **真正的单应性延迟隐藏 (H = K ΔR K⁻¹)**：不再只是简单 `texture.offset`；根据鼠标旋转差构造单应性矩阵，在背景顶点着色器中做透视变形，并配合阻尼/新帧吸收实现视角欺骗。鼠标位移同时更新 `camYaw/camPitch` 并同步发送给后端。
- **SE(3) 相机外参与 4 潜帧外推**：按 `camYaw` 将 W/S 投影到世界 XZ 平面；每 100 ms 发送 `se3_pose`，`poses_c2w` 为未来 4 个潜帧外推的 4x4 矩阵（步进 0.25 s），内参改为归一化 `[fx/W, fy/H, 0.5, 0.5]`。
- **透视匹配**：Three.js 前景相机 `vFOV` 设为 `58.7°`，对应约 90° 水平视场，与背景透视匹配。
- **自定义 GLSL 后处理**：通过 `WebGLRenderTarget` + 自定义 Fragment Shader 实现暗角（Vignette）、RGB 色差（Chromatic Aberration）与高受伤强度脉冲；由连续 `collision_risk` 驱动，同时保留 `H` 键本地测试扣血。
- **3D 点云雷达（v0.2）**：解析嵌套数组 `points_xyz` / `points_rgb`，保留完整 X/Y/Z 高度；用 `pose_map_c2w` 驱动雷达中的青色相机视锥体位置和朝向；`collision_risk` 高时雷达背景变红。
- **协议健壮性**：
  - 增加 `GET /health` 探活，启动时打印后端 `warm / engine / vram` 状态；
  - 处理 `type == "error"`，HUD 显示错误码，避免等待 `ready` 卡死；
  - 实现 `init` / `reset` 后 1.0 s 校准窗口：期间忽略鼠标与键盘输入，HUD 显示 `CALIBRATING`，结束后清零鼠标增量；
  - 记录 `frame.ack_event_id`；
  - `R` 键发送 `{"type":"reset","reason":"user_key_r"}`，不再只是本地回血；
  - WebSocket 地址支持 `VITE_WS_URL`，默认 `ws://127.0.0.1:30000/v1/realtime_video/generate`，联调时可切 `wss://colab.diokong.com/...`。
- **实时 HUD**：显示 Render FPS、Neural FPS、Chunk Gen ms、Buffer 深度、按键高亮 / 校准提示 / 错误码。

### 4.2 临时演示代码（后续联调可随时替换或删除）
为证明前端 CG 渲染与 Shader 管线畅通，当前保留以下演示性质代码：
- **3D 第一人称法杖**：Three.js 几何体拼装的临时前景道具，用于验证“3D 前景 + AI 视频背景”混合渲染。后期可替换为真实枪械、载具或座舱。
- **`H` 键测试扣血 / `R` 键重置**：`H` 用于本地触发 GLSL 受击 Shader；`R` 已按 v0.2 发送 `reset` 协议并清零本地测试状态。后续接真实受击逻辑后可移除 `H` 测试键。
- **雷达底环**：用于增强俯视雷达可读性的视觉装饰，不影响点云解析逻辑。

### 4.3 待同步到 `AI_Usage_Log.md` 的事项
- 使用 AI 助手辅助编写 Three.js 双相机渲染循环、`WebGLRenderTarget` 后处理管线、MsgPack 二进制/嵌套数组解析，以及单应性矩阵顶点着色器。
- 手动修正了 `Uint8Array` → `Float32Array` 的 `byteOffset/byteLength` 解析错误，以及 `ImageBitmap.close()` 时机导致的 `source data detached` 黑屏问题。
- 手动排查并解决 WSL 跨 Windows 文件系统下 Vite HMR 热更新失效问题（`server.watch.usePolling`）。
- 手动推导了 OpenCV 相机坐标系到 Three.js/WebGL 的坐标与纹理翻转关系，以及 `H = K ΔR K⁻¹` 的延迟隐藏映射关系。