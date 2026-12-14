# Phase 1–3 开发实施指导（实时双流闭环与三线并行）

> **最新状态（2026-12-14 更新）**：Phase 0、Phase 1 推流、Phase 3 后端 3D 重建双流及 **2026-12-14 全量后端工程加固（30 项 `pytest` 通过）** 均已落地：
> - Colab G4 (`RTX PRO 6000 Blackwell`, `sm_120`) 单流经 Cloudflare Tunnel 实测 **`20.29 FPS` / `6.77 Mbps`**，挂入同卡 `LingBot-Map 2.0` 后双流经 `wss://colab.diokong.com/v1/realtime_video/generate` 实测 **`18.36 FPS` / `6.17 Mbps`、热重置 `349.5 ms`**（详见 [`../../benchmarks/g4_diokong_dual_stream_e2e.json`](../../benchmarks/g4_diokong_dual_stream_e2e.json)）；
> - 120 秒连续交互压测 **154 chunks / 7 rollouts / 2332 frames，`underruns=0, dropped_chunks=0, lost=0`，零 OOM**；
> - 实测 G4 费率 **`12.35 CU/hr`**；实测 `colab ssh -L` 中继带宽仅 `~0.38 Mbps`，实时推流已正式切为 **Cloudflare Named Tunnel（`scripts/colab/start_tunnel.py`）**。
> - **重要原则**：本文档与 [`05_ARCHITECTURE_DECISION_RECORD.md`](./05_ARCHITECTURE_DECISION_RECORD.md) **仅界定高层方向、物理边界与协议契约（[`../protocol.md`](../protocol.md) v0.2）**，不对具体游戏设计、视觉风格或 CG 算法选型做任何硬性规定；各线 Agent 须与对应负责人积极沟通确认后再实现细节。

---

## 一、Phase 0 实测数据揭示的 4 个关键架构设计约束

在写第一行正式代码前，以下 4 条来自真实日志的约束必须直接指导 Phase 1 实现：

1. **真实输出分辨率为 `832×464`（而非 `832×480`）**：
   - `lingbot-world-v2-realtime` 按 VAE `stride=8, patch=2` 对齐潜空间后，实际帧尺寸为 **`832×464`**（宽高比 `1.7931`）。
   - 前端渲染四边形、相机内参宽高比与 Homography 矩阵必须直接读取服务端 `ready` 消息返回的 `width`/`height`（默认 `832×464`），避免画面拉伸或投影错位。
2. **模型进程必须常驻，严禁每次重连/重置重编译**：
   - 日志显示：热加载权重仅需 **`3.9 s`**，但带 `.inductor_cache` 跑通前 6 个 chunk 的预热仍需 **`~80.0 s`**。
   - 因此 `server/ws_server.py` 必须把 `LingBotWorldPipeline` 保持为**单实例常驻进程**；玩家按 `R` 重置关卡或客户端断线重连时，**只重置 `LiveSource` / KV-Cache rollout 状态**（耗时 `< 2 s`），绝不重启 Python 进程！
3. **`key -> pixel` 延迟为 `1437 ms`（`visible p50 = 1537 ms`）—— CG 延迟掩盖的黄金卖点**：
   - 即使后端达到 `19.18 FPS`，因果分块生成（4 潜帧/块）决定了玩家按键到神经像素可见仍有约 `1.44–1.54 s` 固有延迟。
   - 这正好让前端 **2D Homography 鼠标转头即时扭曲（$H = K R(\Delta\theta) K^{-1}$）** 和 **60 FPS 混合 3D 前景渲染** 拥有极强的工程必要性和论文说服力（将主观响应延迟压到 `< 16.7 ms`）。
4. **每 chunk 有 `~166 ms` 算力盈余（`834 ms` vs `1000 ms`）**：
   - 在 `16 FPS` 稳态推流目标下，G4 GPU 每 chunk 留出约 `166 ms` 富余时间 + 60 GB 以上剩余显存，足以在 Phase 3 顺利塞入 WebP 异步编码与同卡 `LingBot-Map` 关键帧 3D 重建。

---

## 二、技术栈决策与团队边界说明

1. **前端渲染技术栈（已确定）**：**WebGL2 + Three.js + Vite + TypeScript**（`client/`）
   - 跨 Windows / macOS / Debian 13 浏览器原生 60 FPS 零驱动运行；
   - 原生支持 GLSL `ShaderMaterial`、3D 前景网格/粒子及 `THREE.Points`（天然契合 3D 点云雷达小地图）；
   - 浏览器通过 `@msgpack/msgpack` + 原生 `WebSocket` 直连 `ws://127.0.0.1:30000/v1/realtime_video/generate`。
2. **协议契约与自主权边界（仅定方向，不限细节）**：
   - **唯一强约束**：[`../protocol.md`](../protocol.md)（v0.2）定义的 WebSocket + MessagePack 通信契约、前端 `WebGL2 + Three.js + Vite + TypeScript` 栈、以及 [`05_ARCHITECTURE_DECISION_RECORD.md`](./05_ARCHITECTURE_DECISION_RECORD.md) 中基于实测的物理边界（如不做 4× RIFE/DLSS、不在神经背景地面放世界系 3D 物体）。
   - **完全开放的自主决策区**：**线 B（前端 CG 算法选型、前景 3D 形态、Shader 风格与 HUD）与线 C（游戏题材、玩法规则、资产与报告组织）的一切具体细节均由各自负责人与团队充分讨论后自主决定**，下文仅列参考方向与联调验收基准，绝非死板指令。

---

## 三、三线并行任务方向与当前状态

### 线 A：云端实时推流引擎与 3D 感知（负责人：Wenhao，目录：`server/`）

**已完成（2026-12-14）**：
- [x] `server/control.py`、`server/world_engine.py`、`server/recon_3d.py`（`LingBot-Map 2.0`）、`server/ws_server.py` 落地并通过 **30 项 `pytest` 单测**；
- [x] **点云与 8 帧前缀加固**：开局 `1.0 s` 确定性侧移+前移校准微运镜（零顿挫交还控制）、精确 rollout 索引 8 帧前缀与 `use_raw_first_frame` A/B 开关、前缀 8 帧联合高置信度 `d_ref` + `--enable-metric-depth-anchor` 外部米制尺度标定、`pose_map_c2w` 与 `points_xyz` 严格同尺度对齐；
- [x] **稳态 3 级 `persistent` 门控与混合碰撞**：`persist/query/skip` 三级门控保护 64 帧滑窗、向量化真多帧体素投票（`view_hits` 每帧至多 `+1`）、世界系垂直躯干带去地面 + 360°/前向混合碰撞与 Attack-Release EMA；
- [x] **推流契约与工程硬化**：严格 16:9 首帧强校验与 `error` 响应、逐 latent 绑定 `pose_c2w` / `ack_event_id`、独立非抢占 `map_update` 高优队列、默认 WebP 质量 `88`、`se3_pose` `≤45°/s` Rodrigues 限幅与 NaN 容错、空闲 GPU 自动暂停；
- [x] `scripts/colab/run_server.py` + `scripts/colab/start_tunnel.py`（Cloudflare Named Tunnel `wss://colab.diokong.com/v1/realtime_video/generate`，占 0 SSH 槽位）真机端到端双流打通：**`18.36 FPS`、`6.17 Mbps`、热重置 `349.5 ms`**；
- [x] 协议对齐 [`../protocol.md`](../protocol.md) v0.2（含 `error` 与 16:9 校验），同步更新 `scripts/mock_server.py` 与 `tests/test_mock_server.py`。

**下一阶段（真机调优与玩法协同）**：
- [ ] **Colab G4 真机重测与消融调优**：在 G4 实测 `use_raw_first_frame` A/B 对照、导出 `.ply` 点云与碰撞曲线微调 `ReconConfig` 阈值并记入 `benchmarks/`；
- [ ] **玩法闭环协同**：待线 C 确定具体玩法判定规则后，按需接入轻量 VLM/CLIP 裁判与 `game_state`。

---

### 线 B：60 FPS 异步 CG 前端（负责人：Member B，目录：`client/` — 方向参考，具体选型自主）

> **重要提醒**：以下列出的是**技术方向与接口基线**，**具体 3D 前景造型（如机甲座舱/飞船/手持设备）、CG 算法选型（如 Homography、AMD CAS 或其他清晰化/光照/着色算法）与视觉风格均不做硬性规定**，请 Agent 务必先与 Member B 积极沟通确认后再动手编码。

**核心接口与物理基线**：
1. **脚手架与离线联调**：`WebGL2 + Three.js + Vite + TypeScript`，日常直连本地 `./.venv/bin/python scripts/mock_server.py --port 30000 --fps 16`（0 CU 消耗）；真机联调仅需把 URL 切到 `wss://colab.diokong.com/v1/realtime_video/generate`。
2. **异步环形缓冲与 60 Hz 渲染循环**：
   - WebSocket 异步解码 MessagePack 与 WebP `ImageBitmap` 写入有界环形队列（满则 Drop-oldest）；**须显式处理服务端 `type == "error"` 响应**（切勿只等 `ready` 导致界面卡死）；
   - 知晓服务端在 `init` / `reset`（不含动态 Prompt）后会执行 **`1.0 s` 确定性校准微运镜**（期间忽略玩家输入，结束时自动清空鼠标增量），前端可按需显示简短雷达校准提示；`frame.ack_event_id` 与逐 latent `pose_c2w` 已真机就绪；
   - 背景纹理按原生 `16–20 FPS` 刷新在 2 三角形全屏 Quad 上（**不做 4× RIFE/DLSS 插帧**），**渲染主循环稳跑 60 Hz、断流绝不冻屏**。
3. **相机空间 3D 前景 + 自定义 GLSL Shader（正统 CG 核心，算法自主选型）**：
   - 仅在相机空间渲染 3D 前景（避免与无 Z-buffer 的神经背景发生世界系遮挡/滑步冲突），配合手写光照/材质 GLSL Shader（可选结合帧白平衡/全局光色分析实现背景→前景光照耦合；Three.js 透视相机 `vFOV` 可选参考 `~58.7°` 以对齐 `16:9` 下 `hFOV ≈ 90°` 的背景透视）；
   - 背景增强可自主选择 2D Homography 延迟掩盖、轻量纯 GLSL 空间清晰化（如 5-tap AMD CAS，轻薄本核显 `< 0.5 ms`）或其他合适方案。
4. **独立 3D 几何视口与强制性能 HUD**：
   - 消费 `map_update`（`points_xyz`、`points_rgb`、已严格同尺度对齐的 `pose_map_c2w`、含 360°+前向平滑的 `collision_risk`、`explored_ratio`），在独立 3D 视口以 `LingBot-Map 2.0` 坐标系渲染点云与相机视锥体；碰撞信号建议做容错软告警而非硬卡墙；
   - 屏幕常驻实时性能 Debug HUD（Render FPS、Neural Stream FPS、Chunk Gen ms、Buffer Depth、按键高亮——1.0× 演示视频强制要求可见）。

**线 B 联调验收基准**：
- [ ] 连接 `scripts/mock_server.py` 稳定 60 FPS 渲染，交互响应平滑；
- [ ] 暂停或断开 Mock Server 3 秒，UI 与前景仍维持 60 FPS 不冻屏，恢复后自动续播；
- [ ] 切换 URL 至 `wss://colab.diokong.com/v1/realtime_video/generate` 零代码改动直通 Wenhao 的真实 Colab G4 双流后端。

---

### 线 C：关卡种子资产、闭环玩法与技术报告（负责人：Member C，目录：`assets/`, `docs/report/` — 方向参考，具体设计自主）

> **重要提醒**：以下仅列方向参考与资源规格，**具体游戏题材、关卡风格、闭环胜负规则与报告叙事结构均由 Member C 与团队讨论后自主决定**，Agent 须先积极沟通对齐再落地细节。

**参考方向与资源规格**：
1. **自定义关卡锚点图（`assets/first_frames/`）**：
   - 制作 2–3 套 **严格 `16:9`（推荐 `832×464`，拒绝 `832×480` / `4:3`）** 种子图及配套 YAML Prompt 配置（详见 [`../../assets/first_frames/README.md`](../../assets/first_frames/README.md)）；
   - 优先推荐 Unity / UE / Blender 渲染（无畸变水平针孔 **`hFOV ≈ 90°` / `vFOV ≈ 58.3°–58.7°`、`roll=0°, pitch≈0°`**，正前方 2–3 m 净空且天空占比 `< 40%`；若导出同分辨率 `first_depth.npy`，在服务端开启 `--enable-metric-depth-anchor` 时可做绝对米制尺度标定），亦可使用满足上述水平透视规范的 AIGC 概念图；
   - 同步将使用工具与关键 Prompt 记入 `AI_Usage_Log.md`。
2. **闭环游戏玩法规范**：
   - 与线 A / 线 B 对齐目标、交互反馈、软碰撞惩罚、VLM/动态 Prompt 触发与胜负重置闭环（如需扩展 `game_state` 字段可随时向后兼容更新 `docs/protocol.md`）。
3. **SIGGRAPH 报告与 1.0× 实机演示**：
   - 搭建 4–6 页 LaTeX 报告骨架，提前纳入 `benchmarks/` 中真实测量数据与架构论证（详阅 `docs/report/README.md`）。

---

## 四、全链路合龙验收关卡

当以下 4 项全部勾选，即完成端到端可玩联调，转入 Profiling 消融、1.0× 录制与报告冲刺：

- [ ] **真实端到端双流通车**：本地 60 FPS 前端经 `wss://colab.diokong.com/v1/realtime_video/generate` 连上 Colab G4，实时驱动真实 `LingBot-World 2.0` 画面并渲染 `LingBot-Map 2.0` 3D 点云视口；
- [ ] **热重置验证**：按 `R` 键重置/切关耗时 `< 1 s`（已实测后端 `349.5 ms`）；
- [ ] **闭环玩法可完整游玩**：从开局探索/交互到胜/负结算与重启形成闭环；
- [ ] **真实 Profiling 与消融留痕**：所有性能与画质对比数据均来自真实运行记录并落盘 `benchmarks/`。
