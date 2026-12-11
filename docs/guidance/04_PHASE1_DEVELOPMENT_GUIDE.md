# Phase 1–2 开发实施指导（最小实时闭环与三线并行）

> **前置状态**：Phase 0 已于 2026-12-11 **全面通过（GO）**（详见 [`../../benchmarks/phase0_accessibility_report.md`](../../benchmarks/phase0_accessibility_report.md)）：
> - Colab G4 (`RTX PRO 6000 Blackwell`, `sm_120`) 实测 **`19.18 FPS`（`p50 = 834.0 ms/chunk`, `p99 = 839.9 ms`）**，超出 16 FPS 实时线 **`+19.4%`**；
> - 120 秒连续交互压测 **154 chunks / 7 rollouts / 2332 frames，`underruns=0, dropped_chunks=0, lost=0`，零 OOM**；
> - 实测 G4 费率 **`12.35 CU/hr`**，当前剩余 **`993.36 CU`**（约 **80.4 小时 G4**）；
> - 单端口 SSH 隧道已实测通畅（单 VM 限 1 并发 SSH，服务须经 `colab exec` 启动）。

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

## 二、开写代码前 15 分钟团队对齐清单（3 人一起拍板）

建议今天立刻拉 15 分钟短会定下 3 件事，锁定后三天内不反复修改：

1. **前端渲染技术栈（二选一，强烈推荐选项 A）**：
   - **选项 A（推荐）：WebGL2 + Three.js + Vite + TypeScript（`client/`）**
     - 优势：三位同学无论 Windows/macOS/Debian 13 浏览器即开即玩、零驱动坑；原生 60 FPS WebGL2 + GLSL `ShaderMaterial`；Three.js 内置 3D 前景模型/粒子/点云 `Points`（天然适合 3D 雷达小地图！）；OBS 录屏极稳。
     - 唯一注意：浏览器直连 `ws://127.0.0.1:30000/v1/realtime_video/generate`，需确保 `ws_server.py` 接受浏览器 WebSocket 二进制帧（`websockets` 原生支持，无需额外 CORS）。
   - **选项 B：Python ModernGL + Pygame-CE**
     - 优势：纯 Python，与 `scripts/mock_server.py` 共用数据结构。
     - 劣势：队友若用 macOS/Windows，OpenGL 上下文与高 DPI/录屏适配成本更高。
2. **游戏核心主题与闭环规则**：
   - 推荐直接采用 [`01_PROJECT_WALKTHROUGH.md`](./01_PROJECT_WALKTHROUGH.md) 中的 **《Aether Recon / 神经异星勘探》**（3D 探索覆盖率 + 扫描 3 处遗物 + 点云碰撞扣血/护盾 + 动态 Prompt 天气演变 + 胜负/重置），也可按团队兴趣微调题材（如“赛博峡谷探测器”、“遗迹魔法勘探”），只要保留**相同的数据闭环接口**。
3. **冻结 `docs/protocol.md` v0.1**：
   - 确认消息类型：`init` / `event`（`camera_actions`, `se3_pose`, `composite_input`）/ `reset` ↔ `ready` / `frame` / `map_update` / `game_state`。

---

## 三、Phase 1–2 三线并行开发任务书（Day 2 – Day 3）

### 线 A：云端实时推流引擎（负责人：Wenhao，目录：`server/`）

**目标**：将 `lingbot-world-v2-realtime` 封装为常驻 WebSocket + MessagePack 服务端，打通 **G4 → SSH 隧道 → 本地客户端** 真实推流闭环。

1. **`server/world_engine.py`**（核心封装）：
   - 启动时加载一次 `build_pipe(ckpt_dir, assets_dir, preset="fast")` 并执行一次短预热（进入稳态编译图），记录真实 `torch.cuda.max_memory_allocated()`。
   - 实现线程安全的 **`StreamingControl`**（兼容 `lingbot.play.control` 接口，为 `pipe.pose_provider` 每 chunk 动态提供 4 个 $SE(3)$ 矩阵）：
     - 支持 `camera_actions`（按键积分）与 `se3_pose`（直接接收前端刚体物理计算出的 4 个 `4×4` 矩阵）双模式；
     - 支持 `reset()` 触发 `RolloutReset`（切换 `first_frame` 或重启当前关卡，不重启进程）；
     - 预留 `update_prompt(text)` 接口（在 G4 96 GB 显存下常驻 T5，重新编码文本条件后于下一 chunk 无缝生效，用于 Phase 3 动态事件导演）。
   - 消费 `LiveSource.frames()` 产出的 `Frame(chunk, idx, t_ready, chunk_gen_start, rgb)`，在后台编码线程池压缩为 WebP（`quality=85~90`，`~3–5 ms/帧`）送入异步推送队列。
2. **`server/ws_server.py`**（网络推流层）：
   - 监听 `127.0.0.1:30000`（路径 `/v1/realtime_video/generate`），严格实现 [`../protocol.md`](../protocol.md)。
   - 在 `frame.telemetry` 中上报真实 `chunk_gen_ms`、`encode_ms`、`server_ts_ms`、`vram_used_gb`。
   - **背压保护**：单客户端发送队列设上限（如 `maxsize=32`），若网络瞬间拥塞丢弃最旧未发帧，绝不阻塞 GPU 生成线程。
   - **状态隔离**：仅允许单活跃玩家会话（新连接接管旧会话并重置 rollout，防止多连接把单卡打爆）。
3. **云端启动脚本（`scripts/colab/run_server.py`）**：
   - 通过 `colab exec -s csc4140-g4 -f scripts/colab/run_server.py` 在 G4 后台拉起 `server/ws_server.py`（**占 0 个 SSH 槽位**），随后本地运行 `./scripts/tunnel_g4.sh csc4140-g4 30000` 建立转发。

**线 A 验收标准（DoD）**：
- [ ] G4 常驻启动后，用本地 Python 压测客户端连过 `tunnel_g4.sh` 连续接收 ≥300 帧真实 `832×464` WebP 流；
- [ ] 实测稳态推流有效帧率 **≥16 FPS**，记录真实峰值 VRAM 与隧道 P95 RTT 回填到 `benchmarks/phase0_accessibility_report.md`；
- [ ] 发送 `reset` 消息可在 **< 2 s** 内切换/重启关卡，无需重新触发 80s 编译。

---

### 线 B：60 FPS 异步 CG 前端与相机运动学（负责人：Member B，目录：`client/`）

**目标**：基于 `scripts/mock_server.py`（**0 CU 消耗，随时离线开发**）完成 60 FPS 前端骨架、异步缓冲、$SE(3)$ 相机与实时性能 HUD。

1. **脚手架初始化**：
   - 若选 Three.js：`npm create vite@latest client -- --template vanilla-ts`，安装 `three @types/three @msgpack/msgpack`。
   - 启动本地 `./.venv/bin/python scripts/mock_server.py --port 30000 --fps 16` 作为开发后端。
2. **异步环形缓冲与帧节拍器（`client/src/ring_buffer.ts`）**：
   - WebSocket `onmessage` 解码 MessagePack，将 WebP `Blob` 异步转 `ImageBitmap`（不阻塞主线程），写入有界环形队列（容量 32–48 帧，满则 Drop-oldest 并统计 `dropped_frames`）。
   - `requestAnimationFrame`（60 Hz）按目标播放速率（16 Hz，队列偏深时轻微加速至 1.05×–1.15× 追平延迟）从缓冲取帧更新 WebGL 纹理，**渲染主循环永不因网络停顿而卡死**。
3. **显式 $SE(3)$ 刚体相机物理（`client/src/camera_se3.ts`）**：
   - 维护世界系位置 $p \in \mathbb{R}^3$、线速度 $v$、偏航/俯仰角 $(\psi, \theta)$ 与角速度，采用弹簧阻尼模型平滑响应 WASD/Shift/QE/鼠标拖拽。
   - **防漂移限幅**：限制最大偏航角速度 $\le 45^\circ/\text{s}$、俯仰范围 $[-35^\circ, +35^\circ]$，避免超出 LingBot-World 2.0 训练分布导致画面崩坏。
   - 显式写出 OpenCV 相机系（+X 右/+Y 下/+Z 前）与 WebGL 相机系（+X 右/+Y 上/-Z 前）转换矩阵 $T_{\text{cv}\leftarrow\text{gl}} = \text{diag}(1, -1, -1, 1)$ 的推导注释。
   - 每 250 ms（或按 chunk 节拍）外推未来 4 个位姿矩阵通过 `se3_pose`（同时可切换 `camera_actions` 模式方便对比消融）发送给后端。
4. **实时性能 Debug HUD（`client/src/hud/`）**：
   - 屏幕左上角常驻半透明面板（最终 1.0× 演示视频强制要求可见）：
     - `Render FPS`（60 Hz）与 `Neural Stream FPS`（16–19 Hz）
     - `Chunk Gen (ms)`、`Net RTT (ms)`、`Buffer Depth`、`Dropped / Underruns`
     - `Key / Input Overlay`（实时高亮按下的 W/A/S/D/Shift/Mouse/Space/R）

**线 B 验收标准（DoD）**：
- [ ] 连接 `scripts/mock_server.py` 稳定 60 FPS 渲染，WASD/鼠标操控画面平滑响应；
- [ ] 故意拔掉或暂停 Mock Server 3 秒，UI 仍维持 60 FPS（HUD 正常刷新、不冻屏），恢复后自动续播；
- [ ] Phase 1 联调时，将 WebSocket 地址保持 `ws://127.0.0.1:30000/v1/realtime_video/generate` 即可零改动无缝切换到 Wenhao 的真实 Colab G4 后端！

---

### 线 C：关卡种子资产、玩法状态机与报告骨架（负责人：Member C，目录：`assets/`, `docs/report/`）

**目标**：产出高质量关卡 `first_frame`、定义闭环规则并准备早期报告资产，避免后期赶工。

1. **自定义关卡锚点图（`assets/first_frames/`）**：
   - 使用 Blender 搭建简易白模/渲染或文生图工具制作 **3 套风格鲜明的 `832×464` 种子图**（例如：`level_01_ruins.jpg` 浮空遗迹、`level_02_canyon.jpg` 异星峡谷、`level_03_cyber.jpg` 赛博地下通道），配套 `level_XX.yaml`（含初始 Prompt、3 个待发现目标描述、2 条阶段演变 Prompt）。
   - 注意画面构图：**前方留出清晰可通行路径**（避免贴墙死胡同），光照方向明确、纹理细节丰富，世界模型推理一致性会显著更好。
   - 同步把生成工具和关键 Prompt 记入 `AI_Usage_Log.md`。
2. **闭环游戏状态机设计（`docs/gameplay_spec.md`）**：
   - 明确定义：初始 HP（如 100）、时间限制（如 180 s）、碰撞扣血规则（距离 `< 1.2 m` 持续扣血 + 冷却时间）、扫描技能（按 `F`/`Space` 触发雷达波 + 请求 VLM/CLIP 判定画面中是否存在目标遗物）、通关条件（找齐 3 处遗物或探索率 ≥ 60%）、失败条件（HP=0 或超时）与 `R` 键一键重置流程。
3. **SIGGRAPH 报告骨架（`docs/report/`）**：
   - 选好 LaTeX 模板（如 `acmart` SIGGRAPH 2-column），提前放入 Phase 0 实测 Baseline 表格数据（来自 `benchmarks/phase0_accessibility_report.md`）。

**线 C 验收标准（DoD）**：
- [ ] 至少 2 套 `832×464` `first_frame` + YAML 配置入库，并交由 Wenhao 在 G4 上实测生成 10 秒视频确认无画面崩坏；
- [ ] `docs/gameplay_spec.md` 完成团队评审，字段完全对齐 `docs/protocol.md` 中的 `game_state`。

---

## 四、Phase 1 里程碑验收关卡（Day 2 末 / Day 3 上午）

当且仅当以下 4 项全部勾选，即宣告 **Phase 1 完成**，无缝转入 **Phase 2–3（Homography 延迟掩盖 + 3D 前景/Shader + `LingBot-Map` 实时 3D 雷达与碰撞 + VLM 闭环）**：

- [ ] **真实端到端首帧通车**：本地 60 FPS 前端经 `./scripts/tunnel_g4.sh` 连上 Colab G4 `server/ws_server.py`，玩家键盘/鼠标实时驱动真实 `LingBot-World 2.0 (1.3B)` 世界画面；
- [ ] **热重置验证**：按 `R` 键切换或重启关卡耗时 `< 2 s`（无需重跑 80s 编译）；
- [ ] **补齐 Phase 0/1 实测表**：真实 `vram_used_gb`、端到端隧道 `RTT p50/p95`、有效接收 FPS 写入 `benchmarks/phase0_accessibility_report.md`；
- [ ] **全员可独立开发**：`scripts/mock_server.py` 与真实 `server/ws_server.py` 协议 100% 一致，队友 B/C 无需依赖 Colab G4 即可继续冲刺 Shader 与玩法。
