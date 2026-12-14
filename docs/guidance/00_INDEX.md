# CSC4140 期末项目启动总览与 10 天冲刺路线图

> **项目名称**：基于 `LingBot-World 2.0 (1.3B)` 的实时交互式生成游戏（Computer Graphics Final Project）  
> **团队规模**：3 人小组  
> **可用周期**：10 天（压缩映射官方 4 周里程碑）  
> **硬件与算力资产**：
> - **云端主力**：Google One Ultra → Colab CLI 调度 **G4 (`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM, `sm_120`, 48C/176G RAM)**，约 1000 CU（实测 `12.35 CU/hr` → 约 80 小时 G4 算力）
> - **云端持久化**：Google Drive `/MyDrive/Colab/CSC4140/`（存放模型权重、预编译轮子、Inductor 编译缓存）
> - **本地开发机**：Debian 13 (Trixie), `RTX 4070 Laptop (8 GB VRAM)`, 31 GB RAM, 687 GB 空闲 NVMe, `~/miniconda3`（工作区局部 `.venv`）
> - **辅助服务器**：远程 `RTX 5080 (16 GB VRAM, sm_120)` 服务器

---

## 一、文档目录导航

### 通用指导（`docs/guidance/` — 全员与 Agent 共享）

| 文档 | 内容定位 | 阅读优先级 |
| :--- | :--- | :---: |
| [`00_INDEX.md`](./00_INDEX.md) | 本文件：全局架构结论、3 人分工与 10 天冲刺日程 | 必读 |
| [`01_PROJECT_WALKTHROUGH.md`](./01_PROJECT_WALKTHROUGH.md) | `Project.pdf` 逐节深度精读、评分细则拆解、选题与架构建议 | 必读 |
| [`02_AGENTS_MD_GUIDANCE.md`](./02_AGENTS_MD_GUIDANCE.md) | 通用 `AGENTS.md` 规范、多成员 Agent 身份隔离与 AI Harness 协作指南 | 必读 |
| [`03_TEAM_DEV_SETUP.md`](./03_TEAM_DEV_SETUP.md) | 全员通用本地开发环境搭建、Mock Server 离线联调与 Git 协作规范 | 实操 |
| [`04_PHASE1_DEVELOPMENT_GUIDE.md`](./04_PHASE1_DEVELOPMENT_GUIDE.md) | **Phase 1–3 开发实施指导**：三线并行任务方向与验收标准（截至 2026-12-14 已同步后端工程加固进展） | 实操 |
| [`05_ARCHITECTURE_DECISION_RECORD.md`](./05_ARCHITECTURE_DECISION_RECORD.md) | **架构方向与技术边界备忘录（ADR）**：实测物理边界、避坑反模式与开放设计空间说明 | 必读 |

### 协议与成员专属目录（`docs/`）

| 路径 | 内容定位 |
| :--- | :--- |
| [`../protocol.md`](../protocol.md) | 前后端 WebSocket + MessagePack 通信协议契约（**v0.2 冻结版**，已对齐真机 `ws_server.py`） |
| [`../wenhao/`](../wenhao/README.md) | **Wenhao 专属**：Colab CLI、Google Drive 权重仓、G4/5080 环境与 Phase 0 可及性试验 |
| [`../member_b/`](../member_b/README.md) | **Member B 专属**：60 FPS CG 前端与 Shader 笔记（请重命名为个人名称） |
| [`../member_c/`](../member_c/README.md) | **Member C 专属**：闭环玩法、资产与技术报告笔记（请重命名为个人名称） |
| [`../report/`](../report/README.md) | SIGGRAPH 风格 4–6 页技术报告工作区 |

---

## 二、三大核心战略判断（TL;DR）

1. **最优部署路线 = Pathway A + Pathway B 融合（Hybrid）**
   - 官方推荐的 Pathway A（`kaarelkaarelson/lingbot-world-v2-realtime`）在 RTX 5090 (`sm_120`) 上达到 **16.1 FPS (0.98 s/chunk)**，比 SGLang（6.45 FPS）和原版代码（6.0 FPS）快 **2.5×~2.7×**。
   - Colab G4 是 **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB VRAM)**，不仅与 RTX 5090 同为 `sm_120` 架构（**可直接复用预编译的 `sageattention 2.2.0` + `flash_attn` 轮子**），而且显存高达 96 GB（RTX 5090 的 3 倍）。
   - **最佳工程实践（已于 2026-12-13 真机打通）**：在 Colab G4 上常驻运行 `lingbot-world-v2-realtime`（`832×464`）+ 同卡 `LingBot-Map 2.0`，外部封装轻量 WebSocket/MessagePack 服务端（`server/ws_server.py`），通过 **Cloudflare Named Tunnel（`scripts/colab/start_tunnel.py` → `wss://colab.diokong.com/v1/realtime_video/generate`）** 实测 **`18.36–20.29 FPS`、`6.17–6.77 Mbps`**（原 `colab ssh -L` 受中继限速仅 `0.38 Mbps`，仅作调试备份），本地浏览器运行 **60 FPS WebGL2 + Three.js 混合 CG 前端**。
2. **最强差异化与 Bonus (+10%) 切入点 = 你的机器人 VLM 导航与 3D 重建经验**
   - Rubric 明确给出了 **+10% Bonus**：`(b) coupling LingBot-Map for 3D collision-aware navigation`。
   - Colab G4 拥有 **96 GB VRAM**：同卡并发运行 `LingBot-World 2.0 (1.3B)` + **`LingBot-Map 2.0`（~96.8 ms/帧，+10.47 GB VRAM）** 实测依然稳住 `18.36–19.04 FPS`；`LingBot-Map 2.0` 输出的 `map_update` 成为全系统**唯一自洽的显式 3D 世界系**，驱动 3D 雷达/几何视口、探索率与容错软碰撞预警。
3. **10 天冲刺的生命线 = 严格控算力与清晰的工程边界**
   - **千万不要用 G4 下模型权重**：Colab 默认 CPU 仅消耗 `0.08 CU/hr`，G4 实测消耗 `12.35 CU/hr`（相差 **150+ 倍**）。下载权重到 Google Drive 一律用 CPU VM 完成。
   - **务必精准下载 14B 共享组件**：`1.3b-causal-fast` 只含 DiT，需共享 `14b-causal-fast` 中的 VAE/T5/Tokenizer（共 7 个文件）。切勿全量拉取 `14b-causal-fast`（否则多下 28+ GB 废权重）。
   - **只定架构方向与契约，不限制成员创造力**：详阅 [`05_ARCHITECTURE_DECISION_RECORD.md`](./05_ARCHITECTURE_DECISION_RECORD.md)——前端具体 CG 算法选型（前景形式、空间清晰化/延迟掩盖、光色耦合方式）与具体游戏玩法均由各负责人结合讨论自主决定。

---

## 三、3 人小组分工建议

| 角色 | 建议负责人 | 核心职责模块 | 主要算力环境 |
| :--- | :--- | :--- | :--- |
| **A：世界模型后端与 3D 几何引擎** | 你（熟悉 VGGT/DA3、点云、Colab CLI） | 1. Colab G4 部署 `lingbot-world-v2-realtime` + WebSocket 流式服务<br>2. 显式 $SE(3)$ 相机运动学接口与防漂移控制<br>3. 耦合 `LingBot-Map`（或深度点云模块）输出实时点云/碰撞距离/3D 雷达数据<br>4. 推理延迟/VRAM Profiling 与消融实验 | Colab G4 + Google Drive + (可选 5080 辅助) |
| **B：60 FPS CG 前端与 Shader 合成器** | 队友 1（WebGL2 + Three.js + Vite + TS） | 1. 异步生产者-消费者环形缓冲（Ring Buffer）与 60 Hz 帧调度（神经背景按原生 16–20 FPS 更新，不做 4× 强行插帧）<br>2. 相机空间 3D 前景光栅化与自定义光照 Shader（方向参考：机甲座舱/手持仪器 + 实时光色耦合，具体选型由负责人自主决定）<br>3. 客户端背景增强与延迟掩盖（方向参考：Homography 扭曲、轻量 GLSL 空间清晰化/超分等，具体算法自主选型）<br>4. 独立 3D 点云几何视口（消费 `map_update`）+ 强制实时性能 HUD | 本地笔记本（含 `mock_server.py` 离线开发） |
| **C：闭环游戏玩法、资产与技术报告** | 队友 2（擅长游戏逻辑、VLM/LLM、Blender/概念图、LaTeX） | 1. 游戏关卡设计、`first_frame` 锚点图（Blender/生成式资产）与动态事件 Prompt 导演<br>2. 闭环状态机（血量/目标/碰撞惩罚/VLM 或 CLIP 异常与宝藏判定/关卡重置 `R`）<br>3. 音效/UI 打磨、2~3 分钟 1.0× 原速实机录制<br>4. SIGGRAPH 风格 4~6 页报告撰稿 + `AI_Usage_Log.md` 汇总 | 本地笔记本 + API / VLM 服务 |

> **关键解耦设计**：Day 2 末立即敲定 **WebSocket 协议契约（JSON/MessagePack Schema）**，同时提供一个**本地 Mock 推流服务器**（回放预录的 16 FPS 帧 + 模拟延迟 + 模拟点云）。这样队友 B 和 C 在不开 Colab G4 的情况下，全天候可在自己笔记本上 60 FPS 开发联调，大幅节省 CU 预算！

---

## 四、10 天压缩冲刺日程表（映射官方 4 周要求）

| 天数 | 阶段 | 核心目标与产出 | 对应官方 Milestone |
| :---: | :--- | :--- | :--- |
| **Day 1** | **Phase 0：环境与可及性验证** | 1. 团队确定游戏主题与分工，建 Git 仓库与 `AGENTS.md`<br>2. 本地 Debian 13 `.venv` + `google-colab-cli` 认证就绪<br>3. CPU VM 下载 ~15 GB 权重至 `MyDrive/Colab/CSC4140/weights/`<br>4. G4 跑通 `lingbot bench` + 120s 无头稳定性测试，记录 Baseline | Week 1 |
| **Day 2** | **Phase 1：最小闭环与协议冻结** | 1. 封装 G4 端 WebSocket 推流服务（包装 `LiveSource` + `pose_provider`）<br>2. 打通 `colab ssh --proxy-mode` 本地端口转发<br>3. 冻结前后端协议 + 交付本地 Mock Server，三线正式并行 | Week 1~2 |
| **Day 3** | **Phase 2：相机运动学与异步渲染** | 1. 客户端 $SE(3)$ 刚体相机物理（弹簧阻尼/冲刺 FOV/受击抖动）<br>2. 异步双缓冲/Ring Buffer + 实时性能 HUD（FPS/延迟/缓冲深度）<br>3. 首批自定义 `first_frame` 关卡图与 Prompt 实测 | Week 2 |
| **Day 4** | **Phase 3A：核心 CG 技术集成** | 1. 相机空间 3D 前景光栅化 + 自定义光照/背景增强 GLSL Shader（具体 CG 算法由线 B 与用户讨论选定）<br>2. 接入异步背景画布、延迟掩盖与空间清晰化模块 | Week 3 |
| **Day 5** | **Phase 3B：3D 感知与 Bonus 引擎** | 1. 后端确定性 1s 微运镜、3 级 `persistent` 门控与混合碰撞已落地，进入 G4 实测调优<br>2. 前端接入 `map_update` 渲染独立 3D 点云雷达视口 + 容错软碰撞告警 | Week 3 + Bonus |
| **Day 6** | **Phase 3C：闭环游戏玩法合龙** | 1. 接入 VLM/CLIP 裁判或 LLM Director 动态 Prompt 干预（`composite_input`）<br>2. 完成胜负条件、计分/HP、碰撞扣血、多关卡切换与 `R` 键重置 | Week 3 |
| **Day 7** | **Phase 4：全链路联调与稳定性压测** | 1. 全系统联调，验证连续游玩 **≥3 分钟不 OOM、不卡死、可控漂移**<br>2. 调优参数（压缩质量、chunk 缓存、旋转限速防漂移） | Week 3~4 |
| **Day 8** | **Phase 5：Profiling 消融与视频录制** | 1. 运行系统消融实验（分辨率/步数/插帧/KV 窗口/是否开 3D 重建），收集**真实测量表格数据**<br>2. 录制 2~3 分钟 **1.0× 原速无剪辑** 完整游玩视频（含实时 HUD） | Week 4 |
| **Day 9** | **Phase 6：报告撰稿与代码清扫** | 1. 完成 4~6 页 SIGGRAPH 风格 PDF 技术报告（架构图、数学推导、Profiling 表格、失败案例分析）<br>2. 完善 `README.md`、一键脚本与 `AI_Usage_Log.md` | Week 4 |
| **Day 10** | **Phase 7：答辩演练与提交冻结** | 1. 全员过一遍答辩必考推导（$SE(3)$、投影/Warping、GLSL Shader、异步缓冲架构）<br>2. 清理大文件检查仓库可复现性，预留 Buffer 应对突发问题，打包提交 | Final Submission |

---

## 五、立即可执行的下一步行动

1. 全员通读 [`01_PROJECT_WALKTHROUGH.md`](./01_PROJECT_WALKTHROUGH.md) 与 [`../protocol.md`](../protocol.md)，今天内拍板游戏核心玩法、前端技术栈与成员分工。
2. 两位队友各自克隆仓库，按 [`03_TEAM_DEV_SETUP.md`](./03_TEAM_DEV_SETUP.md) 搭建本地 `.venv`，将 `docs/member_b/`、`docs/member_c/` 重命名为自己的名字，并在根目录 `AGENTS.md` 补充简洁的个人条目。
3. Wenhao 按 [`../wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md`](../wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md) 执行 Phase 0 可及性试验（先用 CPU VM 下权重到 Drive，再上 G4 跑第一次 Baseline 并记录到 `benchmarks/phase0_accessibility_report.md`）。
