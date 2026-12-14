# Wenhao 非阻塞开发与调优待办清单（TODO）

> 更新日期：2026-12-14  
> 适用范围：在不越权修改队友 B（`client/` 60 FPS CG 前端与渲染算法选型）和队友 C（最终游戏玩法设计、关卡美术首帧、玩法数值规则）的前提下，由 **Wenhao** 自主推进的后端工程加固、真机调优、消融实验与团队降阻事项。

---

## P0 — 优先推进（运维自愈 + 诊断工具链 + G4 真机复测与论文消融）

### 1. 补齐 Colab G4 一键冷启 & 运维自愈链路
- [x] **完善 [`scripts/colab/bootstrap_g4.sh`](../../scripts/colab/bootstrap_g4.sh)**：补齐 clone/pull `Robbyant/lingbot-map-v2`（至 `/content/lingbot-map-v2`）与本仓库 `csc4140-project` 及所需依赖的步骤，确保演示日或 VM 被回收后冷启可一键拉起 `lingbot + lingbot_map2` 双流服务。
- [x] **完善 [`scripts/colab/run_server.py`](../../scripts/colab/run_server.py)**：通过环境变量透传新加的 CLI 参数（`--use-raw-first-frame`、`--disable-intro-sweep`、`--enable-metric-depth-anchor`、`--no-pause-when-idle`、`--metrics-out`），便于使用 `colab exec` 零交互一键切换 A/B 实验配置。
- [x] **增加轻量 HTTP `/health` 探活端点（[`server/ws_server.py`](../../server/ws_server.py)）**：利用 `websockets.serve(..., process_request=...)` 在同端口返回 JSON 状态（`engine`、`recon_backend`、`warm`、`active_client`、`vram_used_gb`、`uptime_s`），方便本机/队友/TA 通过 `curl https://colab.diokong.com/health` 或浏览器 1 秒确认隧道与 GPU 就绪状态。

### 2. 升级自动化压测与诊断台（[`scripts/test_ws_client.py`](../../scripts/test_ws_client.py) 或新增诊断脚本）
- [x] 支持自定义 `--first-frame <img_path>`、`--first-depth <npy_path>` 与 `--prompt` 参数。
- [x] 支持**剧本化相机轨迹回放（Scenario Script）**，端到端回归近期重构的核心机制：
  - 开局 `1.0 s` 确定性纯平移扫掠与交接后静置（验证零基线退化防护）；
  - 低头看地（验证世界垂直躯干带防地板误报）；
  - 直走撞墙（验证 2 帧连续确认 + `near-clip` 贴墙 disambiguation）；
  - 仰望天空（验证开阔恢复至 `8.0`）；
  - 快速转头（验证 `45°/s` Rodrigues 钳制 + 3 级 `persistent` 门控）；
  - `dynamic_prompt` 与 `< 1 s` 热重置（`reset`）。
- [x] 支持一键诊断落盘：将收到的 RGB 流封装为 `.mp4`、将体素共识点云导出为 `.ply`、并导出逐帧/逐 `map_update` 时序 CSV/JSON（`collision_risk`、`nearest_obstacle_dist`、`d_ref`、`consensus_points`、`ack_event_id` 延迟）。

### 3. Colab G4 真机双流复测与论文第 5–6 章消融实验
> 现有 `benchmarks/*.json` 均早于「8 帧确定性扫掠 / 3 级 `persistent` / 世界垂直混合碰撞 / 独立 `map_q` / 空闲暂停 / `quality=88`」4 轮后端重构，需要重测并生成 [`docs/report/README.md`](../report/README.md) 所需的真实量化数据与图表。

- [x] **真机全链路回归测试**：验证 `wss://colab.diokong.com/v1/realtime_video/generate` 下的 TTFF、稳态 FPS、带宽、VRAM 峰值、热重置耗时与 `ack_event_id` 端到端闭环。
- [x] **A/B 消融 1 — 首帧锚定方式**：`--use-raw-first-frame` 开 vs 关（对比首帧与生成帧对齐度、`d_ref` 稳定性及点云边界贴合度）。
- [x] **A/B 消融 2 — 开局运动门控初始化**：默认 `1.0 s` 确定性纯平移扫掠 vs `--disable-intro-sweep` 开局原地静止（用真实 `.ply` 点云与尺度稳定性数据直接论证设计动机）。
- [x] **A/B 消融 3 — 编码格式与压缩质量**：WebP `quality`（75 / 88 / 95）与 JPEG 在编码耗时、带宽与画质上的实测折中。
- [ ] **参数精调**：结合真实 `.ply` 与 `collision_risk` 时序曲线，精调 [`server/recon_3d.py`](../../server/recon_3d.py) 中的几何与平滑阈值（`front_warn_dref`、`torso_height_half_dref`、`persist_min_trans` 等；待狭窄走廊关卡首帧就位后补充触发碰撞区实测）。
- [x] **数据与图表归档**：将原始 JSON/CSV 测量结果持久化至 [`benchmarks/`](../../benchmarks/README.md)（含时间戳与硬件元数据），并生成可供 SIGGRAPH 报告第 5–6 章直接使用的消融汇总表（[`g4_v2_ablation_report.md`](../../benchmarks/g4_v2_ablation_report.md)）。

---

## P1 — 团队提速器（不越权但彻底消除队友联调摩擦）

### 4. 为 [`scripts/mock_server.py`](../../scripts/mock_server.py) 增加 `--replay <recording.msgpack>` 真机回放模式
- [x] 在 G4 上录制 1 段 30–60 秒的**真实双流 MessagePack 数据包**（含真实 LingBot-World `832×464` WebP 帧与真实 `LingBot-Map 2.0` 点云/碰撞遥测）。
- [x] 让 `scripts/mock_server.py --replay` 支持零 Colab CU 成本离线循环回放，使队友 B 在本地即可对着真实画质与真实点云调优前景着色、空间锐化与 3D 雷达 HUD（同时作为本地 E2E 回归基准）。

### 5. 准备 1–2 组带真值米制深度 `.npy` 的工程测试首帧包
- [ ] 在不替代队友 C 最终游戏关卡美术的前提下，制作 1–2 组严格符合 [`assets/first_frames/README.md`](../../assets/first_frames/README.md)（`16:9`、`hFOV ≈ 90°`、水平机位 `roll=0°, pitch≈0°`）的工程测试图 + 对应真值 `first_depth_m.npy`（作为后端测试夹具）：
  - 实测验证 `--enable-metric-depth-anchor` 米制尺度锚定链路；
  - 为队友 C 提供一份可直接参照的相机参数与资产格式样板。

---

## P2 — 余力加分项（完成 P0/P1 后按需推进）

- [ ] **6. 本地极简后端调试查看器**：编写一个独立的轻量 Python / 单页调试查看器（**不放入 `client/`**，避免与队友 B 的前端仓库冲突），方便 Wenhao 自己键鼠直连 G4 实飞 2 分钟，肉眼检查 1.0s 开局扫掠体感、HUD 碰撞风险与点云几何轮廓。
- [ ] **7. 可选云端侧车 `server/vlm_judge.py` 算力摸底**：仅测试轻量开源 VLM/CLIP（如 SigLIP / Qwen2.5-VL-3B）在 G4 余量显存下异步推理单次的延迟与 VRAM 占用，产出一份能力边界参考给队友 C，**不提前锁死玩法逻辑**。

---

## 当前明确不做（防越权 / 防返工）
- **不要直接替代队友 B** 编写 `client/` 下的 Three.js / GLSL 核心渲染管线与视效代码（避免 PR 冲突且遵守分工边界）。
- **不要替代队友 C** 擅自锁定最终关卡题材、游戏美术首帧或玩法数值规则（一切保持在 [`docs/protocol.md`](../protocol.md) v0.2 契约内）。

---

## 本次 G4 会话推荐执行顺序
1. **本地改动工具链（零 CU）**：先完成 `bootstrap_g4.sh`、`run_server.py`、`ws_server.py (/health)` 与 `test_ws_client.py` 剧本化/落盘改造，并跑通本地 `pytest`。
2. **G4 拉代码启动**：开启 G4 后同步最新 `main`，启动 `run_server.py` 与 `start_tunnel.py`，用 `/health` 验证双流与隧道在线。
3. **集中压测与录包**：一次性跑完剧本压测、3 组 A/B 消融实验，并录制 1 份真机 `.msgpack` 回放包（顺手做 `mock_server.py --replay`）。
4. **看图调参**：本地导出检查 `.ply` 点云与 `collision_risk` 曲线，按实测效果微调 `server/recon_3d.py` 阈值后回归验证。
5. **收尾归档**：整理原始基准结果进 `benchmarks/`、生成图表，不需要用卡时及时 `colab stop -s csc4140-g4`。
