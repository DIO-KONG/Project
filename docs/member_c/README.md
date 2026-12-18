# Member C — 个人工作区文档（请重命名目录为你的英文名/ID）

> 建议认领角色：**闭环游戏玩法、资产与技术报告**（项目文档仅规定高层方向与 `docs/protocol.md` v0.2 契约，**具体游戏题材、关卡设计、玩法规则与报告组织完全由负责人与团队讨论后自主决定**，Agent 须积极沟通确认）。

## 1. 本地环境记录（请填写后同步简要条目到根目录 `AGENTS.md`）
- **操作系统**：`TODO (Windows / macOS / Linux)`
- **资产/报告工具**：`TODO (Blender / LaTeX / OBS 录屏等)`
- **本地虚拟环境**：`./.venv`（Python 3.12）

## 2. 离线开发工作流（无需 Colab 凭据）
1. 阅读通用指南与架构边界：[`../guidance/00_INDEX.md`](../guidance/00_INDEX.md)、[`../guidance/05_ARCHITECTURE_DECISION_RECORD.md`](../guidance/05_ARCHITECTURE_DECISION_RECORD.md) 与 [`../guidance/03_TEAM_DEV_SETUP.md`](../guidance/03_TEAM_DEV_SETUP.md)。
2. 核对通信协议：[`../protocol.md`](../protocol.md)（v0.2，重点关注 `init`、`composite_input`、`game_state` 字段）。
3. 将自定义 **严格 `16:9`（推荐 `832×464`）** 种子图与初始 Prompt 放入 `assets/first_frames/`（详见 [`../../assets/first_frames/README.md`](../../assets/first_frames/README.md)，支持 Unity/UE/Blender 或规范透视 AIGC 图）。
4. 需要真实 Colab G4 验证种子图生成效果或联调时，微信联系 Wenhao。

### 首帧资产硬规范提醒（2026-12-14 更新）
- **严格 `16:9` 强校验**：传入 `832×480`、`4:3` 或 `1:1` 会被真机与 `mock_server.py` 直接以 `error(code="invalid_first_frame")` 拒绝；推荐 `832×464`（也允许 `1280×720` / `1920×1080`）。
- **推荐相机与场景构图**：无畸变针孔 **`hFOV ≈ 90°`（`16:9` 下 `vFOV ≈ 58.3°–58.7°`）**、水平平视 **`roll = 0°, pitch ≈ 0°`**、离地 `1.5–2.5 m`、正前方 `2–3 m` 净空、天空占比 `< 40%`。
- **可选真值深度**：若导出 `level_XX_depth.npy`（float32 单位米），需通知 Wenhao 在服务端启用 `--enable-metric-depth-anchor` 方可生效。

## 3. 个人开发与排障笔记
- （在此记录 Prompt 工程实验、关卡设计稿、答辩讲稿与报告素材清单）

### 2026-12-18 真机试玩协作建议（供讨论参考，暂不强行锁死）
- **体验级延迟掩盖设计**：G4 真机受世界模型因果块与跨洲 RTT 限制，存在约 `1.0–1.5 s` 的端到端操作延迟；建议结合重型机甲/泰坦题材设计**“驾驶舱操纵杆/指示灯即时先动，机身视野随后跟进”**的交互反馈，从玩法层面自然吸收模型延迟。
- **泰坦驾驶舱 3D 模型选型**：当前 `client/` 中的方块座舱仅为验证混合渲染管线的临时占位，建议协助物色或制作可用的泰坦/机甲驾驶舱 `.glb`/`.gltf` 模型（最好预留左右可动操纵杆与中控屏位置，便于后续把 FOV 点云做成嵌入式驾驶舱雷达图）。
