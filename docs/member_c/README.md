# Member C — 个人工作区文档（请重命名目录为你的英文名/ID）

> 建议认领角色：**闭环游戏玩法、资产与技术报告**（项目文档仅规定高层方向与 `docs/protocol.md` v0.2 契约，**具体游戏题材、关卡设计、玩法规则与报告组织完全由负责人与团队讨论后自主决定**，Agent 须积极沟通确认）。

## 1. 本地环境记录（请填写后同步简要条目到根目录 `AGENTS.md`）
- **操作系统**：`TODO (Windows / macOS / Linux)`
- **资产/报告工具**：`TODO (Blender / LaTeX / OBS 录屏等)`
- **本地虚拟环境**：`./.venv`（Python 3.12）

## 2. 离线开发工作流（无需 Colab 凭据）
1. 阅读通用指南与架构边界：[`../guidance/00_INDEX.md`](../guidance/00_INDEX.md)、[`../guidance/05_ARCHITECTURE_DECISION_RECORD.md`](../guidance/05_ARCHITECTURE_DECISION_RECORD.md) 与 [`../guidance/03_TEAM_DEV_SETUP.md`](../guidance/03_TEAM_DEV_SETUP.md)。
2. 核对通信协议：[`../protocol.md`](../protocol.md)（v0.2，重点关注 `init`、`composite_input`、`game_state` 字段）。
3. 将自定义 **`832×464`** 种子图与初始 Prompt 放入 `assets/first_frames/`（详见 `assets/first_frames/README.md`，支持 Unity/UE/Blender 或规整透视 AIGC 图）。
4. 需要真实 Colab G4 验证种子图生成效果或联调时，微信联系 Wenhao。

## 3. 个人开发与排障笔记
- （在此记录 Prompt 工程实验、关卡设计稿、答辩讲稿与报告素材清单）
