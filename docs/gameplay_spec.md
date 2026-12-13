# 《遗迹寻宝：异星探测器》玩法规格书（Gameplay Spec v1）

> 负责人：Member C（请替换为真实姓名）　|　状态：v1 草案（待团队评审）
> 关联：`docs/protocol.md`（通信契约）、`docs/guidance/01_PROJECT_WALKTHROUGH.md`（评分细则）

## 1. 一句话概述

玩家驾驶一艘**贴地悬浮探测器**，以第一人称在**异星遗迹**中限时探索；扫描并集齐 **3 个能量遗物**即胜利；**撞击障碍扣血**、**血量归零**或**倒计时归零**则失败。

## 2. 核心玩法闭环

| 环节 | 内容 |
|---|---|
| 目标 | 找到并扫描 3 个能量遗物（artifacts）|
| 交互 | WASD 移动 / 鼠标视角 / 按 F 发射雷达脉冲扫描 |
| 反馈 | 命中遗物 → 得分 + 提示；碰撞 → 扣血 + 镜头震动；集齐遗物 → 环境演变 |
| 胜负 | 集齐 3 遗物 = 胜；HP=0 或 超时 = 负 |
| 重置 | 按 R 一键重开本关 |

## 3. 玩家、载具与相机（SE(3) 约束）

- **载具**：贴地悬浮探测器，第一人称座舱视角（3D 前景由 B 用 Three.js 渲染）。
- **相机坐标系**：OpenCV 相机系（+X 右 / +Y 下 / +Z 前）→ WebGL（+X 右 / +Y 上 / -Z 前），基变换 `T_cv←gl = diag(1, -1, -1, 1)`。
- **防漂移限幅（模型训练分布约束）**：

  | 自由度 | 限制 |
  |---|---|
  | Yaw（偏航）| 无角度限制；角速度 ≤ 45°/s |
  | Pitch（俯仰）| clamp 到 **±35°**；到限位后该方向角速度置 0 |
  | Roll（侧倾）| 恒 0（禁止侧倾/翻滚）|
  | 高度 | 贴地悬浮，clamp 在 `[h_min, h_max]`（避免大幅垂直运动超出分布）|

- **物理**：弹簧阻尼平滑速度；位姿按 `T_c2w(t+1) = T_c2w(t) · exp(ξ·Δt)` 积分更新。

## 4. 资源与游戏状态（对齐 protocol.md `game_state`）

| 字段 | 含义 | 初始值 | 变化规则 |
|---|---|---|---|
| `status` | 状态机 | `playing` | 集齐→`won`；HP=0 / 超时→`lost` |
| `hp` | 血量 | 100 | 碰撞扣血 |
| `score` | 得分 | 0 | 每扫描 1 遗物 +400，探索加成 |
| `artifacts_found` | 已收集 | 0 | 扫描命中 +1 |
| `artifacts_total` | 目标总数 | 3 | 固定 |
| `time_remaining_s` | 剩余时间 | 180 | 每秒 −1，归零判负 |
| `active_event` | 当前事件文案 | "" | 阶段事件 / Director 写入 |
| `vlm_label` | VLM 判定标签 | "" | 扫描时由 VLM 写入 |
| `vlm_confidence` | VLM 置信度 | 0.0 | 同上 |

## 5. 技能（ability）

**雷达脉冲 `radar_pulse`**（按 F）：
1. 前端发 `composite_input`：`input_types=["prompt","camera_actions","ability"]`，`ability="radar_pulse"`。
2. 前端播放雷达波扩散特效（3D 前景 / GLSL）。
3. 服务端 VLM/CLIP 裁判判断当前帧中央是否出现目标遗物 → 写回 `vlm_label` + `vlm_confidence`。
4. 判定命中（`confidence ≥ 阈值`）→ `artifacts_found+1`、`score+`、触发 `active_event` 与阶段 Prompt。
- 冷却 3s。

## 6. 碰撞与伤害

- 数据源：`map_update` 的 `min_obstacle_dist_m` + `collision_warning`。
- 判定：`min_obstacle_dist_m < 1.2` 且非冷却期 → `hp -= 10`，冷却 1s，客户端镜头轻微反弹/震动。
- HP ≤ 0 → `status = lost`。

## 7. 胜利 / 失败 / 重置

- **胜利**：`artifacts_found == artifacts_total(3)` → `status = won`，展示结算画面。
- **失败**：`hp <= 0` 或 `time_remaining_s <= 0` → `status = lost`。
- **胜利后**：可选择「回到标题页」或「继续自由探索」（不再要求收集遗物）。
- **重置**：按 R → `reset` 消息 → 服务端 < 2s 切换/重启 rollout（不重启进程）。

## 8. 阶段事件（动态 Prompt / Director，加分项）

每收集 1 个遗物，服务端 Director 触发一条阶段 Prompt（`composite_input.prompt`），让环境产生可见变化：

1. 第 1 个遗物 → 「暮色沙暴来袭，石柱上的符文开始发光」
2. 第 2 个遗物 → 「前方符文之门裂开，射出金色光柱」

> 此条为加分项，可后置；不影响核心循环。

## 9. 关卡定义（level_01）

| 项 | 值 |
|---|---|
| 会话 | `level_01` |
| 尺寸 | `832x464` |
| 种子图 | `assets/first_frames/level_01_ruins.png` |
| 初始 Prompt / 目标 / 阶段 Prompt | 见 `assets/first_frames/level_01.yaml` |

## 10. 与 protocol.md 字段对照

| 玩法概念 | protocol 字段 / 消息 |
|---|---|
| 开局 | `init`（prompt, first_frame, size, fps …）|
| 移动/视角 | `event` · `camera_actions` / `se3_pose` |
| 技能 | `event` · `composite_input` · `ability` |
| 阶段演变 | `event` · `composite_input` · `prompt` |
| 血量/得分/胜负 | `game_state`（hp, score, status …）|
| 目标判定 | `game_state`（vlm_label, vlm_confidence）|
| 碰撞 | `map_update`（min_obstacle_dist_m, collision_warning）|
| 重置 | `reset` |

## 11. 风险与待定项

- [ ] 高度 clamp 具体范围 `[h_min, h_max]`（建议 0.2m–2.5m，待与 Wenhao 实测确认）。
- [ ] 碰撞扣血数值（10/次）与冷却（1s）需实测手感。
- [ ] VLM 命中阈值需标定。
- [ ] 「燃料条」作为额外压力条需扩展 protocol（当前用 `time_remaining_s` 实现倒计时，暂不加）。
- [ ] 阶段事件是否 v1 必做（建议 v1 先做 1 条验证流程）。
