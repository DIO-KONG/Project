# 前后端通信协议契约（WebSocket + MessagePack）

> **状态**：**v0.2（2026-12-13 正式对齐真机 `server/ws_server.py` 冻结版）**  
> **传输层**：WebSocket 二进制帧
> - **本地 Mock / 离线开发**：`ws://127.0.0.1:30000/v1/realtime_video/generate`（运行 `./.venv/bin/python scripts/mock_server.py`）
> - **云端真机联调（Colab G4 + Cloudflare Named Tunnel）**：`wss://colab.diokong.com/v1/realtime_video/generate`（由 Wenhao 启动 `scripts/colab/run_server.py` 与 `scripts/colab/start_tunnel.py`）
>
> **序列化**：MessagePack（Python 侧 `msgspec.msgpack`；前端 TS/JS 侧 `@msgpack/msgpack`）  
> **设计边界**：本文件是前后端之间**唯一的强契约接口**；具体游戏题材、玩法数值、前景 3D 形式与前端 CG 算法选型均不由本协议写死，由对应负责人与团队协商自主决定。任何扩展字段须保持向后兼容。

---

## 1. 客户端 → 服务端（Client → Server）

### 1.1 会话初始化 / 关卡切换（`init`）

```json
{
  "type": "init",
  "session_id": "level_01",
  "prompt": "Ancient floating stone ruins above glowing clouds, crisp directional lighting.",
  "first_frame": "<bytes: optional JPEG/PNG/WebP image, 832x464>",
  "first_depth_m": "<bytes: optional float32 HxW metric depth map in meters from Unity/UE/Blender>",
  "size": "832x464",
  "fps": 16,
  "num_frames": 16,
  "num_inference_steps": 4,
  "guidance_scale": 1.0,
  "realtime_output_format": "webp",
  "output_compression": 88,
  "enable_3d_map": true
}
```

- `size`：真实潜空间对齐分辨率为 **`832x464`**（宽高比 `1.7931`）；前端应始终以服务端 `ready` 返回的 `width`/`height` 为准。
- `output_compression`：推荐 `85–88`（在保持 WebP `method=0` 低编码耗时 `~5–6 ms` 与合理带宽的前提下减少压缩块失真，利于前端空间超分/着色处理）。
- `first_depth_m`（可选，向后兼容）：若从 Unity/UE/Blender 采集首帧并附带真实米制深度图，服务端 `LingBot-Map 2.0` 可在外部进行绝对米制尺度标定。

### 1.2 实时输入事件（`event`）

支持三种 `kind`：

1. **按键状态模式（`camera_actions`，兼容上游）**：
   ```json
   {
     "type": "event",
     "kind": "camera_actions",
     "event_id": 42,
     "payload": {
       "mode": "state",
       "transitions": [
         {"actions": ["W", "SHIFT"], "client_ts_ms": 1733900000123}
       ],
       "mouse_dx": 0.0,
       "mouse_dy": 0.0
     }
   }
   ```

2. **显式 $SE(3)$ 位姿模式（`se3_pose`）**：
   - `poses_c2w`：未来 1 个 chunk 的 4 个 camera-to-world 变换矩阵（每 4 帧 1 个），格式为 `4 × 4 × 4` float 列表；
   - `intrinsics`：归一化针孔内参 `[fx, fy, cx, cy]`；
   - **输入坐标系约定**：**右手 OpenCV 相机系（+X 右，+Y 下，+Z 前）**。若前端使用 OpenGL/Three.js 右手系（+X 右，+Y 上，-Z 前）计算控制指令，须通过基变换 $B = \text{diag}(1, -1, -1, 1)$ 做 $T_{\text{cv}} = B T_{\text{gl}} B^{-1}$ 转换输入指令方向（注意：此变换仅用于统一控制指令轴向，并不代表前端与神经背景共享同一 3D 世界系）。
   ```json
   {
     "type": "event",
     "kind": "se3_pose",
     "event_id": 43,
     "payload": {
       "poses_c2w": ["<4x4x4 float list>"],
       "intrinsics": [0.85, 1.47, 0.5, 0.5],
       "client_ts_ms": 1733900000250
     }
   }
   ```

3. **复合动态事件（`composite_input`，动态 Prompt / 主动技能 / 关卡演变）**：
   ```json
   {
     "type": "event",
     "kind": "composite_input",
     "event_id": 44,
     "payload": {
       "input_types": ["prompt", "camera_actions", "ability"],
       "prompt": "Sudden crimson lightning storm awakens glowing runes across the ruins.",
       "camera_actions": [["W"], ["W"], ["W"], ["W"]],
       "ability": "radar_pulse"
     }
   }
   ```

4. **重置请求（`reset`）**：
   ```json
   {"type": "reset", "event_id": 45, "reason": "user_key_r"}
   ```
   - 触发常驻引擎热重置（实测 `< 0.7 s`，无需重新触发 80 s 编译），同时硬清空 `LingBot-Map 2.0` 体素图与因果流状态。

---

## 2. 服务端 → 客户端（Server → Client）

### 2.1 初始化确认（`ready`）

```json
{
  "type": "ready",
  "engine": "lingbot-world-v2-realtime | dry | mock",
  "recon_backend": "lingbot_map2 | dry | mock | none",
  "width": 832,
  "height": 464,
  "fps": 16,
  "chunk_frames": 16,
  "warm": true,
  "server_ts_ms": 1733900000500
}
```

### 2.2 实时视频帧消息（`frame`）

每解码产出 1 帧即流式推送（原生 `16–20 FPS`，配合 `LINGBOT_DECODE_FIRST=1` 降低首帧延迟）：

```json
{
  "type": "frame",
  "chunk_id": 12,
  "frame_idx_in_chunk": 0,
  "frame_id": 192,
  "format": "webp",
  "image_bytes": "<bytes: compressed WebP/JPEG>",
  "pose_c2w": ["<4x4 float list, commanded OpenCV pose>"],
  "ack_event_id": 43,
  "telemetry": {
    "chunk_gen_ms": 791.06,
    "encode_ms": 6.24,
    "server_ts_ms": 1733900001480,
    "vram_used_gb": 23.06
  }
}
```

- `ack_event_id`（可选整数，向后兼容）：服务端消费到该 chunk 时的最新客户端 `event_id`，便于前端做延迟掩盖（如 Homography 残差旋转计算）与端到端延迟统计。

### 2.3 3D 几何感知与碰撞更新（`map_update`）

由旁路 `StreamingRecon3D`（`LingBot-Map 2.0`）异步推送（约 `1–2 Hz`，绝不阻塞视频帧推流）。**本消息定义的 OpenCV 坐标系是全系统唯一自洽的显式 3D 世界系**：

```json
{
  "type": "map_update",
  "chunk_id": 12,
  "points_xyz": [[0.12, -0.04, 1.85], [0.18, -0.05, 1.91]],
  "points_rgb": [[180, 165, 140], [172, 160, 138]],
  "pose_map_c2w": [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.5],
    [0.0, 0.0, 0.0, 1.0]
  ],
  "explored_ratio": 0.42,
  "nearest_obstacle_dist": 0.24,
  "collision_risk": 0.44,
  "d_ref": 1.0531,
  "total_voxels": 3232,
  "consensus_points": 894,
  "recon_ms": 96.81,
  "server_ts_ms": 1733900001510
}
```

字段说明：
- `points_xyz`：`list[list[float]]`（`N × 3`，下采样 `N ≤ 2000`），经过 `depth_conf ≥ 1.5` 与多视角体素命中投票（`hits ≥ 2`）过滤后的世界系 3D 共识点云（默认按 `d_ref` 归一化尺度；若经首帧真值深度标定则为真实米）。
- `points_rgb`：`list[list[int]]`（`N × 3`，`0–255`），对应点云颜色。
- `pose_map_c2w`：`4 × 4` float 列表，`LingBot-Map 2.0` 从生成画面反推的**视觉一致相机位姿**（避免使用带 Action-Geometry Slip 的指令位姿 `pose_c2w` 导致点云错位）。
- `nearest_obstacle_dist`：相机前方安全锥内最近第 5 百分位障碍距离（`d_ref` 归一化单位）。
- `collision_risk`：`0.0 ~ 1.0` 连续碰撞风险分数（前端建议结合多帧平滑做软警告/护盾扣血，不建议直接做硬锁死卡墙）。
- `explored_ratio`：`0.0 ~ 1.0` 基于 2D 鸟瞰体素投影覆盖率计算的探索进度。
- `d_ref`、`total_voxels`、`consensus_points`、`recon_ms`：尺度参考与 3D 重建实时性能遥测。

### 2.4 闭环游戏状态更新（`game_state`，可选/可由前端或服务端扩展）

```json
{
  "type": "game_state",
  "status": "playing | won | lost",
  "hp": 85,
  "score": 1200,
  "artifacts_found": 2,
  "artifacts_total": 3,
  "time_remaining_s": 142.5,
  "active_event": "Signal detected! Environmental shift...",
  "vlm_label": "glowing_crystal",
  "vlm_confidence": 0.89
}
```

- 具体玩法字段与胜负判定规则由团队（尤其 Member C 与 Member B）协商细化，可按需通过向后兼容的可选字段扩展。

---

## 3. 版本变更约定
- 任何新增字段须采用**向后兼容的可选字段**；
- 协议变更必须同步更新 `scripts/mock_server.py` 并运行 `./.venv/bin/pytest` 校验。
