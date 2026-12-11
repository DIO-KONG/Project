# 前后端通信协议契约（WebSocket + MessagePack）

> **状态**：v0.1 草案（建议 Day 2 冻结）  
> **传输层**：WebSocket 二进制帧（`ws://127.0.0.1:30000/v1/realtime_video/generate`）  
> **序列化**：MessagePack（Python 侧 `msgspec.msgpack`；前端 TS/JS 侧 `@msgpack/msgpack`）  
> **设计原则**：向下兼容 `Project.pdf` 中 SGLang Diffusion 的 `init` / `event` (`camera_actions`, `composite_input`) 消息结构，同时扩展显式 $SE(3)$ 位姿、3D 雷达点云/碰撞与闭环游戏状态字段。

---

## 1. 客户端 → 服务端（Client → Server）

### 1.1 会话初始化 / 关卡重置（`init`）

```json
{
  "type": "init",
  "session_id": "level_01",
  "prompt": "Ancient floating stone ruins above glowing clouds, crisp directional lighting.",
  "first_frame": "<bytes: JPEG/PNG/WebP image, 832x464 (or 832x480)>",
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
       ]
     }
   }
   ```

2. **显式 $SE(3)$ 位姿模式（`se3_pose`，推荐 CG 核心模式）**：
   - `poses_c2w`：未来 1 个 chunk 的 4 个 camera-to-world 变换矩阵（每 4 帧 1 个），展开或嵌套为 `4 × 4 × 4` float32；
   - `intrinsics`：归一化针孔内参 `[fx, fy, cx, cy]`；
   - 坐标系约定：**右手 OpenCV 相机系（+X 右，+Y 下，+Z 前）**（实现时若与前端 WebGL +Y 上/-Z 前转换，统一在 `client/camera_se3` 显式乘基变换矩阵并写明推导）。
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

3. **复合动态事件（`composite_input`，动态 Prompt / 扫描技能 / 关卡干预）**：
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

---

## 2. 服务端 → 客户端（Server → Client）

### 2.1 初始化确认（`ready`）

```json
{
  "type": "ready",
  "engine": "lingbot-world-v2-realtime | mock",
  "width": 832,
  "height": 464,
  "fps": 16,
  "chunk_frames": 16,
  "server_ts_ms": 1733900000500
}
```

### 2.2 实时视频帧消息（`frame`）

每解码产出 1 帧即流式推送（配合 `LINGBOT_DECODE_FIRST=1` 降低首帧延迟）：

```json
{
  "type": "frame",
  "chunk_id": 12,
  "frame_idx_in_chunk": 0,
  "frame_id": 192,
  "format": "webp",
  "image_bytes": "<bytes: compressed WebP/JPEG>",
  "pose_c2w": ["<4x4 float list>"],
  "telemetry": {
    "chunk_gen_ms": 960.5,
    "encode_ms": 4.2,
    "server_ts_ms": 1733900001480,
    "vram_used_gb": 27.4
  }
}
```

### 2.3 3D 几何感知与碰撞更新（`map_update`，每 chunk 或每关键帧推送一次）

```json
{
  "type": "map_update",
  "chunk_id": 12,
  "min_obstacle_dist_m": 1.35,
  "collision_warning": true,
  "explored_ratio": 0.42,
  "points_xyz_f32": "<bytes: N*3 float32 packed, downsampled <= 4096 pts>",
  "points_rgb_u8": "<bytes: N*3 uint8 packed>",
  "server_ts_ms": 1733900001510
}
```

### 2.4 闭环游戏状态更新（`game_state`）

```json
{
  "type": "game_state",
  "status": "playing | won | lost",
  "hp": 85,
  "score": 1200,
  "artifacts_found": 2,
  "artifacts_total": 3,
  "time_remaining_s": 142.5,
  "active_event": "Artifact #2 scanned! Storm approaching...",
  "vlm_label": "glowing_crystal",
  "vlm_confidence": 0.89
}
```

---

## 3. 版本变更约定
- 任何新增字段须采用**向后兼容的可选字段**；
- 协议变更必须同步更新 `scripts/mock_server.py` 并运行 `./.venv/bin/pytest` 校验。
