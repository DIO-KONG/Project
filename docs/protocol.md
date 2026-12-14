# 前后端通信协议契约（WebSocket + MessagePack）

> **状态**：**v0.2（2026-12-14 对齐加固版 `server/ws_server.py` 冻结版）**  
> **传输层**：WebSocket 二进制帧（同端口提供 HTTP `GET /health` / `/healthz` JSON 探活接口）
> - **本地 Mock / 离线开发**：`ws://127.0.0.1:30000/v1/realtime_video/generate`（运行 `./.venv/bin/python scripts/mock_server.py`，或使用 `--replay <recording.msgpack>` 回放真实录包）
> - **云端真机联调（Colab G4 + Cloudflare Named Tunnel）**：`wss://colab.diokong.com/v1/realtime_video/generate`（由 Wenhao 启动 `scripts/colab/run_server.py` 与 `scripts/colab/start_tunnel.py`，探活地址 `https://colab.diokong.com/health`）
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
  "first_frame": "<bytes: optional JPEG/PNG/WebP image, strict 16:9 (832x464 recommended)>",
  "first_depth_m": "<bytes: optional float32 HxW metric depth map (.npy or raw LE 464x832 float32) when --enable-metric-depth-anchor is enabled>",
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
- `first_frame` **严格 `16:9` 硬校验**：服务端与本地 `mock_server.py` 均强制校验 `first_frame` 宽高比必须精确映射到 `832×464`（允许 `832×464`、`1280×720`、`1920×1080` 等标准 `16:9` 分辨率，**拒绝 `832×480`、`4:3`、`1:1` 等非 `16:9` 图像**，校验失败会直接返回 `{"type": "error", "code": "invalid_first_frame", ...}` 且不触发 Inductor 重编译）。推荐无畸变水平针孔相机参数：**`hFOV ≈ 90°`（`16:9` 下 `vFOV ≈ 58.3°–58.7°`）、`roll = 0°`、`pitch ≈ 0°`**。
- **开局 `1.0 s` 确定性校准微运镜**：每次 `init` 与 `reset`（**不含**会话中的 `composite_input(prompt=...)` 动态切换）后的前 **`1.0 s`**（对应 `4` 个运动 latent：`chunk 0` 的 latent `1..3` 与 `chunk 1` 的 latent `0`），服务端会忽略玩家输入并执行确定性纯平移校准运镜（侧移主导 `ΔX=+0.35, ΔY=0, ΔZ=+0.15`，零旋转），以保证 `LingBot-Map 2.0` 的 8 帧前缀获得稳定视差。`1.0 s` 结束后清空期间累积的鼠标增量并零顿挫交还玩家控制（服务端可通过 `--disable-intro-sweep` 关闭，前端可按需在前 `1.0 s` 显示如 `"Calibrating 3D Radar..."` 提示）。
- `output_compression`：推荐/服务端默认 **`88`**（在保持 WebP `method=0` 低编码耗时 `~5–6 ms` 与合理带宽的前提下减少压缩块失真，利于前端空间超分/着色处理）。
- `first_depth_m`（可选，向后兼容）：支持 `.npy` 二维 float32 数组或小端原始 `H×W` float32 字节流（`H=464, W=832`，单位米）；**仅当服务端启动时开启 `--enable-metric-depth-anchor` 才会消费**，用于外部绝对米制尺度标定。若开启该开关后传入非法格式，服务端将返回 `{"type": "error", "code": "invalid_first_depth", ...}`。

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
   - **服务端限幅与容错**：`se3_pose` 在服务端会强制执行有限值（NaN/Inf）校验、$SO(3)$ SVD 正交归一化及 Rodrigues 角速度限幅（**`≤ 45°/s`**，即每 latent ≤ `11.25°`）；畸形或含 `NaN` 的事件将被安全忽略，不会断开 WebSocket 连接。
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

   - `composite_input(prompt=...)` 动态修改环境 Prompt 时，服务端以末帧画面热锚定切换并**保持当前相机位姿连续性，不会重新触发开局 1.0 s 校准微运镜**。

4. **重置请求（`reset`）**：
   ```json
   {"type": "reset", "event_id": 45, "reason": "user_key_r"}
   ```
   - 触发常驻引擎热重置（实测 `< 0.7 s`，无需重新触发 80 s 编译），同时硬清空 `LingBot-Map 2.0` 体素图与因果流状态，并重新执行开局 `1.0 s` 校准微运镜。

---

## 2. 服务端 → 客户端（Server → Client）

### 2.1 初始化确认（`ready`）

```json
{
  "type": "ready",
  "engine": "lingbot-world-v2-realtime | dry | mock | replay",
  "recon_backend": "lingbot_map2 | dry | mock | recorded | none",
  "source_engine": "lingbot-world-v2-realtime",
  "width": 832,
  "height": 464,
  "fps": 16,
  "chunk_frames": 16,
  "warm": true,
  "server_ts_ms": 1733900000500
}
```
- `source_engine`：仅在 `mock_server.py --replay` 离线真机回放模式下可选返回，用于标识原录包引擎来源。

### 2.1b 请求校验错误（`error`）

```json
{
  "type": "error",
  "code": "invalid_first_frame | invalid_first_depth",
  "message": "first_frame must have a 16:9 aspect ratio resolving to 832x464, got 832x480 ...",
  "server_ts_ms": 1733900000500
}
```

- 当 `init` 中的 `first_frame` 非 16:9 / 损坏，或开启 `--enable-metric-depth-anchor` 时 `first_depth_m` 畸形，服务端发送本消息并**不返回 `ready`**、**不主动断开 WebSocket 连接**。前端应显式处理 `type == "error"`（弹窗提示并允许重发合法 `init`），切勿只等 `ready` 导致界面卡死。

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

- `pose_c2w`：逐 latent 精确绑定（每 chunk 内 `4` 个 latent 各自对应生成该段视频时实际消耗的 OpenCV `c2w` 矩阵），避免滞后读取最新控制状态。
- `ack_event_id`（可选整数，向后兼容）：服务端消费到该 chunk 时的最新客户端 `event_id`（与每 chunk 位姿同步快照绑定），便于前端做延迟掩盖（如 Homography 残差旋转计算）与端到端延迟统计。

### 2.3 3D 几何感知与碰撞更新（`map_update`）

由旁路 `StreamingRecon3D`（`LingBot-Map 2.0`）通过**独立非抢占高优发送队列**（`maxsize=1` 仅新 `map_update` 覆盖旧 `map_update`，绝不会被高帧率 `frame` 视频突发流挤丢）异步推送（约 `1–2 Hz`，绝不阻塞视频帧推流）。**本消息定义的 OpenCV 坐标系是全系统唯一自洽的显式 3D 世界系**：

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
- `points_xyz`：`list[list[float]]`（`N × 3`，采用“相机周围 `2.5 × d_ref` 局部半径内优先占至多 50% 预算 + 远景全局均匀下采样”，总点数 `N ≤ 2000`），经过 `depth_conf ≥ 1.5` 与真实跨帧体素命中投票（`view_hits ≥ 2`，同帧多像素落入同一体素最多记 `+1` 票）过滤后的世界系 3D 共识点云（默认按 `1 / d_ref` 归一化尺度；若开启 `--enable-metric-depth-anchor` 并提供首帧真值深度则为真实米）。
- `points_rgb`：`list[list[int]]`（`N × 3`，`0–255`），对应点云颜色。
- `pose_map_c2w`：`4 × 4` float 列表，`LingBot-Map 2.0` 从生成画面反推的**视觉一致相机位姿**（`pose_map_c2w[:3, 3]` 与 `points_xyz` 严格同步乘以相同输出尺度 `output_scale`，旋转矩阵 $R \in SO(3)$ 不变，确保点云与相机位置 100% 同尺度对齐，避免使用带 Action-Geometry Slip 的指令位姿 `pose_c2w` 导致点云错位）。
- `nearest_obstacle_dist`：在世界系垂直躯干带（`|Y_w - t_y| ≤ 0.18 × d_ref`，天然免疫低头看地面误报）内，综合前方安全锥与 360° 机身周向包络的最近障碍距离（默认 `d_ref` 归一化单位；开阔无遮挡时回升至 `8.0`）。
- `collision_risk`：`0.0 ~ 1.0` 连续碰撞风险分数（内置双通道融合：活跃共识体素碰撞 + 2 帧防抖近距贴墙通道以区分真贴墙与开阔天空，并经服务端 Attack-Release EMA 时序平滑，`attack=0.65, release=0.30`；前端仍建议做软警告/护盾扣血而非硬锁死卡墙）。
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
