# Colab G4 v2 双流实测与三组 A/B 消融实验报告（2026-12-14）

> **学术诚信声明**：本报告所有数字均严格取自 2026-12-14 在 Google Colab G4 真机上通过 `wss://colab.diokong.com/v1/realtime_video/generate` 实测导出的 [`benchmarks/*.json`](./README.md) 与 `*_map.csv` / `*_frames.csv` 原始日志，绝无估算或外推。

## 1. 实验硬件与软件基线
- **云端推理节点**：Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, `96 GB VRAM`, `sm_120`)
- **共卡模型**：`robbyant/lingbot-world-v2-1.3b-causal-fast`（`832×464 @ 16 FPS`，`frame_num=1201`，TorchInductor + SageAttention）+ `robbyant/lingbot-map-v2-base-streaming`（`512×288`，`scale_frames=8`，BF16 + FlashInfer）
- **传输链路**：Cloudflare Named Tunnel（`scripts/colab/start_tunnel.py` → `wss://colab.diokong.com/v1/realtime_video/generate`）
- **评测客户端**：`scripts/test_ws_client.py`（本地 Debian 13 客户端）
- **本地已验证修复（提交 `a8dd654`、`724b1bd`、`a661391`）**：
  1. `StreamingRecon3D` 启动期后台 FlashInfer 预热（`1.26 s` 完成，`recon_warm: true`），消除首个玩家会话连接时的 `~18.7 s` 冷编译停顿；
  2. `WorldEngine` 唤醒后重置 `_last_chunk_gen_id` 计时基准，消除 `pause_when_idle` 后的首块虚假延迟毛刺；
  3. **因果零尾部 VAE 编码快速路径（`install_causal_zero_tail_vae_fastpath`）**：针对上游 `Wan2_1_VAE.encode([img, zeros(F-1)])` 在 `dynamic_prompt` 或自定义首帧更换时重复编码千帧零填充尾部的 `~38–81 s` 阻塞，实测在 G4 `bf16` 下于 `prefix_iters=20`（`T=1197 -> prefix=81`，21 次迭代）将编码耗时压缩至 **`2669.1 ms`**（`mean_diff=1.20e-04`，`max_diff=2.13e-03`，达到 `bf16` ULP 量级精度，无回退）。

---

## 2. 默认配置与全景剧本（`full_suite`）端到端表现

| 运行配置 | 数据文件 | 总帧数 | 有效 FPS | TTFF (ms) | Chunk p50 (ms) | Encode p50 (ms) | 平均帧大小 (KB) | 带宽 (Mbps) | 峰值 VRAM (GB) | `map_update` 次数 | Recon p50 (ms) | 最终共识点 / 体素 | `d_ref` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`default` 基线（WebP q88 + 热重置）** | `g4_v2_default_e2e.json` | 160 | **18.13** | 1825.31 | 785.66 | 9.48 | 83.61 | 11.84 | 22.84 | 2 | 2053.03 | 3287 / 6777 | 0.2793 |
| **`full_suite` 全景剧本（含动态 Prompt + 热重置）** | `g4_v2_full_suite.json` | 192 | **11.40** | 1839.97 | 830.71 | 9.68 | 91.92 | 8.18 | 21.05 | 4 | 1422.06 | 2683 / 5818 | 0.2133 |

> **说明**：
> - `default` 基线包含 1 次热重置（`reset_latency_ms = 1739.70 ms`），稳态帧间隔 `p50 = 24.69 ms`（`p95 = 264.68 ms`）；
> - `full_suite` 在 192 帧内同时触发了 7 个脚本阶段，并在第 136 帧刚切换 `dynamic_prompt` 后立即于第 152 帧触发 `hot_reset`，整体 `effective_fps` 包含重锚与双切换窗口（`ack_latency_p50_ms = 1601.37 ms`，`reset_latency_ms = 7420.18 ms`），`d_ref` 与体素图随视角持续稳定积累（`map_update` 4 次，`explored_ratio = 1.0`）。

### `full_suite` 逐 `map_update` 阶段遥测（`g4_v2_full_suite_map.csv`）

| 序号 | 相对时间 (s) | 所属阶段 | `chunk_id` | 共识点 | 总 体 素 | 探索率 | 最近障碍距离 | 碰撞风险 | `recon_ms` | 相机平移 `(X, Y, Z)` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 5.4373 | `walk_forward_wall` | 8 | 2127 | 4022 | 1.0 | 1.135 | 0.0 | 2696.72 | `(0.0485, 0.0062, 0.0213)` |
| 2 | 6.8736 | `pitch_up_sky` | 11 | 2323 | 4348 | 1.0 | 1.118 | 0.0 | 1443.93 | `(0.0447, 0.0059, 0.0222)` |
| 3 | 7.9189 | `fast_spin_yaw` | 12 | 2649 | 4761 | 1.0 | 1.057 | 0.0 | 1111.17 | `(0.0373, 0.0101, 0.0789)` |
| 4 | 9.6080 | `hot_reset` | 13 | 2683 | 5818 | 1.0 | 0.954 | 0.0 | 1400.18 | `(0.0384, 0.0099, 0.1805)` |

---

## 3. 三组 A/B 消融实验结果

### 消融组 1：前缀首帧来源（`use_raw_first_frame=False` vs `True`，`full_suite` 192 帧）

| 组别 | 有效 FPS | TTFF (ms) | Chunk p50 (ms) | 峰值 VRAM (GB) | `map_update` 次数 | Recon p50 (ms) | `d_ref` | 最终共识点 | 总 体 素 | 最近障碍距离 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Control (`False`：使用合成第 0 帧)** | 11.40 | 1839.97 | 830.71 | 21.05 | 4 | 1422.06 | 0.2133 | 2683 | 5818 | 0.954 |
| **Treatment (`True`：使用原始 `first_frame`)** | 11.44 | 1908.70 | 831.50 | 21.15 | 4 | 1419.48 | 0.2056 | **3044 (+13.46%)** | **6174 (+6.12%)** | 0.935 |

- **结论**：在耗时（`Recon p50 ≈ 1420 ms`）与显存（`+0.10 GB`）几乎完全持平的前提下，`USE_RAW_FIRST_FRAME=1` 将最终多视角共识点提升了 **+13.46%**（`3044` vs `2683`）、总体素数提升了 **+6.12%**（`6174` vs `5818`），未压缩原图首帧为 `LingBot-Map 2.0` 提供了更清晰的 Frame 0 几何锚点。

### 消融组 2：开局 `1.0 s` 确定性微运镜（`enable_intro_sweep=True` vs `False`，`idle` 96 帧，全静置玩家）

| 组别 | 有效 FPS | TTFF (ms) | 峰值 VRAM (GB) | `d_ref` | 共识点 | 总 体 素 | 探索率 | 最近障碍距离 | 视觉相机平移 `(X, Y, Z)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Control (`True`：开启 1.0 s 校准扫掠)** | **20.28** | 1757.56 | 21.16 | **0.1995** | **2450 (3.70×)** | **4031 (3.31×)** | **1.000** | **1.171** | `(0.0720, 0.0075, 0.0457)` |
| **Treatment (`False`：关闭，玩家开局静止)** | 19.76 | 1728.42 | 21.05 | **0.1143 (-42.7%)** | **663** | **1217** | **0.596** | **8.000 (障碍丢失)** | `(0.0066, -0.0007, 0.0096)` |

- **结论（强量化支撑）**：当玩家开局完全静置时，关闭 `intro_sweep` 会导致视觉相机基线趋近于零（平移仅 `(0.0066, -0.0007, 0.0096)`）：
  - 尺度参考 `d_ref` 发生 **42.7% 尺度塌缩**（`0.1995 -> 0.1143`）；
  - 多视角体素共识点骤降 **72.9%**（`2450 -> 663`），探索率跌至 `0.596`；
  - 最近障碍距离直接回升到开阔默认值 **`8.0`（失去障碍物感知）**。  
  开局 `1.0 s` 确定性微运镜直接带来 **3.70× 共识点** 与稳定尺度的近距障碍物感知。

### 消融组 3：推流编码格式与质量权衡（`default` 96 帧，`832×464`）

| 编码参数 | 有效 FPS | TTFF (ms) | Encode p50 (ms) | 平均帧大小 (KB) | 推流带宽 (Mbps) | 峰值 VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WebP `q=75`** | 20.26 | 1673.91 | 7.05 | 52.84 | 8.36 | 21.08 |
| **WebP `q=88`（默认）** | **20.38** | 1760.19 | 10.09 | 93.10 | 14.82 | 21.17 |
| **WebP `q=95`** | 19.38 | 1742.60 | 14.14 | 131.68 | 19.94 | 21.17 |
| **JPEG `q=88`** | 19.13 | 1642.09 | **1.74** | 71.35 | 10.66 | 21.17 |

- **结论**：WebP `q=88` 达到全场最高稳态帧率（`20.38 FPS`），而升到 `q=95` 后编码耗时增加 `+40.1%`（`14.14 ms`）、带宽暴涨至 `19.94 Mbps` 且 FPS 反而小幅回落至 `19.38 FPS`；JPEG `q=88` 拥有极低 CPU 编码开销（`1.74 ms`）与 `10.66 Mbps` 带宽，适合弱 CPU 或带宽受限隧道场景。

---

## 4. 真实边界观察与后续调优建议
1. **碰撞阈值实测边界**：在默认开阔遗迹图（`examples/03/image.jpg`）下，`full_suite` 漫游过程测得 `nearest_obstacle_dist ∈ [0.920, 1.135]`（均高于默认警戒阈值 `front_warn_dref=0.32`），因此本次实测中 `collision_risk` 全程保持 `0.0`（未出现地板误报）。后续待队友 C 确定狭窄室内/走廊关卡首帧后，应再跑 1 轮贴墙与低头看地实测，确认 `front_warn_dref=0.32` / `front_crit_dref=0.14` 与 `torso_height_half_dref=0.18` 的贴墙灵敏度。
2. **Colab 持久内核环境变量陷阱**：`colab exec --env KEY=VAL` 会在远端持久 Jupyter 内核进程中写入 `os.environ`，后续若恢复默认配置必须显式传递 `USE_RAW_FIRST_FRAME=0` 与 `DISABLE_INTRO_SWEEP=0`。
3. **本地离线高保真回放包**：已分别于 `recordings/g4_v2_default/recording.msgpack`（14 MB，160 帧 + 2 `map_update`）与 `recordings/g4_v2_full_suite/recording.msgpack`（192 帧 + 4 `map_update`）落盘，可直接配合 `./.venv/bin/python scripts/mock_server.py --replay ...` 零算力成本联调前端。
