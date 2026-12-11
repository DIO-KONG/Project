# Phase 0 计算资源部署可及性实测记录表

> 对应实验手册：[`../docs/wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md`](../docs/wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md)  
> 原始日志来源：`logs/raw/env_test/`（`usage.log`、`abstract/compile&bechmark.log`、`abstract/stresstest.log`、`full/`）  
> **数据原则**：以下所有数值均直接摘自真实运行日志，未测项目明确标注 `Pending`，严禁估算。

---

## 一、核心指标总表（2026-12-11 实测）

| 指标项 | 实测结果 | 来源 / 备注 |
| :--- | :--- | :--- |
| **Colab 初始 CU 余额** | **`1000.00 CU`**（Phase 0 G4 测试前 `999.99 CU`） | `colab usage` / `logs/raw/env_test/usage.log` |
| **Colab G4 分配体验** | **几乎秒开**（`csc4140-g4`, `sm_120`, 预编译轮子直接通过） | `FP8 rowwise 420/420` + `SageAttention 2.2` 无报错 |
| **G4 实测 CU 消耗速率** | **`12.35 CU/hr`**（实测高于早期社区估算 10.05 CU/hr） | `logs/raw/env_test/usage.log` |
| **模型权重加载耗时（热启动）** | **`3.9 s`**（`pipeline built in 3.9 s`，含 VAE + 1.3B DiT + FP8 转换） | `abstract/stresstest.log` |
| **首次冷编译 TTFF（含 `torch.compile`）** | **`250,536 ms`（~4.18 min）**（总 wall-clock 279 s） | `abstract/compile&bechmark.log` (`--bench_e2e`, cold) |
| **热启动至首帧播放耗时（含 6 chunk 预热）** | **`80.0 s`**（`warm-up done at chunk 6`, 首块后 20.7 s 完成预热） | `abstract/stresstest.log`（已加载 `.inductor_cache`） |
| **`lingbot bench --bench_e2e` 稳态 FPS** | **`19.18 FPS`（`7.41 MPPS`）** | `preset=fast`, `832×464`, `1 GPU`, `t5_cpu=False` |
| **`lingbot bench` 稳态 Chunk 耗时分布** | **`p50 = 834.0 ms` / `p95 = 839.1 ms` / `p99 = 839.9 ms`** | 5 个稳态 chunk，抖动仅 `5.9 ms` |
| **120s 连续交互压测总吞吐** | **`154 chunks` / `7 rollouts` / `2332 frames`（`120.0 s`）** | `SDL_VIDEODRIVER=dummy lingbot play --headless-seconds 120` |
| **120s 压测实测播放帧率** | **`19.1 FPS`（`s_per_chunk_median = 0.839 s`）** | 超出 16 FPS 实时线 **`+19.4%`** |
| **120s 压测稳定性指标** | **`underruns = 0`, `dropped_chunks = 0`, `throttled = 0`, `lost = 0`** | 48/48 输入按键零丢失，**无 OOM、无崩溃** |
| **交互响应延迟（`key -> pixel`）** | **`onset p50 = 1437 ms` / `visible p50 = 1537 ms`**（`n = 48`） | `abstract/stresstest.log` |
| **Phase 0 总消耗 CU & 剩余余额** | **消耗 `6.63 CU`**（`999.99 → 993.36 CU`，剩余约 **80.4 小时 G4**） | `logs/raw/env_test/usage.log` |
| **单端口 SSH 隧道 TCP 连通性** | **PASS**（`localhost:30000 <-> Colab 127.0.0.1:30000` 实测收发通过） | 2026-12-11 实测；单 VM 限 1 并发 SSH 连接（HTTP 429） |

---

## 二、待补齐的可选 Profiling 项（可在 Phase 1 服务端首次联调时顺手采集，不阻塞开发）

| 指标项 | 当前状态 | 计划采集时机 |
| :--- | :--- | :--- |
| **稳态峰值 VRAM & 剩余显存（`nvidia-smi` / `max_memory_allocated`）** | `Pending` | Phase 1 启 `ws_server.py` 时顺手在代码中打点 `torch.cuda.max_memory_allocated()` |
| **Drive → `/content` 同步 15 GB 耗时** | `Pending` | 下次 `bootstrap_g4.sh` 时记录 `real` 时间 |
| **SSH 隧道 16 FPS WebP 端到端 RTT / P95 抖动** | `Pending` | 直接在 Phase 1 真实 `ws_server.py` ↔ 本地客户端联调时采集（省一次合成压测 CU） |
| **远程 RTX 5080 主机名 / Ping 延迟** | `Pending` | 0 CU，随时本地 `ssh` 补测 |

---

## 三、对比参考（直接可用于最终技术报告 Baseline 表格）

| 引擎 / 硬件配置 | s / chunk | 稳态 FPS | 相对原版代码加速比 | 数据来源 |
| :--- | :---: | :---: | :---: | :--- |
| Original Paper Code (`1× RTX 5090`) | `2.68 s` | `6.0 FPS` | `1.00×` | `Project.pdf` / upstream |
| SGLang Diffusion (`1× RTX 5090`) | `2.48 s` | `6.45 FPS` | `1.08×` | `Project.pdf` / upstream |
| NVIDIA FlashDreams (`1× RTX 5090`) | `1.85 s` | `8.65 FPS` | `1.44×` | `Project.pdf` / upstream |
| `lingbot-world-v2-realtime` (`1× RTX 5090`) | `0.98 s` | `16.1 FPS` | `2.68×` | upstream benchmark |
| **本项目实测：`lingbot-world-v2-realtime` (`1× Colab G4 RTX PRO 6000`)** | **`0.834 s`** (`p50`) | **`19.18 FPS`** | **`3.20×`** | **本团队 Phase 0 实测** |

---

## 四、Phase 0 Go / No-Go 评估结论

**结论：强力 GO — 立即进入 Phase 1（最小闭环与协议冻结）与三线并行开发！**

1. **实时性冗余充足**：实测 **19.18 FPS（0.834 s/chunk）**，比 16 FPS 实时线快 **+19.4%**，且 `p99 - p50` 抖动仅 **5.9 ms**。这意味着在每 1.0 秒实时预算内，除世界模型生成（0.834 s）外，还留出 **~166 ms/chunk 的纯空闲算力窗口**，足以支撑 WebP 编码（~4 ms/帧）以及旁路 `LingBot-Map` 关键帧 3D 重建而不掉出 16 FPS！
2. **稳定性已提前满足 Rubric 30% 硬门槛**：单次连续跑完 7 轮 rollout、154 chunks、2332 帧（120 秒），`underruns=0`、`dropped_chunks=0`、`lost=0`、无 OOM。
3. **关键延迟洞察（直接指导 Phase 1–2 CG 设计）**：实测 `key -> pixel` 端到端延迟 **`p50 = 1437 ms`（visible `1537 ms`）**。这在论文和答辩中是最有说服力的动机——**证明为什么客户端必须实现 2D Homography 鼠标转头即时延迟掩盖 + 60 FPS 前景光栅化合成**，从而把玩家主观操作响应从 `1.5 s` 压到 `< 16.7 ms`（1 帧内）！
4. **成本完全可控**：剩余 `993.36 CU` 按实测 `12.35 CU/hr` 折合 **~80.4 小时 G4**，未来 9 天每天可用近 9 小时 G4（实际配合本地 `mock_server.py` 每天只需 2–3 小时，极为充裕）。
