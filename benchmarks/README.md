# `benchmarks/` — 真实 Profiling 与消融实测数据

> **学术诚信红线**：本目录只存放真实运行采集的原始日志（`.json` / `.tsv` / `.md`），严禁估算或伪造 FPS、延迟、VRAM 数据。

## 已有实测记录（截至 2026-12-13）
- `phase0_accessibility_report.md` — Phase 0 硬件探测、首次编译、Baseline FPS（`19.18 FPS`）、120s 无头压测及 Phase 1 隧道对比（`colab ssh 0.38 Mbps` vs `cloudflared 6.77 Mbps`）
- `g4_ws_e2e.json` — Colab G4 单流实时推流 E2E 实测（`20.29 FPS`, `6.77 Mbps`, `639.8 ms` 热重置）
- `g4_lingbot_map2_probe.json` — 同卡 `LingBot-Map 2.0` 3D 重建探针实测（`96.8 ms/帧`, `+10.47 GB VRAM`, `83.9%` 多视角体素共识, `12.6%` Action-Geometry Slip）
- `g4_diokong_dual_stream_e2e.json` — Colab G4 → `wss://colab.diokong.com` 双流（`frame` + `map_update`）端到端实测（`18.36 FPS`, `6.17 Mbps`, `349.5 ms` 热重置）

## v2 后端加固与三组 A/B 消融实测（2026-12-14）
> 详细分析与表格见 [`g4_v2_ablation_report.md`](./g4_v2_ablation_report.md)。
- `g4_v2_default_e2e.json` / `g4_v2_default_frames.csv` / `g4_v2_default_map.csv` — 默认配置 160 帧（WebP q88 + 热重置，`18.13 FPS`, `11.84 Mbps`, `22.84 GB VRAM`, 3287 共识点）
- `g4_v2_full_suite.json` / `g4_v2_full_suite_frames.csv` / `g4_v2_full_suite_map.csv` — 7 阶段 `full_suite` 192 帧（`11.40 FPS` 含动态 Prompt 与热重置，`21.05 GB VRAM`, 2683 共识点）
- `ablation_raw_first_frame_on_full_suite.json` (+ `_frames.csv` / `_map.csv`) — 消融组 1 Treatment（`USE_RAW_FIRST_FRAME=1`，`11.44 FPS`, 3044 共识点 `+13.46%`）
- `ablation_intro_sweep_on_idle.json` (+ `_map.csv`) vs `ablation_intro_sweep_off_idle.json` (+ `_map.csv`) — 消融组 2 静置开局对比（开启 `1.0 s` 扫掠：2450 共识点 / `d_ref=0.1995` / 障碍距 `1.171`；关闭：663 共识点 / `d_ref=0.1143` 塌缩 42.7% / 障碍距 `8.0` 丢失）
- `ablation_codec_webp_q75.json` / `ablation_codec_webp_q88.json` / `ablation_codec_webp_q95.json` / `ablation_codec_jpeg_q88.json` — 消融组 3 编码质量与格式对比（`20.26–20.38 FPS`，WebP q88 `14.82 Mbps`，JPEG q88 `1.74 ms` 编码 / `10.66 Mbps`）

## 方案 A（自我中心有界极短滑窗）G4 实机验证（2026-12-18）
> 详细分析与反投影对比见 [`g4_optionA_validation_report.md`](./g4_optionA_validation_report.md)。
- `g4_optionA_fast_spin.json` (+ `_frames.csv` / `_map.csv`) — `fast_spin` 144 帧实测（`19.41 FPS`, `12.88 Mbps`, `22.05 GB VRAM`, 3 包 `map_update`；甩头至 `+138.4°` 时 100% 脱离初始视野并即时输出 `432` 个当前视点）
- `g4_optionA_full_suite.json` (+ `_frames.csv` / `_map.csv`) — `full_suite` 192 帧对比实测（`6` 包 `map_update` +50%、稳态 `recon_ms` `847–862 ms`、`3184` 共识点 +18.7%、转向 `+50.7°` 后仅 `48.2%` 留在初始 FOV 且上排树冠/遗迹点数从 `0` 恢复至 `189`）
- `g4_optionA_default.json` (+ `_frames.csv` / `_map.csv`) — `default` + `--test-reset` 160 帧实测（`18.19 FPS`, `12.67 Mbps`, `21.16 GB VRAM`, `3173` 共识点, 远景 `p95` 从 `1.353` 提升至 `2.053` +51.7%）
