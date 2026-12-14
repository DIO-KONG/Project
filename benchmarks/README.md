# `benchmarks/` — 真实 Profiling 与消融实测数据

> **学术诚信红线**：本目录只存放真实运行采集的原始日志（`.json` / `.tsv` / `.md`），严禁估算或伪造 FPS、延迟、VRAM 数据。

## 已有实测记录（截至 2026-12-13）
- `phase0_accessibility_report.md` — Phase 0 硬件探测、首次编译、Baseline FPS（`19.18 FPS`）、120s 无头压测及 Phase 1 隧道对比（`colab ssh 0.38 Mbps` vs `cloudflared 6.77 Mbps`）
- `g4_ws_e2e.json` — Colab G4 单流实时推流 E2E 实测（`20.29 FPS`, `6.77 Mbps`, `639.8 ms` 热重置）
- `g4_lingbot_map2_probe.json` — 同卡 `LingBot-Map 2.0` 3D 重建探针实测（`96.8 ms/帧`, `+10.47 GB VRAM`, `83.9%` 多视角体素共识, `12.6%` Action-Geometry Slip）
- `g4_diokong_dual_stream_e2e.json` — Colab G4 → `wss://colab.diokong.com` 双流（`frame` + `map_update`）端到端实测（`18.36 FPS`, `6.17 Mbps`, `349.5 ms` 热重置）

## 后续计划消融记录
- `ablation_*.json` — 后期消融实验原始数据（例如：`use_raw_first_frame=False vs True` 前缀首帧来源 A/B 对照、开局 `1.0 s` 确定性侧移校准与 3 级 `persistent` 门控稳定性/VRAM 对比、不同 WebP 质量与带宽权衡、是否开启 3D 重建的同卡 FPS/VRAM 对比、前端 Bilinear vs 空间清晰化耗时对比等）
