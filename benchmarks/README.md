# `benchmarks/` — 真实 Profiling 与消融实测数据

> **学术诚信红线**：本目录只存放真实运行采集的原始日志（`.json` / `.tsv` / `.md`），严禁估算或伪造 FPS、延迟、VRAM 数据。

## 目录规划
- `phase0_accessibility_report.md` — Phase 0 硬件探测、首次编译、Baseline FPS 与隧道延迟记录
- `ablation_*.json` — 后期消融实验（步数、分辨率、插帧、KV 窗口、是否开启 3D 重建）原始数据
