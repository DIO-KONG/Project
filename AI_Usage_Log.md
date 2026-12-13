# AI Usage & Academic Integrity Disclosure Log

> Mandatory course deliverable for **CSC4140 Final Project**.  
> Every team member logs AI coding assistants, generative asset tools, runtime LLM/VLM models, key prompts, and **engineering bugs diagnosed/resolved manually**.

## 1. Tools & Models Used

| Category | Tool / Model | Role in Project |
| :--- | :--- | :--- |
| Coding Harness & LLM | Pi Coding Agent + Gemini 4 Neon (Google AI Ultra) | Project specification analysis, repository scaffolding, Colab CLI & protocol documentation, boilerplate generation |
| Runtime World Model | `robbyant/lingbot-world-v2-1.3b-causal-fast` | Core 1.3B real-time causal video world model |
| Runtime 3D Recon (Bonus) | `robbyant/lingbot-map` (planned) | Real-time streaming 3D point-cloud reconstruction & obstacle distance |
| Asset Generation / VLM | `TBD` | Custom `first_frame` concept art / runtime visual referee |

---

## 2. Chronological Activity & Manual Bug-Fix Log

| Date | Member | Module | Tool / Model | Summary of AI Usage / Key Prompts | Manual Review & Engineering Bugs Resolved |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 2026-12-10 | Wenhao | Planning & Docs | Pi / Gemini 4 Neon | Parsed `Project.pdf`, researched `google-colab-cli` and `lingbot-world-v2-realtime` (`sm_120`), drafted `docs/guidance/` and compute test playbook | Verified local Debian 13 + RTX 4070 + Miniconda setup; caught selective 7-file 14B shared asset download (~15 GB vs full 14B repo) and Colab CPU vs G4 125× CU cost gap |
| 2026-12-11 | Wenhao | Repo Skeleton | Pi / Gemini 4 Neon | Reorganized `docs/` by team member, finalized `AGENTS.md`, initialized protocol v0.1, Colab scripts, and `scripts/mock_server.py` | Created local `.venv` (Python 3.12), authenticated `google-colab-cli` (1000 CU verified), generated dedicated `ed25519` SSH key (`~/.ssh/colab`) for Colab tunnel |
| 2026-12-11 | Wenhao | Phase 0 Benchmark | Pi / Gemini 4 Neon | Diagnosed Colab single-SSH-slot HTTP 429 & cold-boot tunnel race, hardened `scripts/tunnel_g4.sh`, parsed Phase 0 raw logs into `benchmarks/phase0_accessibility_report.md` | Verified end-to-end TCP tunnel (`localhost:30000`), ran full G4 cold compile + `lingbot bench --bench_e2e` (**19.18 FPS**, `p50=834.0ms`) and 120s headless stress test (**19.1 FPS**, 0 underruns, 0 OOM, `6.63 CU` total) |
| 2026-12-11 | Wenhao | Stream A Server (`server/`) | Pi / Gemini 4 Neon | Locked frontend stack to WebGL2+Three.js+Vite+TS; implemented `server/control.py` (SE(3) relative pose + 45°/s clamp), `server/world_engine.py` (persistent pipeline + hot rollout switch/reset), `server/ws_server.py`, `scripts/colab/run_server.py`, `scripts/test_ws_client.py`, and pytest suite | Verified `lingbot-world-v2-realtime` upstream `pose_provider`/`frame_sink`/`RolloutReset` contract; validated dry E2E WebSocket streaming and hot reset (`reset_latency_ms ~ 248ms`) via `pytest` |
| 2026-12-11 | Wenhao | Stream A G4 E2E & Tunnel | Pi / Gemini 4 Neon | Diagnosed Drive FUSE tiny-file storm on `.inductor_cache` (fixed with single-file `inductor_cache_g4.tar`, 580MB in 1.9s); diagnosed `colab ssh` proxy 0.38 Mbps cap; added `scripts/colab/start_tunnel.py` (`cloudflared`), WebP `method=0`, non-blocking client replacement, and `ping_timeout=60` | Verified live Colab G4 → Cloudflare → Local Debian streaming: **20.29 FPS**, **6.77 Mbps**, **240 frames `832×464`**, **hot reset 639.8 ms**, `nvidia-smi` 38.5/95.0 GiB (`benchmarks/g4_ws_e2e.json`) |
| 2026-12-13 | Wenhao | Phase 3 Probe (`LingBot-Map 2.0`) | Pi / Gemini 4 Neon | Fixed `bootstrap_g4.sh` `--python .venv/bin/python` for `colab exec`; wrote `scripts/colab/probe_lingbot_map2.py`; cached `robbyant/lingbot-map-v2-base-streaming` (`model.safetensors`, 4.31 GB) + `flashinfer_cache_g4.tar` (5.2 MB) to Drive; profiled co-located streaming 3D recon on real `LingBot-World 2.0` frames | Measured co-located G4 performance (`benchmarks/g4_lingbot_map2_probe.json`): **96.8 ms/frame** (eager), **+10.47 GB PyTorch VRAM** (total 62.9/95 GiB), `LingBot-World 2.0` held **19.04 FPS**, 83.9% multi-view voxel consensus (`2,711 / 3,232` voxels hits≥2), quantified 12.6% Action-Geometry Slip (`ATE=0.742`), and caught rollout-cut leak bug |
| 2026-12-13 | Wenhao | Phase 3 Dual-Stream (`server/recon_3d.py`) | Pi / Gemini 4 Neon | Implemented `server/recon_3d.py` (`StreamingRecon3D` + auto-scale `TemporalVoxelMap` + forward-cone collision + exploration ratio), fixed `WorldEngine` stale rollout leak via `rollout_gen_id`, wired dual-stream `frame` + `map_update` in `server/ws_server.py`, `run_server.py`, `start_tunnel.py` (Named Cloudflare Tunnel via `CF_TUNNEL_TOKEN`), `test_ws_client.py`, `bootstrap_g4.sh`, and `tests/test_recon_3d.py` | `pytest`: **12 passed**; live Colab G4 → `wss://colab.diokong.com/v1/realtime_video/generate` → Local Debian dual-stream E2E (`benchmarks/g4_diokong_dual_stream_e2e.json`): **18.36 FPS**, **6.17 Mbps**, **6.24 ms WebP encode**, **349.5 ms hot reset**, **live `map_update` 3D point clouds & collision risk** |
