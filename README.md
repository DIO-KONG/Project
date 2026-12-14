# CSC4140 Final Project — Real-Time Interactive Generative Game with LingBot-World 2.0 (1.3B)

A closed-loop, real-time interactive generative game powered by **`robbyant/lingbot-world-v2-1.3b-causal-fast`**, combining a **18–20 FPS cloud neural world engine** (`832×464`, Pathway A+B hybrid) and **streaming 3D point-cloud reconstruction (`LingBot-Map 2.0`)** with a **60 FPS local WebGL2/Three.js hybrid CG frontend** decoupled via [`docs/protocol.md`](docs/protocol.md) (v0.2).

> **Design Philosophy**: Project docs specify high-level architectural direction, measured physical boundaries, and wire contracts ([`docs/guidance/05_ARCHITECTURE_DECISION_RECORD.md`](docs/guidance/05_ARCHITECTURE_DECISION_RECORD.md)) without prescribing concrete gameplay rules or specific frontend CG algorithm implementations—those remain open for each module owner to decide.

---

## Architecture Overview

- **Cloud Inference & 3D Perception (`server/`, Google Colab G4 — RTX PRO 6000 96 GB)**:
  - `kaarelkaarelson/lingbot-world-v2-realtime` (`sm_120`, FP8 DiT + SageAttention 2.2 + FP16 Chunked VAE, measured `18.36–20.29 FPS` at `832×464`) with strict `16:9` `first_frame` validation, `1.0 s` deterministic intro calibration sweep, per-latent `pose_c2w` / `ack_event_id`, and idle GPU pause
  - Co-located streaming 3D reconstruction (`LingBot-Map 2.0`, `~97 ms/frame`) serving as the system's sole explicit 3D world coordinate frame (3-tier `persistent` gating, vectorized multi-frame voxel-voted point cloud, scale-aligned `pose_map_c2w`, world-vertical floor-excluding hybrid collision risk, exploration coverage)
  - Optional lightweight VLM/CLIP referee + dynamic event prompt director
  - WebSocket + MessagePack streaming server (dedicated non-evictable `map_update` queue, `error` feedback) exposed via **Cloudflare Named Tunnel** (`wss://colab.diokong.com/v1/realtime_video/generate`)
- **Local 60 FPS CG Frontend (`client/`, WebGL2 + Three.js + Vite + TypeScript)**:
  - Asynchronous producer–consumer ring buffer & frame pacer (native `16–20 FPS` neural texture on a 2-triangle full-screen quad, never blocking the 60 Hz render loop)
  - Camera-space 3D rasterized foreground & custom GLSL shaders (reference directions: first-person cockpit/diegetic rig, global frame light/color coupling, 2D homography latency masking, lightweight GLSL spatial upscaling such as AMD CAS — exact algorithms chosen by Member B)
  - Dedicated 3D point-cloud viewport consuming `LingBot-Map 2.0` + mandatory real-time telemetry HUD

---

## Quick Start

### 1. Local Setup (All Team Members)
See [`docs/guidance/03_TEAM_DEV_SETUP.md`](docs/guidance/03_TEAM_DEV_SETUP.md):
```bash
# Create workspace Python 3.12 virtual environment at ./.venv
python3.12 -m venv .venv        # or: conda create -p ./.venv python=3.12 -y
source .venv/bin/activate
pip install -r requirements-local.txt
```

### 2. Offline Development with Mock Server (0 Cloud GPU Cost)
```bash
./.venv/bin/python scripts/mock_server.py --port 30000 --fps 16
```
Connect any client to `ws://127.0.0.1:30000/v1/realtime_video/generate` (offline Mock) or `wss://colab.diokong.com/v1/realtime_video/generate` (live Colab G4 when active) following [`docs/protocol.md`](docs/protocol.md) (v0.2).

### 3. Cloud GPU Deployment (Wenhao Only)
See [`docs/wenhao/01_COLAB_ENVIRONMENT_SETUP.md`](docs/wenhao/01_COLAB_ENVIRONMENT_SETUP.md) and [`docs/wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md`](docs/wenhao/02_COMPUTE_ACCESSIBILITY_TESTS.md).

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `AGENTS.md` | Shared AI Agent & team engineering guardrails |
| `AI_Usage_Log.md` | Mandatory course disclosure log for AI tools, prompts, and manual bug fixes |
| `docs/guidance/` | General team & agent guides (walkthrough, schedule, local dev setup) |
| `docs/protocol.md` | Client–server WebSocket + MessagePack wire contract |
| `docs/<member>/` | Per-member workspace notes (`wenhao/`, `member_b/`, `member_c/`) |
| `docs/report/` | 4–6 page SIGGRAPH-style technical report workspace |
| `server/` | Cloud world-model inference, 3D reconstruction, and VLM judge backend |
| `client/` | 60 FPS CG frontend, $SE(3)$ camera kinematics, GLSL shaders, and HUD |
| `scripts/` | Local `mock_server.py`, SSH tunnel helper, and Colab automation scripts |
| `assets/first_frames/` | Custom strict `16:9` (`832×464` recommended) level seed images and initial prompt definitions |
| `benchmarks/` | Raw measured latency, FPS, VRAM, and ablation logs |
| `tests/` | Unit & protocol smoke tests (`./.venv/bin/pytest`) |

---

## License & Attribution
- Upstream model `robbyant/lingbot-world-v2-1.3b-causal-fast` and `kaarelkaarelson/lingbot-world-v2-realtime` are licensed under **CC BY-NC-SA 4.0** (non-commercial academic/research use only).
