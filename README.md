# CSC4140 Final Project — Real-Time Interactive Generative Game with LingBot-World 2.0 (1.3B)

A closed-loop, real-time interactive generative game powered by **`robbyant/lingbot-world-v2-1.3b-causal-fast`**, combining a **16+ FPS cloud neural world engine** (Pathway A+B hybrid) with **60 FPS client-side Computer Graphics rendering**, explicit $SE(3)$ camera kinematics, latency masking, hybrid 3D foreground/GLSL shaders, and streaming 3D point-cloud reconstruction (`LingBot-Map`) for collision-aware navigation.

---

## Architecture Overview

- **Cloud Inference & 3D Perception (`server/`, Google Colab G4 — RTX PRO 6000 96 GB)**:
  - `kaarelkaarelson/lingbot-world-v2-realtime` (`sm_120`, FP8 DiT + SageAttention 2.2 + FP16 Chunked VAE)
  - Streaming 3D reconstruction (`LingBot-Map`) for live point-cloud minimap and obstacle proximity
  - Lightweight VLM/CLIP referee + dynamic event prompt director
  - WebSocket + MessagePack streaming server (`docs/protocol.md`)
- **Local 60 FPS CG Frontend (`client/`, WebGL2 + Three.js + Vite + TypeScript)**:
  - Asynchronous producer–consumer ring buffer & frame pacer
  - Explicit $SE(3)$ rigid-body camera physics & 2D homography rotation latency masking
  - Hybrid 3D rasterized foreground + custom GLSL post-processing shaders + real-time telemetry HUD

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
Connect any client to `ws://127.0.0.1:30000/v1/realtime_video/generate` following [`docs/protocol.md`](docs/protocol.md).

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
| `assets/first_frames/` | Custom `832×480` level seed images and initial prompt definitions |
| `benchmarks/` | Raw measured latency, FPS, VRAM, and ablation logs |
| `tests/` | Unit & protocol smoke tests (`./.venv/bin/pytest`) |

---

## License & Attribution
- Upstream model `robbyant/lingbot-world-v2-1.3b-causal-fast` and `kaarelkaarelson/lingbot-world-v2-realtime` are licensed under **CC BY-NC-SA 4.0** (non-commercial academic/research use only).
