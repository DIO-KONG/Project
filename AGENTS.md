# AGENTS.md — CSC4140 Real-Time Generative Game (LingBot-World 2.0)

## 1. Project Context
- **Goal**: Build a playable, closed-loop real-time interactive generative game powered by `robbyant/lingbot-world-v2-1.3b-causal-fast` for the CSC4140 Computer Graphics Final Project (10-day sprint, 3-person team).
- **Architecture**: Hybrid Pathway A+B — `kaarelkaarelson/lingbot-world-v2-realtime` (`sm_120`, 18–20 FPS, `832×464`) + `LingBot-Map 2.0` streaming 3D reconstruction on Google Colab G4 (RTX PRO 6000, 96 GB VRAM), streaming via Cloudflare Named Tunnel (`wss://colab.diokong.com/v1/realtime_video/generate`, WebSocket/MessagePack) to a 60 FPS local CG frontend.
- **Key Docs**:
  - General team/agent guides: `docs/guidance/` (`00_INDEX.md`, `01_PROJECT_WALKTHROUGH.md`, `02_AGENTS_MD_GUIDANCE.md`, `03_TEAM_DEV_SETUP.md`, `04_PHASE1_DEVELOPMENT_GUIDE.md`, `05_ARCHITECTURE_DECISION_RECORD.md`).
  - Wire contract: Read `docs/protocol.md` (v0.2) before changing any client/server message formats.
  - Per-member notes: `docs/<member>/` (`docs/wenhao/`, `docs/member_b/`, `docs/member_c/`).
- **Direction-Only Policy & Proactive Communication (CRITICAL)**:
  - The project architecture docs (`05_ARCHITECTURE_DECISION_RECORD.md`, `04_PHASE1_DEVELOPMENT_GUIDE.md`, etc.) **ONLY define high-level architectural direction, measured physical boundaries, and the `docs/protocol.md` wire contract** — they do **NOT** prescribe concrete gameplay design, visual themes, or specific CG algorithm choices (e.g., exact foreground models, upscaling/lighting/post-FX shader algorithms, or scoring rules).
  - **Every AI Agent MUST actively communicate, discuss trade-offs, and confirm choices with its assigned human team member** before locking in or implementing concrete gameplay designs, CG algorithms, or UI/art details. Never treat reference suggestions in docs as rigid mandates.

## 2. Identity, Access Control & General Commands
- **Identify the user first**: At the start of a session, identify and remember which team member you are assisting (Wenhao / Member B / Member C) and only apply that member's environment and tool permissions.
- **Workspace venv**: Always run Python tools from `./.venv/bin/` (`./.venv/bin/python`, `./.venv/bin/pip`, `./.venv/bin/pytest`). Never install packages into system Python.
- **Frontend checks**: Frontend stack is locked to **WebGL2 + Three.js + Vite + TypeScript** (`client/`). Run `npm run build` in `client/` when changing frontend code.
- **Credential boundary**: Only **Wenhao** holds Google Colab, Google Drive, Hugging Face, and 5080 server credentials; only Wenhao's Agent may invoke `./.venv/bin/colab` or `scripts/colab/`. If another member needs cloud GPU runs or credentials, instruct them to contact Wenhao via WeChat.
- **Member entries**: Keep each member's section below concise (5–10 lines); put detailed personal notes in `docs/<member>/`.

### Team Member: Wenhao
- **Duties**: Cloud world-model backend (`server/`), `LingBot-Map` 3D recon & collision, compute orchestration, profiling. Detailed docs: `docs/wenhao/`.
- **Local Env**: Debian 13 (Trixie), RTX 4070 Laptop (8 GB VRAM); Conda binary at `~/miniconda3/bin/conda` (not on `PATH`); workspace venv at `./.venv` (Python 3.12).
- **Tunnel & SSH (Colab)**: Real-time streaming uses Cloudflare Named Tunnel via `scripts/colab/start_tunnel.py` (`wss://colab.diokong.com/v1/realtime_video/generate`, 0 SSH slots, ~6.2–6.8 Mbps). SSH key `~/.ssh/colab` (pub: `~/.ssh/colab.pub`; pass `-i ~/.ssh/colab`) and `./scripts/tunnel_g4.sh` are reserved for admin/debugging only (`colab ssh` relay caps at ~0.38 Mbps and enforces 1 concurrent SSH slot / HTTP 429). Launch remote servers via `colab exec` (0 SSH slots).
- **Colab CLI Guardrails (Wenhao's Agent ONLY)**:
  - Check `./.venv/bin/colab usage` and `colab sessions` before allocating GPUs; always pass a named session `-s <name>` (e.g., `csc4140-g4`, `csc4140-dl`).
  - **Cost & availability discipline**: Use default CPU VM (`~0.08 CU/hr`) for weight downloads/file ops; request `--gpu G4` (`12.35 CU/hr`, measured 2026-12-11) for inference/3D recon/benchmarks. Because G4 capacity can intermittently return HTTP 503 during peak hours, **when CU balance is abundant, keep an acquired G4 session alive throughout an active work block** instead of repeatedly stopping/re-allocating — stop it (`colab stop -s <name>`) only when stepping away (going out, sleeping, or done for the day). Use `scripts/colab/acquire_g4.py` for polite, bounded retries on HTTP 503.
  - **NEVER invoke interactive Colab commands**: Do NOT run `colab drivemount`, `colab auth`, bare `colab ssh` (without `-- CMD`), or unpiped `colab repl` — ask Wenhao to run them in a local terminal. Pass secrets via `--env HF_TOKEN=...`, never Colab Web Secrets.
  - **Persistent Drive cache**: Weights, prebuilt `sm_120` wheels, and `.inductor_cache` live at `/content/drive/MyDrive/Colab/CSC4140/`; always `rsync` to `/content/` NVMe before running inference.

### Team Member: Member B (TBD — replace with name)
- **Duties**: 60 FPS CG frontend (`client/`, **WebGL2 + Three.js + Vite + TypeScript**), async ring buffer/pacer, camera-space 3D foreground & custom GLSL shaders, optional latency masking/spatial upscaling/lighting coupling, 3D point-cloud viewport, live HUD. Concrete CG algorithm choices and visual designs are owned autonomously by Member B within `docs/protocol.md` (Agent must proactively align details with Member B).
- **Local Env**: `TODO (OS, GPU, Node.js/npm path)` — detailed notes in `docs/member_b/`.
- **Offline Dev**: Use `./.venv/bin/python scripts/mock_server.py` (no Colab credentials needed).

### Team Member: Member C (TBD — replace with name)
- **Duties**: Closed-loop game mechanics & state machine, `first_frame` assets (`assets/first_frames/`, `832×464`), VLM/Director prompts, 1.0× demo recording, SIGGRAPH report (`docs/report/`). Concrete gameplay/asset/report design is owned autonomously by Member C within `docs/protocol.md` (Agent must proactively align details with Member C).
- **Local Env**: `TODO (OS, Blender/LaTeX/tools)` — detailed notes in `docs/member_c/`.
- **Offline Dev**: Use `./.venv/bin/python scripts/mock_server.py` (no Colab credentials needed).

## 3. Coding & Computer Graphics Ownership Rules
- Strictly decouple `server/` (cloud GPU inference) and `client/` (local 60 FPS CG frontend) via `docs/protocol.md`.
- Whenever `docs/protocol.md` changes, update `scripts/mock_server.py` in the same PR/commit so teammates never get blocked.
- Every CG core file (`camera_se3`, `ring_buffer`, GLSL shaders, Homography warping, point-cloud collision) MUST include concise mathematical derivations and coordinate-frame conventions in docstrings/comments so every member can defend them in live Q&A.
- Never block the client render loop on network I/O or model inference.

## 4. Benchmarks, Git Hygiene & Academic Integrity
- **Real metrics only**: Never fabricate, extrapolate, or hardcode FPS, latency, or VRAM numbers. Persist raw measured outputs in `benchmarks/` with timestamps and hardware metadata.
- **No large files or secrets in Git**: Never commit `.venv/`, `.env`, `weights/`, `wheels/`, `.inductor_cache/`, `*.pth`, `*.safetensors`, `*.onnx`, `*.mp4`, or private keys.
- **Disclosure log**: After major AI-scaffolded modules, asset/runtime prompt iterations, or manual bug fixes, append a concise entry to `AI_Usage_Log.md`.
