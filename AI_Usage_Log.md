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
| 2026-12-11 | Wenhao | Repo Skeleton | Pi / Gemini 4 Neon | Reorganized `docs/` by team member, finalized `AGENTS.md`, initialized protocol v0.1, Colab scripts, and `scripts/mock_server.py` | Created local `.venv` (Python 3.12), authenticated `google-colab-cli` (1000 CU verified), generated dedicated `ed25519` SSH key for Colab tunnel |
