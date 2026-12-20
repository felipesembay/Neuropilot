<div align="center">

# NeuroPilot

**End-to-End Visual Acquisition, Causal Synchronization, and Dataset Curation Platform for Autonomous FPV Drone Flight**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Apache Parquet](https://img.shields.io/badge/Apache%20Parquet-PyArrow%2018.1-50ABF1?style=flat-square&logo=apache&logoColor=white)](https://parquet.apache.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-NVENC%20H.264-007808?style=flat-square&logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![Linux](https://img.shields.io/badge/Linux-X11%20%7C%20evdev%2Fuinput-FCC624?style=flat-square&logo=linux&logoColor=black)](https://www.kernel.org/)

*Applied research in Computer Vision, Imitation Learning, and Closed-Loop Autonomous Flight.*

<br />

![NeuroPilot Dataset Explorer Walkthrough](docs/assets/demo.gif)

</div>

---

## Project Overview

**NeuroPilot** is an applied research and engineering project aimed at training a vision-based neural agent to pilot a quadcopter inside an FPV (First-Person View) drone simulator using human flight demonstrations. The primary milestone is closed-loop autonomous flight directly inside the target simulator—starting with supervised **Behavioral Cloning (BC)** from synchronized visual observations and four-axis control commands (`throttle`, `yaw`, `pitch`, `roll`), with **Reinforcement Learning (RL)** and cross-simulator transfer planned as subsequent research phases.

> **Current Project Status:** Stages **E01 through E04 are complete**. In **Stage E05 (Behavioral Cloning)**, the offline experimental investigation (`E05-I1` through `E05-I6.2` across 5 architectures, dataset expansions V0→V3, weighted losses V4, and action normalization V5) is **complete and independently audited**, while the protected final holdout evaluation (**`E05-I7`** on locked `test`/`ood` splits) and **Stage E06 (Autonomous Pilot)** remain pending. **No model has proven closed-loop autonomous flight capability yet**—all Stage E05 results are offline open-loop imitation metrics.

---

## Research Motivation

Vision-based imitation learning for agile FPV flight is unusually sensitive to data quality:

- **Causal leakage invalidates policies:** Pairing a video frame with a future controller event leaks human intent ahead of visual observation. Every sample must obey strict causality (`action_ns <= capture_ns`) on a verified monotonic clock.
- **Temporal jitter and dropped frames corrupt dynamics:** Relying on nominal FPS indices instead of real presentation timestamps (PTS) introduces drift between visual motion and stick deflections.
- **Uncurated demonstrations pollute training sets:** Menus, pre-takeoff idle periods, crashes, and resets cannot be fed blindly into a regression model; they require auditable inspection, deterministic exclusion, and segment-aware sequence boundaries.
- **Closed-loop actuation must be proven before training:** Training a policy without first validating low-latency virtual controller injection (`uinput`) inside the actual simulator risks building models that cannot be deployed.

NeuroPilot addresses these foundational robotics and data-engineering requirements before training its first baseline policy.

---

## Current Capabilities

| Domain | Implemented Capabilities |
| :--- | :--- |
| **Simulator & Control** | Virtual four-axis controller via Linux `evdev`/`uinput` validated in-game (`throttle`, `yaw`, `pitch`, `roll`), with manual override, watchdog timeout, and safe human handoff. |
| **Data Acquisition** | Passive recording of 1920×1080 @ 60 FPS H.264 video (`x11grab` + NVIDIA NVENC), 120 Hz controller snapshots + native `evdev` events, Force Feedback logging, and continuous `CLOCK_REALTIME`↔`CLOCK_MONOTONIC` clock bracketing. |
| **Causal Synchronization** | Deterministic frame-to-action alignment strictly enforcing `delta_ns <= 0` without crossing session or edit boundaries, persisted to typed Apache Parquet tables (`frames`, `actions`, `dataset`, `feedback`). |
| **Quality Assurance** | Automated structural and temporal validator checking SHA-256 artifact integrity, PTS correspondence, local sliding-window FPS, snapshot jitter, kernel→recorder latency, and content-bound semantic review digests. |
| **Dataset Explorer** | Local FastAPI + React/TypeScript web application for session catalog browsing, live recording management, synchronized frame-by-frame & continuous replay, 4-axis interactive timeline, dataset analytics, and recoverable trash. |
| **Physical Curation** | Frame-accurate destructive trimming (schema `1.5`) with atomic directory exchange (`renameat2`), full provenance tracking (`edit_manifest.json`), boundary state preservation, and segment-safe training iterators. |
| **Performance Engineering** | Multi-threaded `ffprobe` PTS extraction (`-threads 0`), non-blocking published-verdict catalog inspection, and lock-free read paths reducing catalog latency from 161 s to 0.02 s. |
| **Behavioral Cloning (E05)** | Frozen session-split snapshots (`V0`, `V2.1`, `V3` @ `20 Hz`, `224×126`), 5 neural architectures (`CompactCNN`, `ResNet18BC`, `MobileNetV3SmallBC`, `CompactCNNGRU`, `CompactCNNLSTM`), statistical baselines (`BC-00`), audited v2.0/v2.1 offline metrics (regression, activity, temporal episodes, scale-consistent overfitting), and formal physical inference contract. |

---

## System Architecture

NeuroPilot separates **human demonstration acquisition & curation** (implemented) from **closed-loop neural execution** (planned for Stages E05–E06):

```mermaid
flowchart LR
    subgraph Implemented["Implemented Pipeline (E01 - E04)"]
        direction TB
        SIM["FPV Drone Simulator<br/>(X11 / 1920x1080 @ 60 FPS)"]
        CTRL["Physical Controller<br/>(ThrustMaster XB1 / evdev)"]

        SIM -->|"x11grab + h264_nvenc"| REC["Data Recorder<br/>(Video + 120 Hz Control + Clock Samples)"]
        CTRL -->|"Non-exclusive read"| REC

        REC -->|"Causal Sync + Validation"| STORE["Hybrid Session Store<br/>(MP4 + Parquet + JSON Evidence)"]
        STORE -->|"FastAPI + React"| EXP["Dataset Explorer<br/>(Catalog, Replay, Timeline, Analytics, Curation)"]
        EXP -->|"Atomic renameat2 (Schema 1.5)"| STORE
    end

    subgraph Planned["Planned Pipeline (E05 - E06)"]
        direction TB
        TRAIN["Behavioral Cloning<br/>(Session-Split Training)"]
        POLICY["Autonomous Policy<br/>(Visual Frame -> 4-Axis Commands)"]
        VCTRL["Virtual Controller<br/>(Validated uinput Device)"]

        TRAIN --> POLICY
        POLICY --> VCTRL
    end

    STORE -->|"iter_eligible_segments()"| TRAIN
    VCTRL -.->|"Closed-loop actuation"| SIM
```

---

## Data Acquisition and Synchronization

Each human demonstration is stored as a self-contained session under `data/sessions/<session_id>/` following the formal [Dataset Contract](DATASET.md) (schema `1.4` for raw captures; schema `1.5` for physically curated sessions).

### Acquisition Pipeline

1. **Visual Capture:** FFmpeg captures the simulator window (`x11grab`) encoded in real time with `h264_nvenc` at 1920×1080, 60 FPS, emitting per-frame `showinfo` metadata and PTS.
2. **Control Capture:** A dedicated `evdev` producer records both native kernel axis/button events (grouped atomically by `SYN_REPORT`) and periodic state snapshots at 120 Hz, plus optional Force Feedback (`EV_FF`) events.
3. **Clock Conversion:** A background sampler records `CLOCK_REALTIME` bracketed by two `CLOCK_MONOTONIC` readings at ≥ 1 Hz (`clock_samples.jsonl`). Any frame whose conversion uncertainty exceeds **2 ms** or exceeds interpolation/extrapolation bounds (**5 s**) is marked invalid.
4. **Causal Alignment:** Each video frame is matched to the latest valid controller state at or before `capture_ns` (`delta_ns = action_ns - capture_ns <= 0`). Future events are strictly excluded.

### Session Artifacts

| Artifact | Format | Purpose |
| :--- | :--- | :--- |
| `session.mp4` | H.264 MP4 | Original or frame-accurately trimmed FPV video stream. |
| `frames.parquet` | Apache Parquet | Per-frame `frame_id`, `capture_ns`, `pts_ns`, clock uncertainty, and gap/duplicate flags. |
| `actions.parquet` | Apache Parquet | Raw and normalized 4-axis control states (`throttle` in `[0, 1]`; `yaw`, `pitch`, `roll` in `[-1, 1]`). |
| `dataset.parquet` | Apache Parquet | Causally aligned `(frame_id, action_id, delta_ns, targets, valid)` supervision table. |
| `feedback.parquet` | Apache Parquet | Isolated Force Feedback event log (never used as training targets). |
| `clock_samples.jsonl` | JSON Lines | Permanent clock-bracketing samples for deterministic timestamp reconstruction. |
| `capture_evidence.json` | JSON | Immutable capture telemetry, thresholds, and SHA-256 digests of all raw artifacts. |
| `quality_report.json` | JSON | Definitive technical verdict, temporal percentiles, and semantic review state. |
| `edit_manifest.json` | JSON *(1.5)* | Segment boundaries, original technical verdict, operation history, PSNR, and updated checksums. |

---

## Dataset Explorer

The **Dataset Explorer** is a local-only web application (`127.0.0.1:8765`) built with FastAPI and React/TypeScript to inspect, validate, analyze, and curate flight demonstrations before training.

### Session Catalog & Management

Browse all local sessions with instant filtering, sorting, eligibility badges, storage breakdown, recoverable trash, and an integrated recording launcher.

![Dataset Explorer Dashboard](docs/assets/dashboard.webp)

### Synchronized Replay & Stick Telemetry

Inspect any session frame-by-frame or in continuous playback with synchronized dual-stick visualization (`Throttle/Yaw` and `Pitch/Roll`), exact nanosecond alignment telemetry (`delta_ns`, `control_age_ms`, `conversion_uncertainty_ns`), and Force Feedback status.

<div align="center">

| Open-Air Freestyle Flight (`demo_002_freestyle`) | Indoor Warehouse Flight (`20261213-162128`) |
| :---: | :---: |
| ![Synchronized Replay — Freestyle](docs/assets/replay.webp) | ![Synchronized Replay — Warehouse](docs/assets/warehouse.webp) |

</div>

### Interactive 4-Axis Timeline

Navigate full flight recordings across synchronized `Throttle`, `Yaw`, `Pitch`, and `Roll` traces with zoom, pan, Force Feedback markers, and frame-cadence diagnostics (`< 8 ms`, `> 20–25 ms`, `> 25 ms`, gaps, and duplicates).

![4-Axis Synchronized Timeline](docs/assets/timeline.webp)

### Dataset Analytics

Inspect command distributions, center-band dwell percentages, axis saturation, variation rates, and multi-session comparisons across all active or eligible demonstrations.

![Global Dataset Analytics](docs/assets/analytics.webp)

---

## Dataset Curation and Quality Assurance

Training eligibility is governed by three independent checks enforced by the official validator ([`validator.py`](src/neuropilot/recorder/validator.py)):

1. **`technical_status` (`approved` | `rejected`):** Verifies artifact SHA-256 digests, Parquet schemas, contiguous `action_id` streams, PTS reconstruction, effective FPS (`>= 57`), 1 s sliding-window FPS (`>= 54`), frame interval P95/P99/max (`<= 20 / 25 / 100 ms`), snapshot frequency (`>= 118 Hz`), jitter (`<= 2 / 5 ms`), kernel→recorder latency (`<= 5 / 10 ms`), invalid frame ratio (`<= 1%`), and zero causal violations.
2. **`semantic_review` (`pending` | `approved` | `invalid_annotations`):** Human verification bound cryptographically to the exact video, frame index, and exclusion intervals via `content_digest` (`neuropilot-semantic-v1`).
3. **`eligible_for_training` (`true` | `false`):** True only when technical and semantic checks are both approved, no `candidate` intervals remain, and at least one valid training frame exists.

### Frame-Accurate Physical Curation (Schema 1.5)

Operators can visually select unwanted segments (menus, crashes, idle tails) on the timeline, preview the resulting playback and storage impact without modifying disk state, and optionally publish a physically trimmed session:

- **Atomic Publication:** The trimmed session is staged outside `data/sessions/`, fully validated by the official validator, and swapped atomically via Linux `renameat2`. Failed validations leave the original session untouched.
- **Boundary & Segment Integrity:** Minimal prior `SYN_REPORT` context is retained in `actions.parquet` (`context_action_ids`) so post-cut frames reproduce identical control targets. Training consumers iterate via `iter_eligible_segments()`, guaranteeing temporal windows never cross edit cuts.
- **Full Provenance:** `edit_manifest.json` preserves the original `capture_evidence.json` hashes, original technical verdict, per-operation metrics, and NVENC re-encode PSNR (rejecting any cut with frame PSNR < 30 dB).

![Dataset Curation Visual Selection](docs/assets/curation.webp)

---

## Performance Engineering

During Stage E04, profiling on real multi-minute demonstrations revealed three bottlenecks: (1) the catalog invoked full `validate_session()` on every read, (2) `ffprobe` PTS extraction ran single-threaded (accounting for 109 s of a 124 s validation on a 5-minute, 18,010-frame session), and (3) catalog reads acquired the exclusive validation lock, serializing concurrent UI requests.

### Implemented Optimizations

- **Multi-threaded PTS extraction (`ffprobe -threads 0`):** Verified byte-identical across 1, 4, 8, and 16 threads on 18,010 frames, accelerating validation, editing, and post-processing.
- **Lightweight published-verdict catalog inspection:** The catalog verifies verdict consistency, artifact sizes, modification timestamps, semantic digest, and a non-blocking shared `flock`, without taking the exclusive validation slot. Full validation remains mandatory for publication, curation, CLI validation, and training consumption (`iter_eligible_frames`).

### Measured Results

Benchmarked on the same machine using temporary copies of the real dataset (`TestClient` in-process, one sample per operation). Full details are documented in [`docs/explorer_performance_report.md`](docs/explorer_performance_report.md).

| Operation | Before | After | Reduction |
| :--- | ---: | ---: | ---: |
| **Catalog listing** | 161.35 s | **0.023 s** | 99.99% |
| **Session details** | 117.94 s | **0.006 s** | 99.99% |
| **Individual analytics (`demo_002_freestyle`)** | 112.12 s | **0.59 s** | 99.5% |
| **Physical curation (120-frame tail cut)** | 109.53 s | **26.25 s** | 76.0% |
| **Recording post-processing (5 min session)\*** | 207.20 s | **42.52 s** | 79.5% |

*\*Note: The recording post-processing benchmark invoked the production finalization functions directly on an existing 5-minute session rather than during a live simulator capture.*

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Core Runtime** | Python 3.12, Linux X11, `evdev` 2.0.0 (`uinput` / input capture), `xwininfo` |
| **Video & Media** | FFmpeg 6.1 (`x11grab`, `h264_nvenc`, `ffprobe -threads 0`, `libwebp`) |
| **Data & Storage** | Apache Parquet (`pyarrow` 18.1.0), JSON Lines, SHA-256 content digests, `renameat2` / `flock` |
| **Explorer Backend** | FastAPI 0.168, Starlette 1.10, Uvicorn 0.56, Pydantic 2.14 |
| **Explorer Frontend** | React 19, TypeScript 7.0, Vite 8.4, Tailwind CSS 4.3 |
| **ML / Behavioral Cloning** | PyTorch 2.14 (`CUDA 12.6`, AMP FP16), Torchvision, NumPy, Pillow, SVG diagnostics |
| **Testing & QA** | Python `unittest` (329 tests: Recorder, Explorer, Behavioral Cloning), Vitest 5.1 (15 unit tests), Playwright 1.66 (end-to-end browser tests) |

---

## Repository Structure

```text
NeuroPilot/
├── configs/
│   ├── bc/                           # Official BC snapshot & training configs (V0..V5, BC-01..BC-05)
│   └── recorder_default.json         # Default capture, encoder, and controller config
├── docs/
│   ├── assets/                       # README screenshots and walkthrough GIF
│   ├── behavioral_cloning/           # BC protocols, V5 results, inference contract, experiment inventory
│   ├── auditoria_e4_i4.md            # Independent E4-I4 curation audit report
│   ├── data_recorder_validation.md   # Stage E03 real simulator validation report
│   ├── dataset_explorer_plan.md      # Stage E04 architecture and UX plan
│   ├── environment_audit.md          # Stage E01 hardware/OS audit
│   ├── explorer_performance_report.md# Stage E04 performance profiling & benchmarks
│   └── virtual_controller_validation.md # Stage E02 virtual controller proof
├── experiments/behavioral_cloning/   # Consolidated BC reports, compact histories & aggregate SVG plots
├── frontend/
│   ├── e2e/                          # Playwright end-to-end test suite & fixtures
│   └── src/                          # React + TypeScript UI (Catalog, Replay, Timeline, Analytics, Curation)
├── scripts/
│   ├── dataset_explorer.py           # Official loopback launcher for Dataset Explorer (127.0.0.1:8765)
│   ├── record_session.py             # CLI entry point for recording, validation, and reports
│   ├── train_bc.py                   # Verified Behavioral Cloning trainer (BC-01..BC-05)
│   ├── eval_bc01.py                  # Offline BC evaluation & diagnostics pipeline
│   └── ...                           # Snapshot builder, comparators, benchmarks, virtual controller tests
├── src/neuropilot/
│   ├── bc/                           # Behavioral Cloning snapshots, models, training, evaluation & plots
│   ├── explorer/                     # FastAPI routes, catalog, replay, timeline, analytics, curation jobs
│   ├── recorder/                     # Video/controller capture, causal sync, Parquet I/O, validator, editing
│   └── virtual_controller.py         # uinput 4-axis virtual controller with watchdog & safe stop
├── tests/                            # Python unit & integration tests (recorder, explorer, bc)
├── DATASET.md                        # Formal hybrid dataset contract (schemas 1.0 - 1.5)
├── ROADMAP.md                        # Stage-gated research roadmap
└── SPEC.md                           # Official project specification and governance
```

---

## Getting Started

### System Prerequisites

- **OS & Display:** Linux with X11 (validated on Ubuntu 24.04)
- **GPU & Media:** NVIDIA GPU with NVENC support (validated on RTX 4060 8 GB), `ffmpeg`, `ffprobe`, `xwininfo`
- **Hardware Input:** Read access to `/dev/input` for physical controller capture (validated on ThrustMaster XB1); `/dev/uinput` access for virtual controller actuation
- **Toolchains:** Python 3.12 and Node.js (for building the Dataset Explorer frontend)

### Installation

```bash
# 1. Create an isolated Python virtual environment
python3 -m venv .venv

# 2. Install Data Recorder dependencies
.venv/bin/pip install -r requirements.txt

# 3. Install Dataset Explorer backend dependencies (pinned with hashes)
.venv/bin/pip install -r requirements-explorer.lock

# 4. Install and build the Dataset Explorer frontend
npm --prefix frontend ci
npm --prefix frontend run build
```

### Running the Dataset Explorer

```bash
.venv/bin/python -B scripts/dataset_explorer.py
```

Open **http://127.0.0.1:8765/** in a local browser. Press `Ctrl+C` to shut down cleanly.

### Recording and Validating via CLI

```bash
# Check hardware and software prerequisites without recording
.venv/bin/python scripts/record_session.py check

# Record a 30-second demonstration session
.venv/bin/python scripts/record_session.py record --name session_01 --duration 30

# Validate an existing session and inspect its quality summary
.venv/bin/python scripts/record_session.py validate data/sessions/session_01
.venv/bin/python scripts/record_session.py report data/sessions/session_01
```

### Running the Test Suites

```bash
# Behavioral Cloning test suite
PYTHONPATH="$PWD/src" .venv/bin/python -B -m unittest discover -s tests/bc -v

# Data Recorder & core tests
PYTHONPATH="$PWD/src" .venv/bin/python -B -m unittest -v tests/test_*.py

# Dataset Explorer backend tests
PYTHONPATH="$PWD/src" .venv/bin/python -B -m unittest discover -s tests/explorer -v

# Dependency consistency check
.venv/bin/python -m pip check

# Frontend unit tests and Playwright E2E tests
npm --prefix frontend test
npm --prefix frontend run test:e2e
```

---

## Research Roadmap

NeuroPilot progresses strictly through evidence-based approval gates defined in [`ROADMAP.md`](ROADMAP.md):

| Stage | Milestone | Status |
| :--- | :--- | :--- |
| **E01** | Environment Setup & Hardware Audit | Completed |
| **E02** | Virtual Controller Validation in FPV Simulator (`v0.2.0`) | Completed |
| **E03** | Synchronized Data Acquisition & Validation (`v0.3.0`) | Completed |
| **E04** | Dataset Explorer, Physical Curation & Performance Optimization | Completed |
| **E05** | **Behavioral Cloning** — Session-split baselines, 5 architectures, V4/V5 studies & audit | **In Progress (`E05-I1`..`I6.2` done; `E05-I7` holdout eval pending)** |
| **E06** | **Autonomous Flight** — Closed-loop in-simulator flight evaluation & telemetry logging | Pending |
| **E07+** | **Reinforcement Learning & Evolution** — Human-in-the-loop / DAgger, RL, and optional transfer learning | Planned |

---

## Known Limitations

- **No proven closed-loop autonomous flight yet:** Stage E05 offline models (`BC-01..BC-05`) are evaluated strictly in open-loop imitation; protected holdout evaluation (`E05-I7`) and closed-loop simulator flight (`E06`) remain pending. Full reproduction of trained weights requires local access to the original flight recordings and model checkpoints not published in Git.
- **Unmeasured physical display-to-capture latency:** Timestamps reflect software capture (`CLOCK_MONOTONIC`) rather than photon-to-sensor glass latency.
- **Browser continuous replay callback drops:** In headless Chrome at 60 FPS, `requestVideoFrameCallback` can drop callbacks on jump-heavy previews without ever producing an incorrect image-to-command pairing (0 mismatches observed).
- **Catalog fast-path trade-off:** The fast catalog check verifies sizes, mtimes, and digests rather than re-hashing video files on every page load; full integrity verification is enforced at publication, curation, and training consumption (`iter_eligible_frames`).
- **Capture scope:** `x11grab` records the entire target simulator region (including any visible in-game UI or chat overlays), and window focus loss may produce duplicate frames.
- **Controller mapping:** Calibrated for the ThrustMaster XB1; other controllers require updating [`configs/recorder_default.json`](configs/recorder_default.json) and re-validating.
- **Force Feedback semantics:** Logs `EV_FF` command occurrences only; does not infer vibration intensity, duration, or collision events.

---

## Author

**Felipe Sembay**  
Repository: [github.com/felipesembay/Neuropilot](https://github.com/felipesembay/Neuropilot)

### Technical Documentation

- [SPEC.md](SPEC.md) — Official project specification, scope, and evaluation criteria
- [ROADMAP.md](ROADMAP.md) — Stage-gated roadmap and approval requirements
- [DATASET.md](DATASET.md) — Formal hybrid dataset contract (schemas `1.0`–`1.5`)
- [docs/behavioral_cloning/bc01_v5_results.md](docs/behavioral_cloning/bc01_v5_results.md) — Consolidated BC-01 V5 scientific results (with Rev. `v2.1` overfitting diagnostics)
- [docs/behavioral_cloning/inference_contract.md](docs/behavioral_cloning/inference_contract.md) — Formal physical command inference contract for Stage E06
- [docs/behavioral_cloning/experiment_inventory.md](docs/behavioral_cloning/experiment_inventory.md) — Complete inventory of all 20 BC runs, SHA-256 digests, and local vs published artifacts
- [docs/explorer_performance_report.md](docs/explorer_performance_report.md) — E4-PERF profiling and benchmark report
- [docs/auditoria_e4_i4.md](docs/auditoria_e4_i4.md) — E4-I4 physical curation and integrity audit
- [docs/data_recorder_validation.md](docs/data_recorder_validation.md) — E03 simulator acquisition validation
- [docs/virtual_controller_validation.md](docs/virtual_controller_validation.md) — E02 virtual controller validation
