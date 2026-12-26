English | [简体中文](README.zh-CN.md)

# RUA · Universal Grasp & Place Engine

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**Drop-in, zero-calibration grasp & place for any single-arm manipulator.** Feed RUA a URDF/MJCF robot description, noisy RGB-D frames, and joint encoders—with zero simulator privileges—and run it standalone or compose/amend live skills with any LLM agent.

- **Zero-Calibration Cross-Embodiment** — Online motor-wiring & markerless camera calibration recovers placement from `0% -> 92%` (wiring) and `0% -> 80%` (camera) across Panda, XArm7, Sawyer, Jaco, and YAM.
- **23.7× Faster 3D ESDF Planning** — Noisy D435 RGB-D perception + 6-DoF grasp/place hits **88.0%** on MuJoCo (`58.2 ms` vs MPLib `1379.7 ms`, **3.9× gentler** peak force than top-down) and **85.0%** on ManiSkill (`4.6 ms` vs `28.0 ms`).
- **100% Live 500 Hz Disturbance Recovery** — Detects mid-air drops, lateral knocks, camera bumps, and live motor rewiring in **50–200 ms**, recovering **40/40 (100%)** vs `0/40` without recovery (`0` false alarms, `19.2 N` vs `204.4 N`).
- **Compiler-Guided Self-Healing LLM Agents (`v0.2.1`)** — Bounded MicroPolicy DSL + live `EventPolicy` + single-transaction compile-repair loop boosts fast models on 5-seed holdout from **60.0% -> 93.3% (+33.3 pp)** with **0/30 `ProgramError`**, while keeping 500 Hz physics uninterrupted.

[Quickstart](#5-minute-quickstart) · [Holdout Results](#verified-holdout-results) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

## Visual Showcase

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/cross_embodiment.png" alt="Four arms at different stages of a tabletop transfer" width="100%"><br>
      <strong>Four hands, one engine.</strong> Panda, tendon-driven XArm7, narrow-jaw Sawyer, and 3-finger Jaco all pass the physical audit (4/4).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/shelf_6dof.png" alt="Panda approaches the cylinder from the side and reaches into a shelf" width="100%"><br>
      <strong>6-DoF side grasp under a ceiling.</strong> Panda places the cylinder on the middle shelf (peak contact 18.95 N, penetration 1.06 mm).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/clutter_esdf.png" alt="Panda transports a red box across a divider" width="100%"><br>
      <strong>3D ESDF over a 22 cm divider.</strong> Collision-free arm + held-object transport from noisy depth alone.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/live_recovery.png" alt="Drop injected at 2.30 s, detected at 2.35 s, recovered by the final frame" width="100%"><br>
      <strong>50 ms mid-air drop recovery.</strong> Drop injected at 2.30 s, detected at 2.35 s, re-grasped and placed stably (peak 15.44 N).
    </td>
  </tr>
</table>

## Verified Holdout Results

All numbers come from sealed simulation runs audited externally at 500 Hz (MuJoCo) or native task checks (ManiSkill 3.0), with full SHA-256 receipts in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Core Engine (G1–G3)

| Benchmark | RUA | Baseline / Ablation | Speed & Force Advantage |
| --- | --- | --- | --- |
| **G1 · 5 Morphologies** (125 eps) | Nominal **92%** · Wiring **92%** · Camera **80%** | Uncalibrated **0%** / **0%** | Wiring peak force `8869 N -> 21.5 N` |
| **G1 · 10 Robots** (100 eps) | Nominal / Wiring / Camera each **45%** (9/20) | Uncalibrated **0%** / **0%** | Exposes 5 upstream MJCF limits honestly |
| **G2 · MuJoCo** (100 eps) | **88.0%** (22/25) | MPLib 0.1.1 **84.0%** · Top-down A **44.0%** | **23.7× faster** planning (`58.2` vs `1379.7 ms`), **3.9× gentler** (`46.7` vs `181.0 N`) |
| **G2 · ManiSkill 3.0** (160 eps) | **85.0%** (34/40: PickCube 10/10, Stack 10/10, YCB 14/20) | MPLib **85.0%** · A **72.5%** | **6.1× faster** planning (`4.6` vs `28.0 ms`) across 16 unseen YCB shapes |
| **G3 · Live Recovery** (150 eps) | Recovery ON **40/40 (100%)** · **50–200 ms** detect | Recovery OFF **0/40** · Open-loop **0/40** | **0** false alarms (30 nominal), peak force `204.4 N -> 19.2 N` |

### Live Multi-Model LLM Agent & Compiler Self-Healing (G4)

Constrained live composition (`compose` / `amend` / `escalate`) on 500 Hz MuJoCo physics. All latencies are end-to-end from request dispatch to ready (`request_to_ready_s`), including reasoning and any repair round.

| Model & Provider | Split | Semantic OK | 500 Hz Physical | `ProgramError` | Mean Ready | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Codex CLI `gpt-6.2-sol` (high)** | 2 seeds | **6/6 (100%)** | **6/6 (100%)** | 0 | **8.28 s** | Fastest 100% live model |
| **Codex CLI `gpt-6.2-sol` (low)** | 2 seeds | **6/6 (100%)** | **6/6 (100%)** | 0 | **8.72 s** | 100% across all 3 scenarios |
| **Codex CLI `gpt-6.3-astra` (low / high)** | 2 seeds each | **12/12 (100%)** | **12/12 (100%)** | 0 | **9.46 / 9.69 s** | Baseline reference runs |
| **DeepSeek `deepseek-v4.1-flash-1017` (v0.2.0)** | 5 seeds | 10/15 (66.7%) | 9/15 (60.0%) | 5 | 13.77 s | One-shot without v0.2.1 repair |
| **DeepSeek `deepseek-v4.1-flash-1017` (v0.2.1)** | 5 seeds | **14/15 (93.3%)** | **14/15 (93.3%)** | **0** | 28.66 s | **+33.3 pp** · 3/3 (100%) 1-shot repairs |
| **DSH `deepseek-flash` (v0.2.1)** | 5 seeds | **14/15 (93.3%)** | **14/15 (93.3%)** | **0** | 20.61 s | `compose 5/5`, `amend 5/5`, 1 timeout |
| **Qwen `qwen3.8-flash` / `omni-flash`** | 2 seeds each | 5/6 · 5/6 | 6/6 · 5/6 | 0 · 0 | 43.2 / 39.8 s | Long CoT; 1 timeout on `omni-flash` |

## 5-Minute Quickstart

### 1. Offline Agent Demo (NumPy-only, zero credentials)

```sh
pip install -e .
python examples/quickstart_agent.py
```

Runs a live encoder-triggered amendment via `EventPolicy` and verifies the SHA-256 receipt offline.

### 2. Pick & Place in MuJoCo

```sh
pip install -e '.[mujoco]'
python examples/quickstart_mujoco.py
```

```python
from contextlib import closing
from examples.quickstart_mujoco import demo_xml
from rua import UniversalGraspPlaceEngine
from rua.morphology import MorphologyAnalyzer
from rua.sim import MuJoCoHAL

source = demo_xml()  # or pass your own MJCF / URDF path
arm = MorphologyAnalyzer.from_mjcf(source)[0]
with closing(MuJoCoHAL(
    source, scene_type="tabletop", noise="realsense_d435",
    table_center_xy=(0.52, 0), table_top_z=0, seed=0)) as hal:
    hal.reset()
    trace = UniversalGraspPlaceEngine(hal, arm).pick_and_place("red box", target_xy=[0.38, 0.22])
print(trace.success, trace.timings_ms)
```

### 3. Live Agent Composition with Compiler Self-Healing

```python
from rua import Session
from rua.providers import CodexCLIProvider, MockProvider, OpenAICompatibleProvider

plan = """
move_joint(index=0, delta=0.25, ticks=5)
def on_event(event, state, params):
    if event["kind"] == "amend":
        grip(width_m=event["value"], ticks=5)
"""
pending = [{"kind": "amend", "value": 0.020}]

def monitor(obs):
    if pending and obs.q[0] > 0.06:
        return pending.pop()

# compile_retries=1 feeds line-numbered AST/binding diagnostics back to the model off the HAL thread
with Session(hal="dummy", provider=MockProvider([plan]), compile_retries=1) as session:
    run = session.run(
        "Move joint 0 by 0.25 rad over 5 ticks. On amend, grip at event['value'] for 5 ticks.",
        reset=True, monitor=monitor,
        verify=lambda obs: abs(obs.gripper_width_m[0] - 0.020) < 0.003,
    )
assert run["success"] and run["events"][0]["local"]
```

| Provider | Configuration |
| --- | --- |
| `OpenAICompatibleProvider()` | Set `RUA_BASE_URL` (versioned API root), `RUA_MODEL`, and `RUA_API_KEY` / `OPENAI_API_KEY`. |
| `CodexCLIProvider(effort="low")` | Set `RUA_CODEX_COMMAND` (stdio app-server command) and `RUA_MODEL`. |
| `MockProvider([plan, ...])` | Scripted offline plans for deterministic tests and demos. |

### 4. Plug in Real Hardware (LeRobot / ROS 2)

```python
from rua import register_hal
from rua.hardware import LeRobotHAL, ROS2HAL, SafetyWatchdog

@register_hal("bench_arm")
def connect(*, joint_names, limits, robot=None, topics=None) -> SafetyWatchdog:
    opts = dict(joint_names=joint_names, safety_limits=limits)
    return LeRobotHAL(robot=robot, **opts) if robot is not None else ROS2HAL(topics=topics, **opts)
```

Both bridges inherit `SafetyWatchdog` and support entry-point plugin discovery (`[project.entry-points."rua.adapters"]`). Physical bench validation is tracked in [ROADMAP.md](ROADMAP.md).

## Architecture at a Glance

```mermaid
flowchart LR
    H["RobotHAL<br/>(Sensors + Commands)"] --> M["Morphology &<br/>Online Calibration"]
    M --> V["Noisy RGB-D Perception<br/>& 6-DoF Grasp / Place"]
    V --> P["3D ESDF Planning<br/>& Live 500 Hz Recovery"]
    P --> A["Bounded MicroPolicy DSL<br/>+ Self-Healing Agent"]
```

- **Zero Privilege** — Ground-truth object poses, masks, and contacts never enter the controller; [the AST firewall](tests/unit/test_hygiene.py) enforces strict dependency zones (`rua` core needs only stdlib + NumPy).
- **Two Clocks** — High-frequency control and local recovery stay live on the HAL thread while LLM planning and compiler-guided repair run asynchronously in a single off-HAL worker transaction.

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks & Reproduction](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md) · [Apache-2.0 License](LICENSE)
