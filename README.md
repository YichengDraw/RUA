English | [简体中文](README.zh-CN.md)

# RUA · Universal Single-Arm Manipulation Engine

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**Drop-in, zero-calibration manipulation for any single-arm robot—beyond pick-and-place.** Feed RUA a URDF/MJCF description, noisy RGB-D frames, and joint encoders (zero simulator privileges) to execute **prehensile grasp/place**, **articulated screw-axis manipulation**, **tight-clearance compliant mating**, and **non-prehensile pushing, uprighting & tool use**, or compose all four modes live with any LLM agent.

- **M1 · Zero-Calibration Grasp/Place & 500 Hz Recovery (G1–G3)** — Online wiring & markerless camera calibration restores placement from `0% -> 92% / 80%`; 3D ESDF planning hits **88.0%** on MuJoCo (**23.7× faster** than MPLib, **3.9× gentler** than top-down) and **85.0%** on ManiSkill 3.0; live recovery recovers **40/40 (100%)** disturbances in **50–200 ms** (`0` false alarms).
- **M2 · Online Screw-Axis Articulation (G5)** — Identifies unknown 1-DoF prismatic/revolute joints from RGB-D + encoder probing with **30/30 (100%)** type accuracy (`0.02°–0.06°` axis error on doors/valves), reaching **28/30 (93.3%)** across Panda & XArm7 (**15/15 = 100%** on XArm7; hinged doors **8/10 = 80%** vs `1/10 = 10%` blind pull, **+70 pp**).
- **M3 · Tight-Clearance Compliant Mating (G6)** — Guarded touchdown + Archimedean spiral search + compliant relaxation + wedge backoff seats 1.5 mm clearance pegs under noisy D435 at **7/10 (70.0%)** vs `1/10 (10.0%)` open-loop (**+60 pp**), with XArm7 hitting **5/5 (100%)** (`45.0 mm` depth, `0.8 mm` radial error, `0.0°` tilt vs `0/5`).
- **M4 · Non-Prehensile Manipulation & Chained LLM Agents (G7–G8)** — Closed-loop planar pushing hits **5/5 (100%)** vs `0/5` open-loop on 15 cm ungraspable slabs, uprighting hits **4/5 (80%, `0.00°` tilt)**, ManiSkill 3.0 hits `PullCube 80% / PushCube 60% / PokeCube 40%`; live **Codex `gpt-6.2-sol`** composes 4-stage cross-mode workshop tasks **5/5 (100%)** first-shot (`0` errors) and matches the oracle's physical completion (**2/5 = 40%**, Stages 1–3 up to **5/5**).

[Quickstart](#5-minute-quickstart) · [Holdout Results](#verified-holdout-results) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

## Visual Showcase (`v0.3.0`)

All clips run live 500 Hz MuJoCo physics with noisy D435 RGB-D and pass independent post-settle physical audits (full 20 fps MP4 videos are attached to the [`v0.3.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v0.3.0)).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/articulated_screw.png" alt="Online screw-axis identification opening drawer, hinged door, and rotary valve" width="100%"><br>
      <strong>M2 · Online screw-axis articulation.</strong> Panda opens a drawer (<code>177 mm</code>) and hinged door (<code>68.5°</code>, <code>0.08°</code> axis err); XArm7 turns a valve (<code>103.1°</code>, <code>0.03°</code> err) — 3/3 passed.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/tight_mating.png" alt="Panda and XArm7 inserting 1.5 mm clearance peg using spiral search" width="100%"><br>
      <strong>M3 · 1.5 mm tight-clearance mating.</strong> Guarded touchdown + Archimedean spiral search seats pegs on Panda and XArm7 to <code>45 mm</code> depth and <code>0.0°</code> tilt under D435 noise (2/2 passed).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/nonprehensile_modes.png" alt="Closed-loop pushing an ungraspable 15 cm slab and uprighting a fallen peg" width="100%"><br>
      <strong>M4 · Non-prehensile push &amp; uprighting.</strong> Closed-loop visual-servoing pushes a 15 cm ungraspable slab to the pad, then pivots a fallen peg vertical to <code>0.00°</code> tilt (<code>12.3 N</code> peak, 2/2 passed).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/chained_workshop_agent.png" alt="Four-stage chained workshop: open drawer, grasp peg, spiral-mate into socket, close drawer" width="100%"><br>
      <strong>G8 · 4-stage cross-mode workshop.</strong> One bounded DSL program opens the drawer (<code>176 mm</code>), senses and grasps the red peg, spiral-mates it (<code>44 mm</code>, <code>1.4 mm</code> rad, <code>0.0°</code> tilt), and closes the drawer to <code>0 mm</code>.
    </td>
  </tr>
</table>

<details>
<summary>Core Grasp &amp; Place + 500 Hz Live Recovery Showcase (<code>v0.2</code>)</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/cross_embodiment.png" alt="Four arms at different stages of a tabletop transfer" width="100%"><br>
      <strong>Four hands, one engine.</strong> Panda, XArm7, Sawyer, and 3-finger Jaco all pass the physical audit (4/4).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/shelf_6dof.png" alt="Panda approaches the cylinder from the side and reaches into a shelf" width="100%"><br>
      <strong>6-DoF side grasp under a ceiling.</strong> Panda places the cylinder on the middle shelf (<code>18.95 N</code> peak).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/clutter_esdf.png" alt="Panda transports a red box across a divider" width="100%"><br>
      <strong>3D ESDF over a 22 cm divider.</strong> Collision-free arm + held-object transport from noisy depth alone.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/live_recovery.png" alt="Drop injected at 2.30 s, detected at 2.35 s, recovered by the final frame" width="100%"><br>
      <strong>50 ms mid-air drop recovery.</strong> Drop injected at 2.30 s, detected at 2.35 s, re-grasped and placed stably (<code>15.44 N</code> peak).
    </td>
  </tr>
</table>

</details>

## Verified Holdout Results

Every metric comes from sealed runs on untouched holdout seeds (`100–119` / `200–209`) audited externally at 500 Hz (MuJoCo) or native task checks (ManiSkill 3.0), with full tables, failure modes, and canonical SHA-256 receipts in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Universal Manipulation Modes (`G5–G8`, `v0.3.0`, seeds `100–104`)

| Benchmark | RUA (`v0.3.0`) | Ablation / Baseline | Key Physical Precision |
| --- | --- | --- | --- |
| **G5 · Articulation** (60 eps, Panda & XArm7) | **28/30 (93.3%)** · XArm7 **15/15 (100%)** · Panda **13/15 (86.7%)** | Blind pull **19/30 (63.3%)** · Doors **1/10 (10%)** vs RUA **8/10 (80%)** | **30/30 (100%)** joint-type ID; **`0.02°–0.06°`** door/valve axis err; XArm7 door force `340.7 -> 207.2 N` |
| **G5 · Zero-Shot 6-DoF YAM** (12 eps) | Drawer **2/3** · Door **1/3** (`0.009°` axis err) | Blind pull Drawer 2/3 · Door **0/3** | Zero-shot 6-DoF transfer without tuning |
| **G6 · Tight Mating · MuJoCo** (20 eps, 1.5 mm) | **7/10 (70.0%)** · XArm7 **5/5 (100%)** · Panda **2/5 (40%)** | Open-loop direct **1/10 (10.0%)** (XArm7 **0/5**) | XArm7: **`45.0 mm`** depth, **`0.8 mm`** radial err, **`0.0°`** tilt |
| **G6 · Tight Mating · ManiSkill 3.0** (20 eps) | `PegInsertionSide` **0/5** · `PlugCharger` **0/5** (searches 17 / 75 spiral pts) | Open-loop **0/5** · **0/5** (`blocked_at_entry`) | Open frontier: 100/200-tick horizon too short for 0.5 mm side search |
| **G7 · Non-Prehensile · MuJoCo** (20 eps) | Push **5/5 (100%)** · Upright **4/5 (80%)** · L-Hook **0/5** | Open-loop push **0/5 (0%)** | **+100 pp** on 15 cm slab; `0.00°` tilt on passing upright trials |
| **G7 · Non-Prehensile · ManiSkill 3.0** (30 eps) | `PullCube` **4/5 (80%)** · `PushCube` **3/5 (60%)** · `PokeCube` **2/5 (40%)** | `PullCubeTool` / `LiftPegUpright` / `PushT` **0/5** | Zero-privilege tool-tip frame (`PokeCube`) & closed-loop push/pull |
| **G8 · 4-Stage Chained Workshop** (15 eps) | Mock: S1–S3 **5/5 (100%)**, Full 4/4 **2/5 (40%)**<br>**Codex `gpt-6.2-sol`**: Comp **5/5 (100%)**, Full **2/5 (40%)** (`13.09 s`)<br>**DSH `deepseek-flash`**: `0 ProgramError`, Full **1/5 (20%)** (`23.97 s`) | 0 execution errors across all 15 live episodes | Seated pegs reach **`44.0 mm`** depth, **`0.2–1.4 mm`** radial err, **`0.0°`** tilt; Stage 4 close reach is main bottleneck |

### Core Grasp/Place & Self-Healing Agents (`G1–G4`)

| Benchmark | RUA | Baseline / Ablation | Speed & Force Advantage |
| --- | --- | --- | --- |
| **G1 · 5 Morphologies** (125 eps) | Nominal **92%** · Wiring **92%** · Camera **80%** | Uncalibrated **0%** / **0%** | Wiring peak force `8869 N -> 21.5 N` |
| **G1 · 10 Robots** (100 eps) | Nominal / Wiring / Camera each **45%** (9/20) | Uncalibrated **0%** / **0%** | Exposes 5 upstream MJCF limits honestly |
| **G2 · MuJoCo** (100 eps) | **88.0%** (22/25) | MPLib 0.1.1 **84.0%** · Top-down A **44.0%** | **23.7× faster** planning (`58.2` vs `1379.7 ms`), **3.9× gentler** (`46.7` vs `181.0 N`) |
| **G2 · ManiSkill 3.0** (160 eps) | **85.0%** (34/40: PickCube 10/10, Stack 10/10, YCB 14/20) | MPLib **85.0%** · A **72.5%** | **6.1× faster** planning (`4.6` vs `28.0 ms`) across 16 unseen YCB shapes |
| **G3 · Live Recovery** (150 eps) | Recovery ON **40/40 (100%)** · **50–200 ms** detect | Recovery OFF **0/40** · Open-loop **0/40** | **0** false alarms (30 nominal), peak force `204.4 N -> 19.2 N` |
| **G4 · Self-Healing LLM Agents** | Codex `gpt-6.2-sol` **6/6 (100%)** (`8.28 s`) · DeepSeek/DSH **14/15 (93.3%)** | Without v0.2.1 repair **9/15 (60.0%)** (`5 ProgramError`) | **+33.3 pp** · **0/30 `ProgramError`** · 3/3 (100%) 1-shot compiler repairs |

## 5-Minute Quickstart

### 1. Offline Agent Demo (NumPy-only, zero credentials)

```sh
pip install -e .
python examples/quickstart_agent.py
```

### 2. Universal Manipulation in MuJoCo (`M1–M4`)

```sh
pip install -e '.[mujoco]'
python examples/quickstart_mujoco.py
```

```python
from contextlib import closing
from rua import UniversalManipulationEngine
from rua.morphology import MorphologyAnalyzer
from rua.sim import MuJoCoHAL

arm = MorphologyAnalyzer.from_mjcf("path/to/panda.xml")[0]
with closing(MuJoCoHAL(
    "path/to/panda.xml", scene_type="articulated_door", noise="realsense_d435", seed=0
)) as hal:
    hal.reset()
    engine = UniversalManipulationEngine(hal, arm)

    # M1: pick_and_place("red box", target_xy=[0.38, 0.22])
    # M2: online screw-axis identification & compliant tracking
    trace = engine.articulate("handle", target_displacement=0.18, mode="auto")
    # M3: engine.mate("red", "socket", target_depth_m=0.032)
    # M4: engine.push_object("blue", target_xy=[0.55, 0.12]) / engine.upright_object("green")
print(trace.success, trace.joint_type, trace.axis_estimate)
```

### 3. Live Cross-Mode Agent Composition (`compile_retries=1`)

```python
from rua import Session
from rua.providers import CodexCLIProvider, MockProvider, OpenAICompatibleProvider

plan = """
sense()
articulate("handle", target_mm=180)
sense()
grasp("red", squeeze_mm=3)
mate("socket", search_radius_mm=15, depth_mm=32)
articulate("handle", target_mm=-180)
"""
# engine.registry() exposes all 11 manipulation primitives + EventPolicy hooks;
# compile_retries=1 feeds line-numbered compiler diagnostics back off the HAL thread.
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
    H["RobotHAL<br/>(Noisy RGB-D + Encoders)"] --> M["Morphology &<br/>Online Calibration"]
    M --> V["Perception & 3D ESDF<br/>+ 500 Hz Recovery"]
    V --> E["UniversalManipulationEngine<br/>M1 Grasp/Place · M2 Screw-ID<br/>M3 Spiral Mate · M4 Push/Tool"]
    E --> A["Bounded 11-Primitive DSL<br/>+ Self-Healing LLM Agent"]
```

- **Zero Privilege** — Ground-truth object poses, masks, joint axes, and contacts never enter any controller; [the AST firewall](tests/unit/test_hygiene.py) enforces strict two-zone dependencies (`rua` core requires only stdlib + NumPy).
- **Two Clocks** — 500 Hz physics and local recovery stay live on the HAL thread while LLM planning and compiler-guided repair run asynchronously off-HAL.

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks & Reproduction](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md) · [Apache-2.0 License](LICENSE)
