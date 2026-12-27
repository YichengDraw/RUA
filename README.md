English | [简体中文](README.zh-CN.md)

# RUA · Universal Single- & Dual-Arm Manipulation Engine

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.2.0](https://img.shields.io/badge/Release-v1.2.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.2.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**Drop-in, zero-calibration manipulation for any single- or dual-arm robot.** Feed RUA a URDF/MJCF description, noisy RGB-D frames, and joint encoders (zero simulator privileges) to execute **prehensile grasp/place (M1)**, **online screw-axis articulation (M2)**, **tight-clearance compliant mating (M3)**, **non-prehensile pushing, uprighting & tool use (M4)**, and **coordinated dual-arm bimanual manipulation (M5)**—complete with **closed-loop multi-turn LLM replanning**, **open-vocabulary VFM grounding**, and an **offline HTML5 Studio receipt inspector**.

- **M5 · Dual-Arm Bimanual Jumps to 80.0% (G9, `v1.2.0`)** — Elevated-hover ESDF transit, minimal-tilt sub-arc carry, counterbore spiral resumption, and quantile-trimmed dense peg yaw lift untouched holdout (`seeds 500–504`, 60 eps) to **24/30 (80.0%, +16.7 pp vs `v1.1.0`, +30.0 pp vs `v1.0.0`)** vs **4/30 (13.3%)** single-arm (**+66.7 pp**, `0` inter-arm collisions): **`dual_carry` hits 10/10 (100.0%)** across BOTH `Dual-Panda` and `Dual-XArm7` (`0.00°` tilt), **`handoff` hits 9/10 (90.0%, `Dual-XArm7 5/5`)**, and **`Dual-XArm7 stabilized_insert` climbs to `3/5 (60%)`** while cutting socket drift **-75%** (`25.2 -> 6.4 mm`).
- **M4 · Non-Prehensile & Tool-Use Breakthrough (G7, `v1.2.0`)** — High-clearance fast `flat_pull` settling, secondary-axis tail-occluded L-hook fitting, cantilever-droop self-masking, and low-resolution sparse-scene fallback lift **G7 MuJoCo to 14/15 (93.3%, +20.0 pp vs `v1.1.0`)** (`push 5/5`, `upright 5/5`, **`L-hook` doubled `40% -> 80%`**) and **G7 ManiSkill to 15/30 (50.0%, +16.7 pp vs `v1.1.0`)** (`PushCube-v1 5/5`, `PullCube-v1 5/5`, `LiftPegUpright-v1 2/5`, plus the **first-ever sealed holdout pass on `PullCubeTool-v1`**).
- **M3 · Tendon-Safe Tight Mating & Live 4-Stage Workshop (G6, G8, `v1.2.0`)** — Unloaded spiral transfer lifts, compliant rim-threshold tuning, and anchored jaw-collapse guards double **`G6-MJ Panda` `40% -> 80% (4/5)`** (`G6-MJ` overall **8/10 = 80.0%**, `45.0 mm` depth, `0.91 mm` radial err) and double **`G8` live Codex `gpt-6.2-sol` `33.3% -> 66.7% (2/3)`** alongside **DSH `deepseek-flash` `2/3 (66.7%)`** (`4/6 = 66.7%` live LLM combined, `44.0 mm` depth, `0.00 mm` closed drawer).
- **Core Mastery, Zero-Shot `IIWA` & Offline Studio (G1–G5, G10–G11)** — `G1` **`IIWA` climbs to 8/9 (88.9%)** (`Panda/XArm7/Sawyer/i2rt_yam 9/9 = 100%`, 6 working arms `49/54 = 90.7%`); `G2` MuJoCo clutter **24/25 (96.0%)** & ManiSkill **9/10 (90.0%)**; `G3` 500 Hz recovery **19/20 (95.0%)** vs `0/20`; `G4` live DX **33/33 (100%)**; `G5` articulation **34/45 (75.6%, `XArm7 15/15`)** vs `21/45` blind; `G10` agentic **20/22 (90.9%, `Codex 6/6 = 100%`)**; `G11` CLIP VFM **+16.7 pp** YCB top-1 (`53.3% -> 70.0%`) / **+10.0 pp** pick; `rua studio` exports zero-external-link SHA-256 HTML5 reports.

[Quickstart](#5-minute-quickstart) · [Holdout Results](#verified-holdout-results-v120) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

## Visual Showcase (`v1.2.0` & `v1.0.0`)

All clips run live 500 Hz MuJoCo physics with noisy RealSense D435 RGB-D on dev seeds (never holdout seeds) and pass independent post-settle physical audits. Full 20 fps H.264 MP4 videos and the interactive offline `rua_v12_studio.html` report (20/20 SHA-256 verified) are attached to the [`v1.2.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.2.0).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/dual_xarm7_breakthrough_v12.png" alt="Dual-XArm7 elevated-hover rigid bar carry over a 12 cm divider and counterbore spiral-resumption stabilized insertion" width="100%"><br>
      <strong><code>v1.2.0</code> · Dual-XArm7 Carry &amp; Counterbore Mating.</strong> Elevated-hover ESDF routing carries the bar cleanly over the 12 cm divider (<code>3.5 mm</code> err, <code>0.0°</code> tilt), and counterbore spiral resumption locates the offset inner bore under a stepped mouth (<code>54 mm</code> depth, <code>1.2 mm</code> rad) — 2/2 passed.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/workshop_mating_v12.png" alt="Four-stage chained workshop: open drawer, grasp peg, progressive light-probe spiral mate, close drawer" width="100%"><br>
      <strong><code>v1.2.0</code> · 4-Stage Chained Workshop.</strong> Progressive light-probe spiral mating with anchored jaw-collapse detection opens the drawer (<code>176 mm</code>), extracts the red peg, seats it <code>44 mm</code> deep into the 1.5 mm socket, and closes the drawer cleanly (<code>63.6 N</code> peak) — live LLMs hit <strong>4/6 (66.7%)</strong> on holdout.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/agentic_surprise_v10.png" alt="Panda detecting a surprise blocker and replanning across two turns to clear the pad and place the target" width="100%"><br>
      <strong>G10 · Closed-loop agentic replanning.</strong> Panda detects an unexpected obstacle on the primary target zone via structured zero-privilege scene diffs and replans across 2 turns to clear the pad and place the red box (<code>8.3 mm</code> err, <code>26.0 N</code> peak).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/nonprehensile_tool_v10.png" alt="L-hook tool pull, 15 cm slab closed-loop push, and fallen-peg uprighting" width="100%"><br>
      <strong>M4 · Non-prehensile pushing, uprighting &amp; L-hook tool.</strong> L-hook pull, 15 cm ungraspable slab push, and fallen-peg uprighting reach <strong>14/15 (93.3%)</strong> in MuJoCo and <strong>15/30 (50.0%)</strong> in ManiSkill on <code>v1.2.0</code> holdout.
    </td>
  </tr>
</table>

<details>
<summary>Articulation, Tight Mating, Core Grasp/Place &amp; Live Recovery Showcases (<code>v0.2–v0.3</code>)</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/articulated_screw.png" alt="Online screw-axis identification opening drawer, hinged door, and rotary valve" width="100%"><br>
      <strong>M2 · Online screw-axis articulation.</strong> Panda opens a drawer (<code>177 mm</code>) and hinged door (<code>68.5°</code>); XArm7 turns a valve (<code>103.1°</code>) — 3/3 passed.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/tight_mating.png" alt="Panda and XArm7 inserting 1.5 mm clearance peg using spiral search" width="100%"><br>
      <strong>M3 · 1.5 mm tight-clearance mating.</strong> Guarded touchdown + Archimedean spiral search seats pegs on Panda and XArm7 to <code>45 mm</code> depth and <code>0.0°</code> tilt (2/2 passed).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/cross_embodiment.png" alt="Four arms at different stages of a tabletop transfer" width="100%"><br>
      <strong>Four hands, one engine.</strong> Panda, XArm7, Sawyer, and 3-finger Jaco all pass the physical audit (4/4).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/live_recovery.png" alt="Drop injected at 2.30 s, detected at 2.35 s, recovered by the final frame" width="100%"><br>
      <strong>50 ms mid-air drop recovery.</strong> Drop injected at 2.30 s, detected at 2.35 s, re-grasped and placed stably (<code>15.44 N</code> peak).
    </td>
  </tr>
</table>

</details>

## Verified Holdout Results (`v1.2.0`)

Every `v1.2.0` metric comes from **brand-new, untouched sealed holdout seeds (`500–504` / `500–502`, 754 episodes across 20 SHA-256-verified receipts)** evaluated on the frozen `v1.2.0` core (`4435af6`) and audited externally at 500 Hz (MuJoCo) or native task checks (ManiSkill 3.0). The interactive offline `rua_v12_studio.html` report and showcase MP4s are attached to Release [`v1.2.0`](https://github.com/YichengDraw/RUA/releases/tag/v1.2.0); full `v1.1.0` (`400–404`), `v1.0.0` (`300–304`), `v0.2–v0.3` historical runs, honest failure analyses, and canonical SHA-256 ledgers live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### `v1.2.0` Frontier Gauntlets (`G9–G11`, seeds `500–504` / `500–502`)

| Benchmark | RUA (`v1.2.0`) | Paired Baseline / Ablation | Key Physical & Semantic Signal |
| --- | --- | --- | --- |
| **G9 · Dual-Arm Bimanual** (60 eps, `Dual-Panda` & `Dual-XArm7`, 500 Hz) | **24/30 (80.0%, +16.7 pp vs `v1.1`)** · Handoff **9/10 (90%, `XArm7 5/5`)** · Dual-carry **10/10 (100%, BOTH cells)** · Stabilized insert **5/10 (50%, `XArm7 3/5`)** | Single-arm **4/30 (13.3%)** (Handoff `0/10`, Carry `0/10`, Unassisted `4/10`) | **+66.7 pp** overall, **`0` inter-arm collisions**; `dual_carry` **`0.00°` tilt** on both cells (`3.8–13.0 mm` err); stabilized insert cuts socket drift **-74.6%** (`25.2 -> 6.4 mm`) & XArm7 tilt **`0.02°`** |
| **G10 · Agentic Surprise Workshop** (44 eps, Mock + Live LLMs, 500 Hz) | **Codex `gpt-6.2-sol`** **6/6 (100%)** (`5.3 mm` err)<br>Mock **9/10 (90.0%)** (`two_zone 5/5`)<br>**DSH `deepseek-flash`** **5/6 (83.3%)** (`two_zone 3/3`) | Single-shot: Mock **0/10 (0%)** · `gpt-6.2-sol` **6/6 (100%)** · `deepseek-flash` **4/6 (66.7%)** | **20/22 (90.9%)** across all 3 providers vs **10/22 (45.5%)** single-shot (**+45.5 pp**); 1 `BudgetExceeded` on `DSH s500` honestly reported |
| **G11 · Open-Vocab VFM Grounding** (96 paired queries, CLIP ViT-B/32) | YCB clutter: Top-1 **21/30 (70.0%)**, Pick **10/30 (33.3%)**, err **`137.6 mm`**<br>MuJoCo relational: **15/18 (83.3%)**, err `41.6 mm` | Geometry-only: YCB Top-1 **16/30 (53.3%)**, Pick **7/30 (23.3%)**, err `180.1 mm`<br>MuJoCo relational: **14/18 (77.8%)**, err `43.2 mm` | **+16.7 pp** YCB top-1, **-23.6%** centroid err, **+10.0 pp** closed-loop pick, **+5.6 pp** on MuJoCo relational |

### Core & Universal Single-Arm Gauntlets (`G1–G8`, fresh seeds `500–504` / `500–502`)

| Benchmark | RUA (`v1.2.0`) | Paired Baseline / Ablation | Precision, Speed & Honest Limits |
| --- | --- | --- | --- |
| **G1 · Cross-Embodiment** (150 eps, 10 robots × seeds `500–502`) | **6 working arms 49/54 (90.7%)** (**`IIWA 8/9 = 88.9%`**, `Panda/XArm7/Sawyer/i2rt_yam 9/9 = 100%`, `Jaco 5/9`)<br>All 10 arms: `17/30 / 17/30 / 16/30` (`Kinova3 Wir+ 1/3`) | Uncalibrated: Wiring `0/30 (0%)` (1 `UR5e` QACC drift err), Camera `5/30 (16.7%)` | `0` errors across all 90 nominal/calibrated runs; camera err `0.30° / 5.84 mm`; 4 upstream MJCF limits honestly disclosed |
| **G2 · Clutter & Native Tasks** (140 eps, seeds `500–504`) | MuJoCo **24/25 (96.0%, +8.0 pp vs `v1.1`)** (`tabletop/clutter/divider/shelf 5/5`, `bin 4/5`)<br>ManiSkill **9/10 (90.0%)**: `PickCube 5/5 (100%)`, `StackCube 4/5 (80%)` | MuJoCo Top-down A **12/25 (48.0%)** (`164.7 N`) · Joint-RRT B **22/25 (88.0%)** · ManiSkill A `7/10`, Oracle C `9/10` | **+48.0 pp** & **2.8× gentler** (`58.0 vs 164.7 N`) vs top-down; ManiSkill **`8.0 mm`** err vs `80.2 mm` top-down (**10× tighter**) |
| **G3 · Live 500 Hz Recovery** (40 eps, 4 disturbances, seeds `500–504`) | Recovery ON **19/20 (95.0%)** (`drop / knock / bump` **5/5**, `rewire 4/5`) | Recovery OFF **0/20 (0.0%)** | **`26.4 vs 473.5 mm`** XY err, **4.3× gentler** peak force (`46.3 vs 200.5 N`), `0` errors |
| **G4 · Self-Healing Agent DX** (seeds `500–504` / `500–502`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` execution errors, `0` `ProgramError` across all 33 episodes | Live mean ready **`11.59 s`** (`gpt-6.2-sol`) / **`21.07 s`** (`deepseek-flash`) |
| **G5 · Screw-Axis Articulation** (90 eps, Panda, XArm7 & YAM) | **All 3 robots 34/45 (75.6%)** · **`XArm7 15/15 (100%)`**, `Panda 12/15`, 6-DoF `i2rt_yam` drawer **5/5 (100%)**, door `2/5` | Blind pull: **21/45 (46.7%)** · Doors **1/15 (6.7%)** vs RUA **9/15 (60.0%)** | **+28.9 pp** overall, **+53.3 pp** on hinged doors; `0` errors across all 90 episodes |
| **G6 · Tight-Clearance Mating** (40 eps, 1.5 mm & ManiSkill) | MuJoCo **8/10 (80.0%, +10.0 pp vs `v1.1`)** (**`Panda` doubled `2/5 -> 4/5 = 80%`**, `XArm7 4/5 = 80%`) · ManiSkill `0/10` | MuJoCo open-loop **3/10 (30.0%)** (`Panda 0/5`, `XArm7 3/5`) · ManiSkill `0/10` | **+50.0 pp** overall (`+80 pp` on Panda; `45.0 mm` depth, `0.91 mm` rad, `0` jaw-spread); `PlugCharger` `2/5` on dev, `0/5` on holdout horizon |
| **G7 · Non-Prehensile & Tools** (50 eps, MuJoCo & ManiSkill) | MuJoCo **14/15 (93.3%, +20.0 pp vs `v1.1`)** (`push 5/5`, `upright 5/5`, **`L-hook` doubled `4/5`**)<br>ManiSkill **15/30 (50.0%, +16.7 pp vs `v1.1`)** (`PushCube 5/5`, `PullCube 5/5`, `PokeCube 2/5`, `LiftPegUpright 2/5`, **`PullCubeTool 1/5`**) | MuJoCo open-loop push **0/5 (0%)** (`215.4 mm` vs `22.6 mm` err); `PushT-v1 0/5` open frontier | MuJoCo L-hook doubled (`40% -> 80%`); ManiSkill `PushCube`/`PullCube` **100%** + **first-ever sealed holdout pass on `PullCubeTool-v1`** |
| **G8 · 4-Stage Workshop Agent** (500 Hz MuJoCo, Panda) | **Codex `gpt-6.2-sol`** **2/3 (66.7%, doubled vs `v1.1`)** (comp `3/3`) · **DSH `deepseek-flash`** **2/3 (66.7%)** · Mock **1/5 (20.0%)** (comp `5/5`) | `0` execution errors across all 11 episodes (`gpt-6.2-sol` ready **`10.51 s`**, `deepseek-flash` `23.79 s`) | **Live LLMs 4/6 (66.7%, +16.7 pp vs `v1.1`)**; all passes seat **`44.0 mm`** (`1.0–1.6 mm` rad) & close drawer to **`0.00 mm`** |

## 5-Minute Quickstart

### 1. Offline Agent Demo (NumPy-only, zero credentials)

```sh
pip install -e .
python examples/quickstart_agent.py
```

### 2. Single-Arm Universal Manipulation (`M1–M4`) & Open-Vocab VFM Grounding

```sh
pip install -e '.[mujoco]'          # add '.[mujoco,vfm]' for CLIP/SigLIP grounding
python examples/quickstart_mujoco.py
```

```python
from contextlib import closing
from rua import UniversalManipulationEngine
from rua.morphology import MorphologyAnalyzer
from rua.perception import OpenVocabGrounder
from rua.sim import MuJoCoHAL

arm = MorphologyAnalyzer.from_mjcf("path/to/panda.xml")[0]
with closing(MuJoCoHAL(
    "path/to/panda.xml", scene_type="articulated_door", noise="realsense_d435", seed=0
)) as hal:
    hal.reset()
    engine = UniversalManipulationEngine(
        hal, arm, grounder=OpenVocabGrounder(vfm_model="openai/clip-vit-base-patch32")
    )
    # M1: engine.pick_and_place("mustard bottle", target_xy=[0.38, 0.22])
    # M2: online screw-axis identification & compliant tracking
    trace = engine.articulate("handle", target_displacement=0.18, mode="auto")
    # M3: engine.mate("red", "socket", target_depth_m=0.032)
    # M4: engine.push_object("blue", target_xy=[0.55, 0.12]) / engine.upright_object("green")
print(trace.success, trace.joint_type, trace.axis_estimate)
```

### 3. Coordinated Dual-Arm Bimanual Manipulation (`M5`)

```python
from contextlib import closing
from rua import BimanualCoordinator
from rua.bimanual import DualArmMuJoCoHAL
from rua.morphology import MorphologyAnalyzer

arm = MorphologyAnalyzer.from_mjcf("path/to/panda.xml")[0]
with closing(DualArmMuJoCoHAL(
    "path/to/panda.xml", scene_type="bimanual_dual_carry", noise="realsense_d435", seed=0
)) as hal:
    hal.reset()
    coord = BimanualCoordinator(hal, [arm, arm])
    # Supports coord.handoff(...), coord.dual_carry(...), and coord.stabilize_and_insert(...)
    result = coord.dual_carry("red bar", target_xy=[0.46, 0.0])
print(result.success, result.min_inter_arm_clearance_m)
```

### 4. Closed-Loop Multi-Turn Agentic Session & Offline Studio Inspector

```python
from rua import AgenticSession, Session
from rua.providers import CodexCLIProvider, MockProvider, OpenAICompatibleProvider

# Single-shot / event-driven bounded DSL with compile_retries=1:
#   Session(provider=CodexCLIProvider(), hal=hal, compile_retries=1)
# Multi-turn observe -> plan -> execute -> verify -> replan over zero-privilege scene diffs:
#   AgenticSession(engine=engine, provider=provider, max_turns=4).run("Place the red box on zone A")
```

Inspect any folder of sealed JSON receipts offline—with client-side SHA-256 verification, 3D trajectories, and multi-turn agentic diffs:

```sh
rua studio path/to/receipts/ --export rua_studio_report.html
```

| Provider | Configuration |
| --- | --- |
| `OpenAICompatibleProvider()` | Set `RUA_BASE_URL` (versioned API root), `RUA_MODEL`, and `RUA_API_KEY` / `OPENAI_API_KEY`. |
| `CodexCLIProvider(effort="low")` | Set `RUA_CODEX_COMMAND` (stdio app-server command) and `RUA_MODEL`. |
| `MockProvider([plan, ...])` | Scripted offline plans for deterministic tests and demos. |

### 5. Plug in Real Hardware (LeRobot / ROS 2)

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
    H["Single- / Dual-Arm RobotHAL<br/>(Noisy RGB-D + Encoders)"] --> M["Morphology &<br/>Online Calibration"]
    M --> V["3D Scene + Open-Vocab VFM<br/>& 3D ESDF + 500 Hz Recovery"]
    V --> E["UniversalManipulationEngine (M1–M4)<br/>+ BimanualCoordinator (M5)"]
    E --> A["Bounded 11-Primitive DSL<br/>+ AgenticSession Replanning"]
    A --> S["Canonical SHA-256 Receipts<br/>+ Offline rua studio HTML5"]
```

- **Zero Privilege** — Ground-truth object poses, masks, joint axes, and contacts never enter any controller; [the AST firewall](tests/unit/test_hygiene.py) enforces strict two-zone dependencies (`rua` core requires only stdlib + NumPy across 74 Python modules).
- **Two Clocks** — 500 Hz physics and local recovery stay live on the HAL thread while LLM planning, compiler-guided repair, and multi-turn agentic replanning run asynchronously off-HAL.

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks & Reproduction](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md) · [Apache-2.0 License](LICENSE)
