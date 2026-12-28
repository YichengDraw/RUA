English | [简体中文](README.zh-CN.md)

# RUA · Universal Single- & Dual-Arm Manipulation Engine

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.3.0](https://img.shields.io/badge/Release-v1.3.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.3.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**Drop-in, zero-calibration manipulation for any single- or dual-arm robot.** Feed RUA a URDF/MJCF description, noisy RGB-D frames, and joint encoders (zero simulator privileges) to execute **prehensile grasp/place (M1)**, **online screw-axis articulation (M2)**, **tight-clearance compliant mating (M3)**, **non-prehensile pushing, uprighting & tool use (M4)**, and **coordinated dual-arm bimanual manipulation (M5)**—complete with **closed-loop multi-turn LLM replanning**, **open-vocabulary VFM grounding**, **`rua inspect` morphology diagnostics**, and an **offline HTML5 Studio receipt inspector**.

- **8/10 Arms Unlocked Zero-Shot via Elastic-Tendon Physics (`G1`, `v1.3.0`)** — Proportional-only clamping torque limits (preserving 100% critical damping) plus passive spring feedforward unlock Robotiq 2F-85 arms **`UR5e` (`0% -> 77.8%`, `100%` camera-calibrated)** and **`Kinova3` (`11.1% -> 44.4%`)** with **zero regressions** (`Panda / IIWA / XArm7 / Sawyer / i2rt_yam` all **9/9 = 100%**, `Jaco 8/9`). All-10-robot calibrated success climbs **+15.5 pp** (`55.6% -> 71.1%`, `0` errors; **88.9%** across the 8 physically graspable arms; `agilex_piper` & `unitree_z1` hardware limits honestly disclosed, plus split-pad sibling merging in `hand.py`).
- **First-Ever Zero-Privilege `PegInsertionSide-v1` Unlock (`G6`, `v1.3.0`)** — Unoccluded front-face RGB-D cavity localization (`refine_socket_entry_from_face_cameras`), COM-balanced full-clamp horizontal shaft pickup (eliminating `24°–42°` cantilever droop), and full-stroke in-bore regrip-and-seat past the gripper housing stop unlock ManiSkill 3.0 **`PegInsertionSide-v1` `0% -> 40.0% (2/5)`** on untouched seeds `600–604` while **`G6-MJ Panda` hits `5/5 (100%)`** (`G6-MJ 7/10 = 70%` vs `0/10` open-loop).
- **M5 Bimanual Hits 90.0%, M4 ManiSkill Hits 60.0% & 100% Core Sweeps (`G3–G5, G7, G9–G11`, `v1.3.0`)** — `G9` dual-arm reaches an all-time record **27/30 (90.0%, +10.0 pp vs `v1.2.0`)** vs `3/30` single-arm (**+80.0 pp**, `0` collisions: **`handoff 10/10 = 100%`**, **`dual_carry 10/10 = 100%` at `0.00°` tilt**, **`stabilized_insert 7/10 = 70%`**, drift `-69.1%`); `G7-MS` reaches a record **18/30 (60.0%, +10.0 pp)** (`PushCube/PullCube 5/5`, `PokeCube 4/5`, `PullCubeTool 2/5`); **`G3` recovery 20/20 (100%)**, **`G4` DX 33/33 (100%)**, **`G10` agentic 22/22 (100%)** across Mock, Codex `gpt-6.2-sol`, & DSH `deepseek-flash` vs `4/22 (18.2%)` single-shot (**+81.8 pp**); **`G5` 36/45 (80.0%, doors +66.7 pp)**; `G11` CLIP VFM **+10.0 pp** YCB top-1 / **+13.3 pp** pick; new **`rua inspect <robot.xml|.urdf> [--json]`** CLI.

[Quickstart](#5-minute-quickstart) · [Holdout Results](#verified-holdout-results-v130) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

## Visual Showcase (`v1.3.0` & `v1.2.0`)

All clips run live 500 Hz MuJoCo or native ManiSkill 3.0 physics with noisy RealSense D435 RGB-D on dev seeds (never holdout seeds) and pass independent post-settle or native audits. Full H.264 MP4 videos and the interactive offline `rua_v13_studio.html` report (20/20 SHA-256 verified, 0 external links) are attached to the [`v1.3.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.3.0).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/ur5e_kinova3_2f85_v13.png" alt="Newly unlocked UR5e 6-DoF and Kinova3 7-DoF arms with Robotiq 2F-85 grippers completing tabletop pick-and-place" width="100%"><br>
      <strong><code>v1.3.0</code> · Newly Unlocked <code>UR5e</code> &amp; <code>Kinova3</code> (Robotiq 2F-85).</strong> Proportional-only clamping torque cap with critical damping &amp; passive spring compensation unlocks both 4-bar elastic-tendon arms zero-shot (<strong>8/10 arms</strong>, all-10 calibrated <strong>+15.5 pp</strong>, <code>UR5e 7/9</code>, <code>Kinova3 4/9</code>) — 2/2 passed.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/peg_insertion_side_regrip_v13.png" alt="Panda solving ManiSkill 3.0 PegInsertionSide-v1 zero-privilege via front-face cavity localization and in-bore regrip" width="100%"><br>
      <strong><code>v1.3.0</code> · Zero-Privilege <code>PegInsertionSide-v1</code> &amp; In-Bore Regrip.</strong> Front-face RGB-D cavity localization, COM-balanced pickup (0° droop), and full-stroke in-bore regrip onto the exposed tail drive the peg home at tick 98 (<code>head_x=-12.2 mm</code>) — unlocking <strong>40.0% (2/5)</strong> on untouched holdout.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/dual_xarm7_breakthrough_v12.png" alt="Dual-XArm7 elevated-hover rigid bar carry over a 12 cm divider and counterbore spiral-resumption stabilized insertion" width="100%"><br>
      <strong>M5 · Dual-Arm Bimanual (90.0% on <code>v1.3.0</code> Holdout).</strong> Elevated-hover ESDF routing and counterbore spiral resumption hit <strong>27/30 (90.0%)</strong> vs <code>3/30</code> single-arm (<strong>10/10 handoff</strong>, <strong>10/10 dual-carry at 0.00° tilt</strong>, <strong>7/10 stabilized insert</strong>, <code>0</code> collisions).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/workshop_mating_v12.png" alt="Four-stage chained workshop: open drawer, grasp peg, progressive light-probe spiral mate, close drawer" width="100%"><br>
      <strong>G8 · 4-Stage Chained Workshop.</strong> Open drawer → extract red peg → 1.5 mm spiral mate → close drawer in one bounded DSL session — live Codex <code>gpt-6.2-sol</code> hits <strong>2/3 (66.7%, 100% composition)</strong> and Mock doubles to <strong>2/5 (40.0%)</strong> on <code>v1.3.0</code> holdout.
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

## Verified Holdout Results (`v1.3.0`)

Every `v1.3.0` metric comes from **brand-new, untouched sealed holdout seeds (`600–604` / `600–602`, 754 episodes across 20 SHA-256-verified receipts)** evaluated on the frozen `v1.3.0` core (`cb0bf60`) and audited externally at 500 Hz (MuJoCo) or native task checks (ManiSkill 3.0). The interactive offline `rua_v13_studio.html` report and showcase MP4s are attached to Release [`v1.3.0`](https://github.com/YichengDraw/RUA/releases/tag/v1.3.0); full `v1.2.0` (`500–504`), `v1.1.0` (`400–404`), `v1.0.0` (`300–304`), `v0.2–v0.3` historical runs, honest failure analyses, and canonical SHA-256 ledgers live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### `v1.3.0` Frontier Gauntlets (`G9–G11`, seeds `600–604` / `600–602`)

| Benchmark | RUA (`v1.3.0`) | Paired Baseline / Ablation | Key Physical & Semantic Signal |
| --- | --- | --- | --- |
| **G9 · Dual-Arm Bimanual** (60 eps, `Dual-Panda` & `Dual-XArm7`, 500 Hz) | **27/30 (90.0%, +10.0 pp vs `v1.2`, +40.0 pp vs `v1.0`)** · Handoff **10/10 (100%)** · Dual-carry **10/10 (100%)** · Stabilized insert **7/10 (70%: `Panda 4/5`, `XArm7 3/5`)** | Single-arm **3/30 (10.0%)** (Handoff `0/10`, Carry `0/10`, Unassisted `3/10`) | **+80.0 pp** overall, **`0` inter-arm collisions**; `dual_carry` **`0.00°` tilt** on both cells (`7–16 mm` err); stabilized insert cuts socket drift **-69.1%** (`19.85 -> 6.13 mm`) & XArm7 tilt **`0.00°`** |
| **G10 · Agentic Surprise Workshop** (44 eps, Mock + Live LLMs, 500 Hz) | **Mock 10/10 (100%)** (`6.0 mm` err)<br>**Codex `gpt-6.2-sol` 6/6 (100%)** (`5.2 mm` err, `9.64 s` ready)<br>**DSH `deepseek-flash` 6/6 (100%)** (`7.6 mm` err, `18.01 s` ready) | Single-shot: Mock **0/10 (0%)** · `gpt-6.2-sol` **2/6 (33.3%)** · `deepseek-flash` **2/6 (33.3%, 1 quota-402 err)** | **22/22 (100.0%)** across all 3 providers vs **4/22 (18.2%)** single-shot (**+81.8 pp**); **`0` execution errors** across all 22 agentic runs |
| **G11 · Open-Vocab VFM Grounding** (96 paired queries, CLIP ViT-B/32) | YCB clutter: Top-1 **21/30 (70.0%)**, Pick **14/30 (46.7%)**, err **`130.5 mm`**<br>MuJoCo relational: **14/18 (77.8%)**, err `57.8 mm` | Geometry-only: YCB Top-1 **18/30 (60.0%)**, Pick **10/30 (33.3%)**, err `153.7 mm`<br>MuJoCo relational: **14/18 (77.8%)**, err `44.1 mm` | **+10.0 pp** YCB top-1, **-15.1%** centroid err, **+13.3 pp** closed-loop pick (`0` errors) |

### Core & Universal Single-Arm Gauntlets (`G1–G8`, fresh seeds `600–604` / `600–602`)

| Benchmark | RUA (`v1.3.0`) | Paired Baseline / Ablation | Precision, Speed & Honest Limits |
| --- | --- | --- | --- |
| **G1 · Cross-Embodiment** (150 eps, 10 robots × seeds `600–602`) | **8 working arms 64/72 (88.9%)** (**`UR5e` unlocked `7/9 = 77.8%`**, **`Kinova3` unlocked `4/9 = 44.4%`**, `Panda/IIWA/XArm7/Sawyer/i2rt_yam 9/9 = 100%`, `Jaco 8/9`)<br>All 10 arms: **`21/30 (70%) / 21/30 (70%) / 22/30 (73.3%)`** (**`64/90 = 71.1%`, +15.5 pp vs `v1.2`**) | Uncalibrated: Wiring `0/30 (0%)`, Camera `5/30 (16.7%)` | `0` errors across all 150 runs; camera err `0.19° / 1.94 mm`; `agilex_piper` (`1.12 N < 1.37 N` cube weight) & `unitree_z1` (`46°` scissor-wedge) physical limits honestly disclosed |
| **G2 · Clutter & Native Tasks** (140 eps, seeds `600–604`) | MuJoCo **23/25 (92.0%)** (`tabletop/clutter/divider 5/5`, `shelf/bin 4/5`)<br>ManiSkill **9/10 (90.0%)**: `PickCube 5/5 (100%)`, `StackCube 4/5 (80%)` | MuJoCo Top-down A **14/25 (56.0%)** (`148.7 N`) · Joint-RRT B **22/24 (91.7%)** · Oracle C `12/25 (48.0%)` · ManiSkill A `9/10`, Oracle C `10/10` | **+36.0 pp** & **2.5× gentler** (`60.2 vs 148.7 N`) vs top-down; `0` errors across RUA MuJoCo & ManiSkill |
| **G3 · Live 500 Hz Recovery** (40 eps, 4 disturbances, seeds `600–604`) | Recovery ON **20/20 (100.0%)** (`drop / knock / bump / rewire` all **5/5**) | Recovery OFF **0/20 (0.0%)** | **`9.3 vs 779.3 mm`** XY err, **9.0× gentler** peak force (`21.9 vs 197.6 N`), `50 ms` drop/bump detection, `0` errors |
| **G4 · Self-Healing Agent DX** (seeds `600–604` / `600–602`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` execution errors across all 33 episodes | Live mean ready **`10.61 s`** (`gpt-6.2-sol`) / **`23.49 s`** (`deepseek-flash`), XY err `8–10 mm` |
| **G5 · Screw-Axis Articulation** (90 eps, Panda, XArm7 & YAM) | **All 3 robots 36/45 (80.0%, +4.4 pp vs `v1.2`)** · **`XArm7 15/15 (100%)`**, **`Panda 14/15 (93.3%)`**, `i2rt_yam` drawer **5/5 (100%)**, door `2/5` | Blind pull: **26/45 (57.8%)** · Doors **1/15 (6.7%)** vs RUA **11/15 (73.3%)** | **+22.2 pp** overall, **+66.7 pp** on hinged doors; `0` errors across all 90 episodes |
| **G6 · Tight-Clearance Mating** (40 eps, 1.5 mm & ManiSkill) | MuJoCo **7/10 (70.0%)** (**`Panda 5/5 = 100%`**, `XArm7 2/5`)<br>**ManiSkill `PegInsertionSide-v1` UNLOCKED `2/5 (40.0%)`** (`PlugCharger 0/5`) | MuJoCo open-loop **0/10 (0.0%)** · ManiSkill open-loop `PegInsertionSide 1/5`, `PlugCharger 0/5` | **+70.0 pp** on MuJoCo (`Panda +100 pp`); **first-ever zero-privilege `PegInsertionSide-v1` holdout unlock** via front-face cavity refinement + in-bore regrip (`PlugCharger` `2/5` dev, `0/5` holdout) |
| **G7 · Non-Prehensile & Tools** (50 eps, MuJoCo & ManiSkill) | MuJoCo **12/15 (80.0%)** (`push 5/5`, `upright 5/5`, `L-hook 2/5`)<br>**ManiSkill 18/30 (60.0%, +10.0 pp vs `v1.2`, record)** (`PushCube 5/5`, `PullCube 5/5`, **`PokeCube 4/5`**, **`PullCubeTool 2/5`**, `LiftPegUpright 2/5`) | MuJoCo open-loop push **0/5 (0%)** (`224 vs 28 mm` err); `PushT-v1 0/5` open frontier | ManiSkill reaches **60.0%** across 6 native tasks (`PokeCube` doubled `40% -> 80%`, `PullCubeTool` doubled `20% -> 40%`) |
| **G8 · 4-Stage Workshop Agent** (500 Hz MuJoCo, Panda) | **Codex `gpt-6.2-sol`** **2/3 (66.7%, comp `3/3`, `11.21 s` ready)** · **Mock 2/5 (40.0%, doubled vs `v1.2`, comp `5/5`)** · DSH `0/3` (HTTP 402 quota exhaustion) | `0` code errors on Mock & Codex (`gpt-6.2-sol` `40.1 N` mean peak); upstream DeepSeek API balance exhausted (`HTTP 402`) during Menagerie rerun | Mock physical pass doubled (`20% -> 40%`); live Codex holds **66.7%** (`100%` first-shot composition) |

## 5-Minute Quickstart

### 1. Offline Agent Demo & Instant Robot Morphology Inspection (NumPy-only core)

```sh
pip install -e .
python examples/quickstart_agent.py
rua inspect path/to/robot.urdf            # or robot.xml (MJCF, single- or dual-arm); add --json for tooling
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
