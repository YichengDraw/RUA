English | [简体中文](README.zh-CN.md)

# RUA · Universal Single- & Dual-Arm Manipulation Engine

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.0.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**Drop-in, zero-calibration manipulation for any single- or dual-arm robot.** Feed RUA a URDF/MJCF description, noisy RGB-D frames, and joint encoders (zero simulator privileges) to execute **prehensile grasp/place (M1)**, **online screw-axis articulation (M2)**, **tight-clearance compliant mating (M3)**, **non-prehensile pushing, uprighting & tool use (M4)**, and **coordinated dual-arm bimanual manipulation (M5)**—complete with **closed-loop multi-turn LLM replanning**, **open-vocabulary VFM grounding**, and an **offline HTML5 Studio receipt inspector**.

- **M5 · Dual-Arm Bimanual Coordination (G9)** — Capsule-pair inter-arm collision checking (`DualArmCollisionChecker`) + `BimanualCoordinator` across `Dual-Panda` & `Dual-XArm7` at 500 Hz hits **15/30 (50.0%)** vs **1/30 (3.3%)** single-arm (**+46.7 pp**, `0` inter-arm collisions): handoff **9/10 (90%, Dual-XArm7 5/5 = 100%)** vs `0/10`, coupled rigid-bar dual-carry **5/10 (50%, Dual-Panda 4/5 = 80% at `0.0°` tilt)** vs `0/10`, and stabilized mating cutting loose-socket drift by **`13.3 mm`** (`20.5 -> 7.3 mm`).
- **Closed-Loop Agentic Replanning & 4-Stage Workshop (G8, G10)** — `AgenticSession` runs `observe -> plan -> execute -> verify -> replan` over zero-privilege scene diffs: mock **10/10 (100%)** vs **0/10 (0%)** single-shot (**+100 pp**), live **Codex `gpt-6.2-sol`** **5/6 (83.3%)** (`surprise_two_zone_relocate` **3/3 = 100%** vs `1/3`), and **3/3 (100%)** full 4-stage physical completion on the G8 workshop (`44.0 mm` depth, `0.88 mm` rad err, `0.0°` tilt, `0.00 mm` final drawer).
- **Open-Vocab VFM Grounding & Offline Studio (G11, `rua studio`)** — Multi-view CLIP/SigLIP reranking fused with 3D clustering boosts ManiSkill YCB clutter top-1 **`60.0% -> 83.3%` (+23.3 pp)**, halves centroid error (`161.6 -> 77.3 mm`, **-52.2%**), and lifts closed-loop pick success **`33.3% -> 50.0%` (+16.7 pp)** with zero regression on relational geometry (`88.9%`); `rua studio` exports zero-dependency SHA-256-verified HTML5 inspection reports.
- **Upgraded M1–M4 Core Mastery (G1–G7 fresh holdout `seeds 300–304`)** — 5-morphology zero-calibration **44/45 (97.8%)** (`Nominal 100%`, `Wiring+ 100%`, `Camera+ 93.3%`), MuJoCo clutter **23/25 (92.0%)**, 500 Hz live recovery **20/20 (100%)**, XArm7 articulation **15/15 (100%)** (`0.012°–0.063°` axis err), 1.5 mm MuJoCo mating **8/10 (80.0%)** vs `1/10`, and MuJoCo non-prehensile **12/15 (80.0%)** (`push 5/5`, `upright 5/5 at 0.00°`, `L-hook 2/5`).

[Quickstart](#5-minute-quickstart) · [Holdout Results](#verified-holdout-results-v100) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

## Visual Showcase (`v1.0.0`)

All clips run live 500 Hz MuJoCo physics with noisy RealSense D435 RGB-D and pass independent post-settle physical audits (full 20 fps H.264 MP4 videos and the interactive offline `rua_v10_studio.html` report are attached to the [`v1.0.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.0.0)).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/bimanual_mastery_v10.png" alt="Dual-Panda handoff, coupled rigid-bar dual-carry over a 12 cm divider, and stabilized 1.5 mm peg insertion" width="100%"><br>
      <strong>M5 · Dual-arm bimanual mastery.</strong> Dual-Panda executes cross-workspace handoff (<code>38.3 mm</code>, 202 shared-hold substeps), rigid bar carry over a 12 cm divider (<code>14.8 mm</code>, <code>0.0°</code> tilt), and stabilized 1.5 mm insertion (<code>54 mm</code> depth, <code>1.7 mm</code> rad) — 3/3 passed, zero inter-arm collisions.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/agentic_surprise_v10.png" alt="Panda detecting a surprise blocker and replanning across two turns to clear the pad and place the target" width="100%"><br>
      <strong>G10 · Closed-loop agentic replanning.</strong> Panda detects an unexpected obstacle on the primary target zone via structured zero-privilege scene diffs and replans across 2 turns to clear the pad and place the red box (<code>8.3 mm</code> err, <code>26.0 N</code> peak).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/chained_workshop_v10.png" alt="Four-stage chained workshop: open drawer, grasp peg, spiral-mate into blue socket, close drawer" width="100%"><br>
      <strong>G8 · 4-stage cross-mode workshop.</strong> One bounded DSL program opens the drawer, grasps the exposed red peg, spiral-mates it into the 1.5 mm socket (<code>44 mm</code> depth), and closes the drawer cleanly — live <code>gpt-6.2-sol</code> hits <strong>3/3 (100%)</strong> on holdout.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/nonprehensile_tool_v10.png" alt="L-hook tool pull, 15 cm slab closed-loop push, and fallen-peg uprighting" width="100%"><br>
      <strong>M4 · Non-prehensile pushing, uprighting &amp; L-hook tool.</strong> L-hook pull (<code>0.0 mm</code> err), 15 cm ungraspable slab push (<code>0.0 mm</code> err), and fallen-peg uprighting (<code>0.00°</code> tilt) — 3/3 passed under noisy D435 depth.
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

## Verified Holdout Results (`v1.0.0`)

Every `v1.0.0` metric comes from **fresh, untouched sealed holdout seeds (`300–304` / `300–302`)** audited externally at 500 Hz (MuJoCo) or native task checks (ManiSkill 3.0). Full per-scene breakdowns, historical `v0.2–v0.3` runs, honest failure analyses, and canonical SHA-256 receipts live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### `v1.0.0` Frontier Gauntlets (`G9–G11`, seeds `300–304` / `300–302`)

| Benchmark | RUA (`v1.0.0`) | Paired Baseline / Ablation | Key Physical & Semantic Signal |
| --- | --- | --- | --- |
| **G9 · Dual-Arm Bimanual** (60 eps, `Dual-Panda` & `Dual-XArm7`, 500 Hz) | **15/30 (50.0%)** · Handoff **9/10 (90%)** (`XArm7 5/5`, `Panda 4/5`) · Dual-carry **5/10 (50%)** (`Panda 4/5`) · Stabilized insert **1/10 (10%)** | Single-arm **1/30 (3.3%)** (Handoff `0/10`, Carry `0/10`, Unassisted `1/10`) | **+46.7 pp** overall, **`0` inter-arm collisions** (`>= 50.7 mm` handoff); Panda carry **`0.0°` tilt** vs `12.6°`; stabilized insert cuts socket drift **`20.5 -> 7.3 mm`** (`-13.3 mm`) |
| **G10 · Agentic Surprise Workshop** (Mock + Live LLMs, 500 Hz) | Mock **10/10 (100%)**<br>**DSH `deepseek-flash`** **6/6 (100%)** (`6.4 mm` err)<br>**Codex `gpt-6.2-sol`** **5/6 (83.3%)** (`two_zone` **3/3**) | Single-shot: Mock **0/10 (0%)** · `deepseek-flash` **5/6 (83.3%)** · `gpt-6.2-sol` **4/6 (66.7%)** (`two_zone` 1/3) | **+100 pp** (mock) & **+66.7 pp** on multi-object surprise relocation; `6.4–9.6 mm` vs `67.4–69.9 mm` XY err |
| **G11 · Open-Vocab VFM Grounding** (96 paired queries, CLIP ViT-B/32) | YCB clutter: Top-1 **25/30 (83.3%)**, Pick **15/30 (50.0%)**, err **`77.3 mm`**<br>MuJoCo relational: **16/18 (88.9%)**, err `30.9 mm` | Geometry-only: YCB Top-1 **18/30 (60.0%)**, Pick **10/30 (33.3%)**, err `161.6 mm`<br>MuJoCo relational: **16/18 (88.9%)**, err `30.9 mm` | **+23.3 pp** top-1, **-52.2%** centroid error, **+16.7 pp** closed-loop pick success, `0` regression on relational geometry |

### Upgraded Core & Universal Single-Arm Gauntlets (`G1–G8`, fresh seeds `300–304` / `300–302`)

| Benchmark | RUA (`v1.0.0`) | Paired Baseline / Ablation | Precision, Speed & Honest Limits |
| --- | --- | --- | --- |
| **G1 · Cross-Embodiment** (150 eps, 10 robots × seeds `300–302`) | 5 core arms **44/45 (97.8%)** (`Nominal 15/15`, `Wiring+ 15/15`, `Camera+ 14/15`)<br>All 10 arms: `15/30 / 15/30 / 14/30` | Uncalibrated: Wiring `0/15`, Camera `5/15` (5 core); Wiring `0/30` (10 arms) | **+9.8 pp** vs `v0.3.0`; `Panda/XArm7/Sawyer/Jaco` **9/9 (100%)** each; honestly exposes 5 upstream MJCF asset limits |
| **G2 · Clutter & Native Tasks** (140 eps, seeds `300–304`) | MuJoCo **23/25 (92.0%)** (`tabletop/clutter/shelf/bin 5/5`, `divider 3/5`)<br>ManiSkill: `PickCube 5/5 (100%)`, `StackCube 2/5 (40%)` | MuJoCo Top-down A **11/25 (44.0%)** (`shelf/bin 0/5`) · Joint-RRT B **22/25 (88.0%)** | **+48.0 pp** & **2.9× gentler** (`52.1 vs 149.2 N`) vs top-down; see `docs/BENCHMARKS.md` for `v0.2` 160-ep MPLib table |
| **G3 · Live 500 Hz Recovery** (40 eps, 4 disturbances, seeds `300–304`) | Recovery ON **20/20 (100.0%)** (`drop / knock / bump / rewire` 5/5 each) | Recovery OFF **0/20 (0.0%)** | **`9.8 mm`** XY err, **10.7× gentler** peak force (`22.0 vs 234.0 N`), `50 ms` drop/bump detection |
| **G4 · Self-Healing Agent DX** (seeds `300–304` / `300–302`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` execution errors, `0` `ProgramError` across all 33 episodes | Live ready **`8.29–10.86 s`** (`gpt-6.2-sol`) / **`9.64–23.51 s`** (`deepseek-flash`), `8.9–10.6 mm` XY err |
| **G5 · Screw-Axis Articulation** (90 eps, Panda, XArm7 & YAM) | `Panda + XArm7` **26/30 (86.7%)** (`XArm7` **15/15 = 100%**, `Panda` **11/15 = 73.3%**) · 6-DoF `i2rt_yam` door **2/5** | Blind pull: `Panda + XArm7` **20/30 (66.7%)** · Doors **1/10 (10%)** vs RUA **7/10 (70%)** · YAM door `0/5` | **+60.0 pp** on hinged doors; **`0.011°–0.063°`** door/valve screw-axis error; XArm7 door force `335.7 -> 206.6 N` |
| **G6 · Tight-Clearance Mating** (40 eps, 1.5 mm & ManiSkill) | MuJoCo **8/10 (80.0%)** (`XArm7 5/5`, `Panda 3/5`) · ManiSkill `0/10` | MuJoCo open-loop **1/10 (10.0%)** (`XArm7 0/5`) · ManiSkill `0/10` | **+70.0 pp** in MuJoCo (`XArm7 45.0 mm` depth, `0.77 mm` rad, `0.0°` tilt); ManiSkill horizon remains open frontier |
| **G7 · Non-Prehensile & Tools** (50 eps, MuJoCo & ManiSkill) | MuJoCo **12/15 (80.0%)** (`push 5/5`, `upright 5/5`, `L-hook 2/5`)<br>ManiSkill **12/30 (40.0%)** (`PushCube 4/5`, `PullCube 4/5`, `PokeCube 2/5`, `LiftPegUpright 2/5`) | MuJoCo open-loop push **0/5 (0%)** (`PullCubeTool/PushT 0/5` honest frontier) | **+20 pp** MuJoCo & **+10 pp** ManiSkill vs `v0.3.0`; upright **`0.00°`** tilt (`12.45 N`); L-hook `0% -> 40%` |
| **G8 · 4-Stage Workshop Agent** (500 Hz MuJoCo, Panda) | Mock **3/5 (60.0%)** (comp `5/5`)<br>**Codex `gpt-6.2-sol`** **3/3 (100.0%)** full 4-stage<br>**DSH `deepseek-flash`** **0/3 (0%)** (comp `1/3`) | `0` execution errors across all 11 episodes (`gpt-6.2-sol` ready **`10.21 s`**) | Live `gpt-6.2-sol`: **`44.0 mm`** depth, **`0.88 mm`** rad err, **`0.0°`** tilt, **`0.00 mm`** final drawer |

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
