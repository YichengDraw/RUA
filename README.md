English | [简体中文](README.zh-CN.md)

# RUA · Universal Single- & Dual-Arm Manipulation Engine

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.1.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**Drop-in, zero-calibration manipulation for any single- or dual-arm robot.** Feed RUA a URDF/MJCF description, noisy RGB-D frames, and joint encoders (zero simulator privileges) to execute **prehensile grasp/place (M1)**, **online screw-axis articulation (M2)**, **tight-clearance compliant mating (M3)**, **non-prehensile pushing, uprighting & tool use (M4)**, and **coordinated dual-arm bimanual manipulation (M5)**—complete with **closed-loop multi-turn LLM replanning**, **open-vocabulary VFM grounding**, and an **offline HTML5 Studio receipt inspector**.

- **Zero-Shot 6-Morphology Calibration Including KUKA `IIWA` (G1, `v1.1.0`)** — Adaptive heavy-arm effort baselines + deadband 4-bar linkage jaw control unlock KUKA `IIWA` zero-shot (`0% -> 66.7%`, **`wiring+ 3/3 = 100%`**) on untouched `seeds 400–402`: all **6 working arms (`Panda, XArm7, Sawyer, Jaco, i2rt_yam, IIWA`)** hit **`18/18 (100%)`** on calibrated wiring and **`50/54 (92.6%)`** overall (`10`-robot wiring+ `50% -> 60%`, **+10.0 pp**; `0` errors across 150 episodes).
- **M5 · Dual-Arm Bimanual Coordination (G9, `v1.1.0`)** — Continuous-branch IK fallback + robust quantile rim fitting raise dual-arm holdout (`seeds 400–404`, 60 eps) to **19/30 (63.3%, +13.3 pp vs `v1.0.0`)** vs **4/30 (13.3%)** single-arm (**+50.0 pp**, `0` inter-arm collisions): **`stabilized_insert` jumps `10% -> 50%` (5×)** while cutting socket drift **-53%** (`15.7 -> 7.4 mm`) and tilt **5.5×** (`9.1° -> 1.7°`), **`dual_carry` jumps `50% -> 70%`** (`Dual-Panda 5/5 = 100%` at `0.00°` tilt), and `handoff` hits `70%` vs `0%`.
- **100% Closed-Loop Agentic Replanning & 9× Sharper Articulation (G5, G10, `v1.1.0`)** — `AgenticSession` hits **22/22 (100.0%)** across **every provider** on `seeds 400–404` / `400–402` (Mock `10/10`, **Codex `gpt-6.2-sol`** `6/6`, **DSH `deepseek-flash`** `6/6`) vs `9/22 (40.9%)` single-shot (**+59.1 pp**); `G5` shallow-sag screw-ID guard lifts `Panda + XArm7` to **`29/30 (96.7%)`** (doors **9/10 = 90%** vs `0/10` blind pull) and 6-DoF `i2rt_yam` drawer **`40% -> 100% (5/5)`** (`0.86°` mean axis err, **9× sharper**).
- **Full-Stack M1–M4, VFM & Offline Studio (G2–G4, G6–G8, G11)** — MuJoCo clutter **22/25 (88.0%)** (`3.8×` gentler), ManiSkill `PickCube/StackCube` **9/10 (90.0%, `StackCube 5/5`)**, 500 Hz live recovery **20/20 (100%)**, live G4 **33/33 (100%)**, 1.5 mm mating **`XArm7 5/5 (100%)`**, G8 `DSH deepseek-flash` **`0% -> 66.7% (2/3)`**, and CLIP VFM grounding **+20.0 pp** YCB top-1 (`53.3% -> 73.3%`) / **+16.7 pp** pick (`23.3% -> 40.0%`); `rua studio` exports zero-dependency SHA-256-verified HTML5 reports.

[Quickstart](#5-minute-quickstart) · [Holdout Results](#verified-holdout-results-v110) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks & SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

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

## Verified Holdout Results (`v1.1.0`)

Every `v1.1.0` metric comes from **fresh, untouched sealed holdout seeds (`400–404` / `400–402`, 754 episodes across 20 SHA-256-verified receipts, 0 execution errors)** audited externally at 500 Hz (MuJoCo) or native task checks (ManiSkill 3.0). The interactive offline `rua_v11_studio.html` report is attached to Release [`v1.1.0`](https://github.com/YichengDraw/RUA/releases/tag/v1.1.0); full `v1.0.0` (`seeds 300–304`), `v0.2–v0.3` historical runs, honest failure analyses, and canonical SHA-256 ledgers live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### `v1.1.0` Frontier Gauntlets (`G9–G11`, seeds `400–404` / `400–402`)

| Benchmark | RUA (`v1.1.0`) | Paired Baseline / Ablation | Key Physical & Semantic Signal |
| --- | --- | --- | --- |
| **G9 · Dual-Arm Bimanual** (60 eps, `Dual-Panda` & `Dual-XArm7`, 500 Hz) | **19/30 (63.3%, +13.3 pp vs `v1.0`)** · Handoff **7/10 (70%)** · Dual-carry **7/10 (70%, `Panda 5/5 = 100%`)** · Stabilized insert **5/10 (50%, +40 pp)** | Single-arm **4/30 (13.3%)** (Handoff `0/10`, Carry `0/10`, Unassisted `4/10`) | **+50.0 pp** overall, **`0` inter-arm collisions**; Panda carry **`0.00°` tilt** vs `12.8°`; stabilized insert cuts socket drift **-53%** (`15.7 -> 7.4 mm`) & tilt **5.5×** (`9.1° -> 1.7°`) |
| **G10 · Agentic Surprise Workshop** (44 eps, Mock + Live LLMs, 500 Hz) | Mock **10/10 (100%)**<br>**Codex `gpt-6.2-sol`** **6/6 (100%)** (`5.5 mm` err)<br>**DSH `deepseek-flash`** **6/6 (100%)** (`7.1 mm` err) | Single-shot: Mock **0/10 (0%)** · `gpt-6.2-sol` **5/6 (83.3%)** · `deepseek-flash` **4/6 (66.7%)** | **22/22 (100.0%)** across all 3 providers vs **9/22 (40.9%)** single-shot (**+59.1 pp**); `4.8–7.1 mm` vs `37.0–289.3 mm` XY err |
| **G11 · Open-Vocab VFM Grounding** (96 paired queries, CLIP ViT-B/32) | YCB clutter: Top-1 **22/30 (73.3%)**, Pick **12/30 (40.0%)**, err **`107.2 mm`**<br>MuJoCo relational: **15/18 (83.3%)**, err `42.6 mm` | Geometry-only: YCB Top-1 **16/30 (53.3%)**, Pick **7/30 (23.3%)**, err `189.6 mm`<br>MuJoCo relational: **15/18 (83.3%)**, err `49.3 mm` | **+20.0 pp** top-1, **-43.5%** centroid error, **+16.7 pp** closed-loop pick success, `0` regression on relational geometry |

### Core & Universal Single-Arm Gauntlets (`G1–G8`, fresh seeds `400–404` / `400–402`)

| Benchmark | RUA (`v1.1.0`) | Paired Baseline / Ablation | Precision, Speed & Honest Limits |
| --- | --- | --- | --- |
| **G1 · Cross-Embodiment** (150 eps, 10 robots × seeds `400–402`) | **6 working arms 50/54 (92.6%)** (`Wiring+ 18/18 = 100%`, incl. unlocked KUKA **`IIWA 6/9`** & `Panda/XArm7/Sawyer/i2rt_yam 9/9`)<br>All 10 arms: `16/30 / 18/30 / 16/30` | Uncalibrated: Wiring `0/30 (0%)`, Camera `3/30 (10%)` (`0` errors across 150 eps) | **`IIWA` `0% -> 100%` wiring+** (+10 pp across all 10 arms); camera err `0.20° / 1.91 mm`; 4 upstream MJCF limits honestly disclosed |
| **G2 · Clutter & Native Tasks** (140 eps, seeds `400–404`) | MuJoCo **22/25 (88.0%)** (`tabletop/clutter 5/5`, `divider/shelf/bin 4/5`)<br>ManiSkill **9/10 (90.0%)**: `StackCube 5/5 (100%)`, `PickCube 4/5 (80%)` | MuJoCo Top-down A **11/25 (44.0%)** (`191.9 N`) · Joint-RRT B **21/25 (84.0%)** · ManiSkill A `8/10`, Oracle C `7/10` | **+44.0 pp** & **3.8× gentler** (`50.9 vs 191.9 N`) vs top-down; ManiSkill **+20.0 pp** vs `v1.0.0` (`8.9 mm` vs `57.6 mm` err) |
| **G3 · Live 500 Hz Recovery** (40 eps, 4 disturbances, seeds `400–404`) | Recovery ON **20/20 (100.0%)** (`drop / knock / bump / rewire` 5/5 each) | Recovery OFF **0/20 (0.0%)** | **`9.7 mm`** XY err, **10.1× gentler** peak force (`21.9 vs 220.6 N`), `50 ms` drop/bump detection |
| **G4 · Self-Healing Agent DX** (seeds `400–404` / `400–402`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` execution errors, `0` `ProgramError` across all 33 episodes | Live ready **`9.45–14.33 s`** (`gpt-6.2-sol`) / **`15.27–33.23 s`** (`deepseek-flash`), `7.5–10.8 mm` XY err |
| **G5 · Screw-Axis Articulation** (90 eps, Panda, XArm7 & YAM) | **All 3 robots 36/45 (80.0%)** · `Panda + XArm7` **29/30 (96.7%)** (`XArm7 15/15`, `Panda 14/15`) · 6-DoF `i2rt_yam` drawer **5/5 (100%)**, door **2/5** | Blind pull: **25/45 (55.6%)** · Doors **0/15 (0%)** vs RUA **11/15 (73.3%)** (`Panda+XArm7 9/10 = 90%`) | **+24.4 pp** overall, **+90.0 pp** on Panda/XArm7 doors; **`0.86°`** mean axis err (**9× sharper**); YAM drawer **`40% -> 100%`** |
| **G6 · Tight-Clearance Mating** (40 eps, 1.5 mm & ManiSkill) | MuJoCo **7/10 (70.0%)** (`XArm7 5/5 = 100%`, `Panda 2/5`) · ManiSkill `0/10` | MuJoCo open-loop **0/10 (0.0%)** · ManiSkill `0/10` | **+70.0 pp** in MuJoCo (`XArm7 45.0 mm` depth, `0.85 mm` rad, `0.0°` tilt); Panda spiral & ManiSkill horizon open frontier |
| **G7 · Non-Prehensile & Tools** (50 eps, MuJoCo & ManiSkill) | MuJoCo **11/15 (73.3%)** (`push 5/5`, `upright 4/5`, `L-hook 2/5`)<br>ManiSkill **10/30 (33.3%)** (`PushCube 4/5`, `PullCube 4/5`, `PokeCube 2/5`) | MuJoCo open-loop push **0/5 (0%)** (`LiftPegUpright/PullCubeTool/PushT 0/5` open frontier) | Closed-loop push **`14.5 mm`** err vs `203.1 mm` open-loop (**+100 pp**); L-hook `40%` (`100%` post-release stability) |
| **G8 · 4-Stage Workshop Agent** (500 Hz MuJoCo, Panda) | **DSH `deepseek-flash`** **2/3 (66.7%, up from 0%)** · **Codex `gpt-6.2-sol`** **1/3 (33.3%)** (comp `3/3`) · Mock **1/5 (20.0%)** (comp `5/5`) | `0` execution errors across all 11 episodes (`gpt-6.2-sol` ready **`11.60 s`**) | Passing episodes seat **`44.0 mm`** depth & close drawer to **`0.0–3.2 mm`**; drawer-confined peg grasp is top `v1.2` target |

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
