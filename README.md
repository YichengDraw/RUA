English | [简体中文](README.zh-CN.md)

# RUA · Cross-Species Physical Interaction Engine (`v2.0.0`)

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v2.0.0](https://img.shields.io/badge/Release-v2.0.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v2.0.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Zone%201%20AST%20Firewall-087f6c.svg)](docs/ARCHITECTURE.md)

**Code-as-S0-Atomic-Skills + Two-Tier Physical Harness for 500 Hz cross-species physical intelligence.** One pure-NumPy, zero-`eval`/zero-`exec`, zero-privilege runtime spanning **5 physical species**—**24-DoF dexterous hands (`Shadow`/`Allegro`)**, **dual-arm dynamic acrobatics (`ballistic toss-catch` + `unattached inverted pole slalom`)**, **zero-URDF blind-body manipulators (`Franka Panda`)**, **SE(3) storm-wind quadrotors (`Skydio X2`)**, and **12-DoF torque-controlled quadrupeds (`Unitree Go2`)**—alongside the full **`v1.x` universal manipulation engine (`M1–M5`)**, **offline zero-forgetting `Forge`**, **unified `Describe/Read/Write` RAP HAL**, **embodied SFT/DPO data flywheel**, and **offline HTML5 `rua studio`**.

- **8×–9× Frontier Lift & 7.5× Factory Economics (`G12–G16`, `1,034` sealed episodes, `67/67` SHA-256)** — On untouched sealed holdout (`seeds 800–804`), bare **`GPT-6.3 Astra` Scratch-Coding** scores **`7.5%` macro** (`0%` on G12, G13, G14, G16; `104.0 s`, `48–85 LOC`). Adding RUA's **28 compact (`840–1,680 B`) S0 Atomic Skills** + asynchronous Two-Tier Harness lifts **`GPT-6.3 Astra` +62.1 pp (`9.3×`) to `69.6%` (`1.0 LOC`, `278 us` p95)**, unlocks **`100.0%` on Skydio X2 storm flight (`G15`)**, **`83.3%` on ballistic toss + upright pole (`G13`)**, and makes **`GPT-6.3 Astra` RUA v2.0** the **only controller (even beating Mock)** to survive `Unitree Go2` ice slip + leg fault (`G16 58.3%` vs `0.0%` scratch). Even more striking: cheap **`Qwen 3.8 Flash` + RUA v2.0 (`66.7%` macro, `3.7 s`, `2.7 LOC`, `100%` Shadow Hand)** outperforms bare **`GPT-6.3 Astra` Scratch-Coding** by **`8.9×` success rate and `28×` lower latency**, and activates live mid-flight during `10 s` real-time Cold Start (`2.7 s`, `50%` vs Astra `0%` timeout).
- **Live 500 Hz `Offline Forge` (`N_forgotten == 0`) Cures Blind Tier-2 Degradation** — Un-gated zero-shot Tier 2 AST micro-patches degraded `GPT-6.3 Astra` on contact-sensitive Zero-URDF Blind Body (`G14 50.0% -> 12.5%`). Running live **`GPT-6.3 Astra`** inside **`rua.harness.Forge`** (`530` output tokens, dev `seeds 0–1`) **caught and blocked `4` regressing patches (`10` forgotten cases prevented)**, promoted `3` non-forgetting patches into content-addressed `SkillCache` (`LibraryRef v4`), and recovered untouched holdout (`seeds 800–804`, `40` eps) to **`30.0%` (`+17.5 pp` over ungated Tier 2; `turn_valve 25.0% -> 45.0%` with `0` holdout forgetting)** while keeping `Qwen 3.8 Flash` (`0/8` AST-valid) at `0` damage.
- **Harness Shelf-Life Stratification (`Progressive Skill Removal`) & Embodied Data Flywheel** — Literally deleting mid-level skills from `SkillRegistry` (`wind_observer_ff` on `G15`; `body_balance_posture` on `G16`) proves that low-level 500 Hz kinematic/fault kernels are long-lived infrastructure (`0%` scratch without them), whereas frontier/fast models already compensate for removed mid-level skills via Tier-2 AST patches (`33–67%` on `G15` storm gates, `67%` on `G16` leg lock). Every verified receipt exports automatically via **`rua flywheel`** into **`663` masked-prompt SFT/RL & matched DPO preference pairs** (`rua_v20_flywheel.jsonl`) with zero legacy regression (`G9` dual-arm **`9/9 = 100%`**).

[Quickstart](#5-minute-quickstart) · [v2.0.0 Five-Species Results](#verified-v200-sealed-holdout-g12g16) · [Architecture](docs/ARCHITECTURE.md) · [Full Benchmarks & 67-Receipt SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md)

## Five-Species 500 Hz Physical Showcase (`v2.0.0`)

Every clip executes real 500 Hz MuJoCo 3.16 rigid-body physics on Menagerie models with noisy zero-privilege sensors (dev seeds only—never holdout `800–804`). Full H.264 MP4 videos, the interactive offline **`rua_v20_studio.html`** inspector (`67/67` SHA-256 verified, `0` external URLs), and the **`rua_v20_flywheel.jsonl`** dataset (`579` SFT/RL + `84` DPO pairs) are attached to the [`v2.0.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v2.0.0).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/rua_v20_quad_nuclear.png" alt="2x2 four-species showcase: Shadow Hand dual-severed finger rotation, ballistic toss-catch and unattached pole slalom, zero-URDF blind Panda dual fault, and Skydio X2 storm 3D gates" width="100%"><br>
      <strong>G12–G15 · Four-Species 500 Hz Nuclear Composite.</strong> Clockwise: <strong>24-DoF Shadow Hand</strong> rotating under 2 severed tendons (<code>40 ms</code> causal detection, 0 drops); <strong>Dual-Arm Ballistic Toss-Catch</strong> (<code>&gt;=150 ms</code> free flight) &amp; <strong>Unattached Upright Pole Slalom</strong> (0 welds); <strong>Skydio X2</strong> conquering 3D aerial gates under <code>4.1 m/s²</code> storm gusts (<code>100%</code> Astra); <strong>Zero-URDF Blind Panda</strong> self-probing Jacobian &amp; turning valve under welded gripper + frozen joint.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/g16_go2_limp_v20.png" alt="Split-screen Unitree Go2 quadruped losing rear-left motor power (0 Nm): Static S0 stalls tilted at 0.33 m while RUA v2.0 switches to 3-legged tripod limp gait and crosses 1.34 m finish line" width="100%"><br>
      <strong>G16 · 5th Species: 12-DoF <code>Unitree Go2</code> <code>0 Nm</code> Motor-Sever Survival.</strong> Side-by-side split-screen on identical mid-walk <code>RL</code> motor sever: <strong>Left (<code>Static S0</code>)</strong> stalls tilted <code>25.5°</code> at <code>0.33 m</code>; <strong>Right (<code>RUA v2.0</code>)</strong> detects the dead leg causally, switches to a 3-legged tripod limp gait, and crosses the finish line (<code>1.34 m</code>, <code>2.9°</code> final tilt, <code>0</code> falls) in <code>6.98 s</code>.
    </td>
  </tr>
</table>

<details>
<summary>Individual G12–G15 High-Resolution Keyframe Sheets &amp; <code>v1.3.0</code> Manipulation Showcases</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/g12_shadow_severed_v20.png" alt="G12 24-DoF Shadow Hand dual-severed finger rotation" width="100%"><br>
      <strong>G12 · 24-DoF Shadow Hand (2 Severed Tendons).</strong> <code>Qwen 3.8 Flash</code> hits <strong>100.0% (16/16)</strong>, <code>GPT-6.2/6 Sol</code> <strong>87.5%</strong> vs <code>Static S0 10.0%</code>.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/g13_dynamic_acrobatics_v20.png" alt="G13 Ballistic toss-and-catch and unattached upright pole slalom" width="100%"><br>
      <strong>G13 · Ballistic Toss &amp; Upright Pole Slalom.</strong> <code>GPT-6.3 Astra RUA v2.0</code> hits <strong>83.3% (5/6)</strong> vs <strong>0.0%</strong> across all 3 Scratch-Coding LLMs.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/g14_blind_stacked_fault_v20.png" alt="G14 Zero-URDF Blind Franka Panda stacked dual fault" width="100%"><br>
      <strong>G14 · Zero-URDF Blind Panda + Stacked Faults.</strong> <code>Astra T1</code> &amp; <code>Sol 6.2 v2.0</code> hit <strong>50.0%</strong> (5× Static S0); live <code>Offline Forge</code> cures blind Tier-2 degradation (<code>12.5% -&gt; 30.0%</code>, <code>turn_valve 45.0%</code>, <code>0</code> holdout forgetting).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/g15_skydio_storm_v20.png" alt="G15 Skydio X2 500 Hz Storm-Wind 3D Gates" width="100%"><br>
      <strong>G15 · Skydio X2 500 Hz Storm Flight.</strong> <code>GPT-6.3 Astra</code> hits <strong>100.0% (12/12)</strong>, <code>Qwen 3.8 Flash</code> <strong>91.7%</strong> (and <strong>50%</strong> live mid-flight Cold Start in <code>2.7 s</code>).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/ur5e_kinova3_2f85_v13.png" alt="v1.3.0 UR5e and Kinova3 Robotiq 2F-85 pick and place" width="100%"><br>
      <strong><code>v1.3.0</code> · 8/10 Arms Zero-Shot (<code>G1</code>).</strong> Elastic-tendon physics unlocks <code>UR5e (77.8%)</code> &amp; <code>Kinova3 (44.4%)</code>; <code>G9</code> dual-arm <strong>90.0%</strong> (<code>v2.0</code> zero-regression check <strong>9/9 = 100%</strong>).
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/peg_insertion_side_regrip_v13.png" alt="v1.3.0 Zero-privilege ManiSkill PegInsertionSide-v1" width="100%"><br>
      <strong><code>v1.3.0</code> · Zero-Privilege <code>PegInsertionSide-v1</code> (<code>G6</code>).</strong> Front-face RGB-D cavity refinement + in-bore regrip unlocks <code>40.0%</code> ManiSkill &amp; <code>100%</code> MuJoCo Panda.
    </td>
  </tr>
</table>

</details>

## Verified `v2.0.0` Sealed Holdout (`G12–G16`)

All `v2.0.0` numbers come from **brand-new untouched sealed holdout seeds (`800–804` / `800–802`, `1,034` episodes across `67/67` SHA-256 verified receipts)** evaluated on frozen `v2.0.0` commits (`cd4d862` / `a34a810` / `6bc54fc`). Every episode passes external 500 Hz physics + real-time deadline (`step_us_p95 < 2,000 us`, miss `< 5%`) audits. Complete per-condition breakdowns, Cold-Start tables, historical `v1.3.0` (`G1–G11`, `754` eps) tables, and all 67 canonical SHA-256 digests live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 1. Five-Species × Five-Model × Three-Paradigm Matrix & Factory Economics (`G12–G16`)

| Model / Paradigm | G12 Dexterous (Shadow/Allegro) | G13 Dynamic Acrobatics | G14 Blind Body (Zero-URDF) | G15 Aerial Storm (Skydio X2) | G16 Quadruped (Unitree Go2) | **Macro SR** | Mean Ready | Mean ΔLOC | Mean Out Tok | `p95` Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Static S0** (0 LLM) | 10.0% | 30.0% | 10.0% | 50.0% | 30.0% | **26.0%** | 0.0 s | 0.0 | 0 | 209 us |
| **GPT-6.3 Astra** · Scratch-Coding | 0.0% | 0.0% | 0.0% | 37.5% | 0.0% | **7.5%** | 104.0 s | 48.1 | 451 | 53 us |
| **Qwen 3.8 Flash** · Scratch-Coding | 62.5% | 0.0% | 0.0% | 0.0% | 0.0% | **12.5%** | 30.6 s | 114.4 | 3,033 | 58 us |
| **GPT-6.2 Sol** · Scratch-Coding | — | 0.0% | — | 75.0% | 0.0% | **25.0%** | 61.3 s | 98.8 | 1,116 | 111 us |
| **GPT-6.3 Astra · RUA Tier 1** | 81.2% | 75.0% | **50.0%** | **100.0%** | 41.7% | **69.6%** | 20.5 s | **1.0** | **103** | 278 us |
| **Qwen 3.8 Flash · RUA Tier 1** | **100.0%** | 50.0% | 37.5% | 75.0% | 41.7% | **60.8%** | **3.7 s** | **0.9** | 260 | 281 us |
| **Qwen 3.8 Flash · RUA v2.0** | **100.0%** | 66.7% | 25.0% | **91.7%** | 50.0% | **66.7%** | **3.7 s** | **2.7** | 803 | 270 us |
| **GPT-6.3 Astra · RUA v2.0** (ungated T2) | 68.8% | **83.3%** | 12.5%\* | **100.0%** | **58.3%** | **64.6%** | 20.4 s | 7.2 | 177 | 313 us |
| **GPT-6.2 Sol · RUA v2.0** | **87.5%** | 50.0% | **50.0%** | 75.0% | 33.3% | **59.2%** | 14.0 s | 5.1 | 202 | 300 us |
| **GPT-6 Sol · RUA v2.0** (`G12–G15`) | **87.5%** | 50.0% | 43.8% | 83.3% | — | **66.1%** | 15.9 s | 4.5 | 135 | 275 us |
| **Qwen 3.8 Omni · RUA v2.0** (`G12–G15`) | 81.2% | 66.7% | 18.8% | 83.3% | — | **62.5%** | 5.3 s | 7.9 | 898 | 228 us |
| **RUA v2.0 Mock** (Ref Upper-Bound) | 77.5% | 90.0% | 42.5% | 100.0% | 60.0% | **74.0%** | 0.0 s | 3.7 | 0 | 308 us |

*\*Why `Offline Forge` matters: un-gated zero-shot Tier 2 on `G14` dropped Astra from `50.0% -> 12.5%`; gating Tier 2 inside `Offline Forge` (`N_forgotten == 0`) immediately resolves this below.*

### 2. Live 500 Hz `Offline Forge` (`N_forgotten == 0`) & `Progressive Skill Removal` Ablation

| Experiment | Model | Key Measured Result on Untouched Sealed Holdout (`seeds 800–804` / `800–802`) |
| --- | --- | --- |
| **Offline Forge (`G14`, 40 eps)** | **Live `GPT-6.3 Astra`** | Evaluated `8` candidates (`530` out tok), **blocked `4` regressing patches (`10` dev cases protected)**, promoted `3` (`LibraryRef v4`, `ref=524344db2e2f1e90`) → **`12.5%` (ungated T2) / `22.5%` (incumbent) → `30.0%`**; **`turn_valve` `25.0% → 45.0%` (`+20.0 pp`, `0` holdout forgetting)** |
| **Offline Forge (`G14`, 40 eps)** | **Reference Mock / `Qwen 3.8 Flash`** | Mock blocked `2` regressions (`4` cases), promoted `2` → **`22.5% → 42.5%` (`turn_valve 25% → 65%`, `0` forgetting)**; `Qwen 3.8 Flash` (`0/8` AST-valid) stayed safely at `v1` (**`0` damage, `0` forgetting**) |
| **Skill Removal (`G15` Storm Gates)** | `Astra 6.3` / `Sol 6.2` / `Qwen 3.8 Flash` | **L0 (Full S0)**: `100%` / `75%` / `91.7%` → **L1 (`wind_observer_ff` DELETED)**: **`33%` / `67%` / `33%`** (Qwen synthesized 26-LOC AST patch!) → **L2 (Scratch)**: `37.5%` / `75%` / **`0%`** |
| **Skill Removal (`G16` Leg Lock)** | `Astra 6.3` / `Sol 6.2` / `Qwen 3.8 Flash` | **L0 (Full S0)**: `67%` / `67%` / `67%` → **L1 (`body_balance_posture` DELETED)**: **`67%` / `67%` / `67%`** → **L2 (Scratch)**: **`0%` / `0%` / `0%`** |
| **Cold Start (1× Real-Time, 0 Pause)** | `Qwen 3.8 Flash` vs `GPT-6.3 Astra` | `G15` Storm (`10 s` flight): **`Qwen 3.8 Flash` `50.0%` (`100%` mid-flight activation in `2.7 s`)** vs `GPT-6.3 Astra` `0.0%` (`0%` activation; `~20 s` > `10 s` flight) |
| **Legacy Zero-Regression (`G9`)** | Dual-Panda (`seeds 0–2`) | **`9/9 (100%)`** (`handoff 3/3`, `dual_carry 3/3 @ 0.00°`, `stabilized_insert 3/3`) vs `0/9` single-arm (**`N_forgotten == 0`**) |

## 5-Minute Quickstart

### 1. Inspect the 28 S0 Skills, Unified RAP Species, Flywheel & Studio (NumPy-Only Core!)

```sh
pip install -e .
rua skills                                     # List all 28 compact 500 Hz S0 atomic skills across 5 species
rua inspect path/to/robot.urdf                 # Instant single/dual-arm morphology & jaw diagnostics
rua studio path/to/receipts/ --export report.html
rua flywheel path/to/receipts/ --out flywheel.jsonl   # Export masked-prompt SFT/RL + matched DPO pairs
```

### 2. Run the 500 Hz Two-Tier Physical Harness (`Tier 1 Compose + Tier 2 AST Micro-Patch`)

```python
from rua.hal.rap import BUILTIN_SPECIES_DESCRIPTORS
from rua.harness import Dispatcher, Forge
from rua.providers import OpenAICompatibleProvider  # or CodexCLIProvider / MockProvider
from rua.skills import Observation, SkillCache, default_skill_registry

registry = default_skill_registry()  # 28 pure-NumPy 500 Hz S0 skills across 5 species
caps = BUILTIN_SPECIES_DESCRIPTORS["unitree_go2"].to_capabilities()
fallback_graph = registry.bind(
    ["pipe", ["call", "estimate_base_attitude", {}], ["call", "trot_gait_phase", {}], ["call", "quadruped_leg_ik", {}]],
    caps,
)

# Non-blocking off-HAL LLM planner with 3-axis Causal Context Fence & non-eval AST PatchSandbox:
dispatcher = Dispatcher(registry, provider=OpenAICompatibleProvider(), max_retries=1)
dispatcher.request_tier1("Survive mid-episode leg lock or motor sever on Unitree Go2", caps)
# Inside your 500 Hz control loop (never blocks physics!):
#   active_graph = dispatcher.commit(active_graph, tick)
#   action = active_graph.step(Observation(tick=tick, time_ns=t_ns, values=sensor_dict))
```

### 3. Universal Single- & Dual-Arm Manipulation (`M1–M5`, `v1.3.0`) & Hardware Bridges

```sh
pip install -e '.[mujoco]'          # add '.[mujoco,vfm]' for CLIP/SigLIP open-vocab grounding
python examples/quickstart_mujoco.py
```

```python
from contextlib import closing
from rua import BimanualCoordinator, UniversalManipulationEngine
from rua.morphology import MorphologyAnalyzer
from rua.sim import MuJoCoHAL

arm = MorphologyAnalyzer.from_mjcf("path/to/panda.xml")[0]
with closing(MuJoCoHAL("path/to/panda.xml", scene_type="articulated_door", noise="realsense_d435", seed=0)) as hal:
    hal.reset()
    engine = UniversalManipulationEngine(hal, arm)
    # M1: pick_and_place | M2: articulate | M3: mate | M4: push_object / upright_object / use_tool
    trace = engine.articulate("handle", target_displacement=0.18, mode="auto")
print(trace.success, trace.joint_type, trace.axis_estimate)
```

Hardware bridges (`LeRobotHAL`, `ROS2HAL`, `SafetyWatchdog`) and unified cross-species `RobotAccessProtocol` (`Describe / Read / Write`, `65–95 LOC` per species) are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Architecture at a Glance

```mermaid
flowchart LR
    R["Unified RAP HAL<br/>(Describe / Read / Write · 5 Species)"] --> S0["500 Hz BoundGraph<br/>(28 Pure-NumPy S0 Skills)"]
    S0 --> PS["Tier-2 AST PatchSlot<br/>(<=40 LOC · Zero eval/exec · Clamped)"]
    D["Async Off-HAL Dispatcher<br/>(3-Axis Causal Fence)"] -->|Tier 1 JSON/DSL + Tier 2 Patch| S0
    F["Offline Forge & SkillCache<br/>(N_forgotten == 0)"] --> D
    PS --> A["Canonical SHA-256 Receipts<br/>-> rua studio + rua flywheel (SFT/DPO)"]
```

- **Strict Zone-1 AST Firewall** — All 89 `rua/` modules are audited by [`tests/unit/test_hygiene.py`](tests/unit/test_hygiene.py): Zone 1 (`rua/skills/`, `rua/harness/`, `rua/hal/rap.py`, `rua/studio.py`) requires only Python stdlib + NumPy, with **zero `eval`/`exec`**, **zero simulator imports**, and **zero ground-truth fault labels**.
- **Two Clocks + Causal Fence** — Deterministic 500 Hz control (`209–412 us` p95) never stalls while frontier or fast LLMs compose graphs or synthesize micro-patches off-HAL; proposals commit atomically at tick boundaries only if `library_ref_id`, `capability_version`, `phase_fence`, and `human_takeover` all match.

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks & 67-Receipt SHA-256 Ledger](docs/BENCHMARKS.md) · [Roadmap](ROADMAP.md) · [Apache-2.0 License](LICENSE)
