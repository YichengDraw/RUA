# RUA Roadmap

[English](README.md) · [简体中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md)

## Released · `v1.0.0` — Universal Single- & Dual-Arm Manipulation Engine

### Bimanual Engine (`M5`), Closed-Loop Agentic Runtime, Open-Vocab VFM & Offline Studio (`G9–G11` + `G1–G8` Upgrade)
- **M5 · Dual-Arm Bimanual Coordination (`rua/bimanual/`, G9)**: Capsule-pair inter-arm collision checking (`DualArmCollisionChecker`) + `BimanualCoordinator` supporting **re-grasp handoff**, **coupled rigid-bar dual-carry**, and **stabilized mating** across heterogeneous dual-arm cells (`Dual-Panda` & `Dual-XArm7`) at 500 Hz. On untouched sealed holdout (`seeds 300–304`, 60 paired episodes, 0 collisions): **15/30 (50.0%)** vs **1/30 (3.3%)** single-arm baseline (**+46.7 pp**) — handoff **9/10 (90.0%, Dual-XArm7 5/5 = 100%, Dual-Panda 4/5 = 80%)** vs `0/10`, dual-carry **5/10 (50.0%, Dual-Panda 4/5 = 80% at `0.0°` tilt)** vs `0/10`, and stabilized insert cutting loose-socket drift by **`13.3 mm`** (`20.5 -> 7.3 mm`).
- **Closed-Loop Multi-Turn Agentic Replanning (`rua/agentic.py`, G10)**: Explicit `observe -> plan -> execute -> verify -> replan` session over structured zero-privilege `summarize_scene()` JSON state. On sealed holdout (`seeds 300–304` / `300–302`): mock **10/10 (100%)** vs **0/10 (0%)** single-shot (**+100 pp**); live **DSH `deepseek-flash`** **6/6 (100%, `6.4 mm` err)** vs `5/6 (83.3%)`; live **Codex CLI `gpt-6.2-sol`** **5/6 (83.3%, `surprise_two_zone_relocate` 3/3 = 100% vs 1/3)**.
- **Open-Vocabulary VFM Grounding (`rua/perception/vfm.py`, G11)**: Multi-view CLIP/SigLIP semantic reranking fused with 3D point-cloud clustering and relational geometry, with zero-dependency geometric fallback. On sealed holdout (96 paired queries, `openai/clip-vit-base-patch32`, `seeds 300–302`): ManiSkill YCB clutter top-1 **`60.0% -> 83.3%` (+23.3 pp)**, centroid error **`161.6 -> 77.3 mm` (-52.2%)**, closed-loop pick success **`33.3% -> 50.0%` (+16.7 pp)**, and zero regression on MuJoCo relational queries (`88.9%` / `30.9 mm`).
- **Offline Studio Receipt Inspector (`rua/studio.py`)**: Zero-dependency HTML5 single-file exporter (`rua studio receipts/ --export report.html`) verifying canonical SHA-256 receipts, interactive 3D/top-down trajectories, and multi-turn agentic diffs without any server or CDN.
- **Core M1–M4 Mastery Upgrades (`G1–G8` fresh holdout `seeds 300–304`)**:
  - **G1 5 morphologies**: **44/45 (97.8%)** across nominal (`15/15 = 100%`), wiring+ (`15/15 = 100%`), and camera+ (`14/15 = 93.3%`) — up **+9.8 pp** from `v0.3.0`.
  - **G2 MuJoCo clutter**: **23/25 (92.0%)** (`shelf 5/5`, `bin 5/5`, `tabletop 5/5`, `clutter 5/5`) — up **+4.0 pp** from `v0.3.0`.
  - **G6 MuJoCo 1.5 mm mating**: **8/10 (80.0%)** (`XArm7 5/5`, `Panda 3/5`) vs `1/10 (10.0%)` open-loop (**+70.0 pp**, up **+10.0 pp**).
  - **G7 Non-prehensile**: MuJoCo **12/15 (80.0%, up +20 pp)** (`push 5/5`, `upright 5/5 at 0.00°`, `L-hook tool 2/5` up from `0%`); ManiSkill **12/30 (40.0%, up +10 pp)** (`PushCube 80%`, `PullCube 80%`, `PokeCube 40%`, `LiftPegUpright 40%`).
  - **G8 4-stage chained workshop**: Mock **3/5 (60%, up +20 pp)**; live **Codex CLI `gpt-6.2-sol`** **3/3 (100.0%)** full 4-stage physical completion (`44.0 mm` depth, `0.88 mm` radial err, `0.0°` tilt, `0.00 mm` final drawer, `10.21 s` mean ready).

## Released · `v0.3.0` — Universal Single-Arm Manipulation Engine

### Three New Orthogonal Zero-Privilege Manipulation Modes (`M2–M4`) & Chained Agents (`G5–G8`)
- **M2 · Online Screw-Axis Articulation (`rua/articulation/`)**: Probing + online 1-DoF prismatic/revolute screw-axis identification + compliant manifold tracking (`engine.articulate(...)` / DSL `articulate()`). On sealed 500 Hz MuJoCo holdout (**G5**, 60 paired episodes, seeds 100–104): **30/30 (100%)** joint-type classification (`0.02°–0.06°` axis error on doors/valves), **28/30 (93.3%)** overall (`XArm7` **15/15 = 100%**, `Panda` **13/15 = 86.7%**), and **8/10 (80.0%)** on hinged doors vs `1/10 (10.0%)` blind pull (**+70.0 pp**), plus zero-shot 6-DoF `i2rt_yam` transfer.
- **M3 · Tight-Clearance Compliant Mating (`rua/mating/`)**: Guarded touchdown + Archimedean spiral search + compliant lateral relaxation + 3 mm wedge backoff recovery (`engine.mate(...)` / DSL `mate()`). On sealed 500 Hz MuJoCo 1.5 mm clearance holdout under D435 noise (**G6**, 20 paired episodes): **7/10 (70.0%)** vs `1/10 (10.0%)` open-loop direct (**+60.0 pp**), with `XArm7` hitting **5/5 (100%)** (`45.0 mm` depth, `0.8 mm` radial error, `0.0°` tilt vs `0/5` open-loop).
- **M4 · Non-Prehensile Manipulation & Tool Frame Composition (`rua/nonprehensile/`)**: Closed-loop visual-servoing planar pushing (`push_object`), extrinsic uprighting (`upright_object`), virtual tool-tip SE(3) frame composition (`use_tool` / `ToolFrameAdapter`), and surface tracing (`trace_surface`). On sealed holdout (**G7**, 50 episodes): MuJoCo 15 cm ungraspable slab push **5/5 (100%)** vs `0/5 (0%)` open-loop, MuJoCo fallen-peg uprighting **4/5 (80%, `0.00°` tilt)**, ManiSkill 3.0 `PullCube-v1` **4/5 (80%)**, `PushCube-v1` **3/5 (60%)**, and `PokeCube-v1` (tool use) **2/5 (40%)**.
- **G8 · Long-Horizon Cross-Mode Workshop Agent**: Composes all four modes (`sense -> articulate(+180) -> sense -> grasp -> mate -> articulate(-180)`) inside one bounded DSL session on 500 Hz MuJoCo. Oracle mock reaches **5/5** Stages 1–3 (`44.0 mm` depth, `0.2–1.1 mm` radial error) and **2/5 (40%)** full 4-stage completion; live **Codex CLI `gpt-6.2-sol`** matches **5/5 (100%)** first-shot composition (`0` repairs, `13.09 s` ready) and **2/5 (40%)** full 4-stage physical completion; live **DSH `deepseek-flash`** hits `0 ProgramError` and **1/5 (20%)** full 4-stage completion.

## Released · `v0.2.1`

### Compiler-Guided Self-Healing Agents (`v0.2.1`)
- **DSL ergonomics & line-numbered compiler diagnostics** (`rua/program.py`): Non-motion `sense()` allowed before `tune()`, static checks for dormant `on_event` errors (`return`, subscript mutation, unknown settings), and actionable error messages.
- **Single-transaction compile-repair loop** (`rua/pipeline.py`, `rua/client.py`, `rua/sdk.py`): HAL-free `validate_source()` + off-HAL retry within the shared request deadline (`compile_retries=1` default).
- **Multi-model G4 holdout verification**: Frontier reasoning models reach `6/6 (100%)` in `8.28–9.69 s`; fast flash models jump from `60.0% -> 93.3% (+33.3 pp)` on 5-seed holdout with `0/30 ProgramError`.

### Core Engine & Simulation Validation (`v0.2.0`)
- **Zero-privilege contracts & packaging**: Two-zone AST hygiene firewall (`tests/unit/test_hygiene.py`), NumPy-only core wheel, Apache-2.0 license, GitHub Actions CI, and LeRobot / ROS 2 driver bridges with `SafetyWatchdog`.
- **G1–G3 Holdout validation**:
  - **G1 Cross-embodiment**: `92%` nominal / `92%` calibrated wiring / `80%` calibrated camera across 5 morphologies (`0%` without calibration); honest 10-robot asset audit.
  - **G2 Clutter & native tasks**: `88.0%` MuJoCo (`23.7×` faster planning than MPLib 0.1.1, `3.9×` lower force than top-down) and `85.0%` ManiSkill 3.0 (`6.1×` faster planning, 16 unseen YCB shapes).
  - **G3 Live recovery**: `40/40 (100%)` recovery across mid-air drop, knock, camera bump, and live rewiring (`50–200 ms` detection, `0` false alarms in 30 nominal trials).

## Planned · `v1.1+`

| Priority | Milestone | Verification Target |
| --- | --- | --- |
| 1 | **Physical bench validation** | Bring up SO-101, YAM, Franka, and UR5e via `LeRobotHAL` / `ROS2HAL` with measured jaw travel, calibration residuals, contact peaks, and 2 s post-release stability. |
| 2 | **Sub-millimetre side mating & stabilized bimanual insertion** | Close the ManiSkill 3.0 `PegInsertionSide-v1` / `PlugCharger-v1` horizon gap, raise G9 `bimanual_stabilize_insert` & `Dual-XArm7 dual_carry` to ≥80%, and improve `PullCubeTool-v1` / `PushT-v1` SE(2) planning. |
| 3 | **Learned grasp synthesis & dense VFM grounding** | Paired evaluation of Contact-GraspNet and SigLIP2/SAM2 alongside the pure-geometry and CLIP paths on identical frames, noise, and step budgets. |
| 4 | **Dexterous multi-finger in-hand manipulation** | Tactile and finger-level in-hand reorientation extending `MorphologyAnalyzer` 3–5 digit hands into closed-loop regrasping. |
