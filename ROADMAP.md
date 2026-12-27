# RUA Roadmap

[English](README.md) · [简体中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md)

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

## Planned · `v0.4+`

| Priority | Milestone | Verification Target |
| --- | --- | --- |
| 1 | **Physical bench validation** | Bring up SO-101, YAM, Franka, and UR5e via `LeRobotHAL` / `ROS2HAL` with measured jaw travel, calibration residuals, contact peaks, and 2 s post-release stability. |
| 2 | **Sub-millimetre side mating & L-hook tool mastery** | Close the ManiSkill 3.0 `PegInsertionSide-v1` / `PlugCharger-v1` horizon gap, improve L-hook `PullCubeTool-v1` / `nonprehensile_tool` clearance & `PushT-v1` SE(2) planning, and raise G8 Stage 4 drawer-close reach to ≥80%. |
| 3 | **Optional learned perception & grasp backends** | Paired evaluation of Contact-GraspNet and SigLIP2 alongside the pure-geometry path on identical frames, noise, and step budgets. |
| 4 | **Dexterous multi-finger & bimanual manipulation** | Tactile & finger-level in-hand reorientation plus dual-arm handoffs and shared-load transport with inter-arm collision checking. |
