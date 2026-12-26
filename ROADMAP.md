# RUA Roadmap

[English](README.md) · [简体中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md)

## Released · `v0.2.1`

### Core Engine & Simulation Validation (`v0.2.0`)
- **Zero-privilege contracts & packaging**: Two-zone AST hygiene firewall (`tests/unit/test_hygiene.py`), NumPy-only core wheel, Apache-2.0 license, GitHub Actions CI, and LeRobot / ROS 2 driver bridges with `SafetyWatchdog`.
- **Universal manipulation stack**: URDF/MJCF morphology analysis, online actuator-wiring & markerless camera calibration, noisy RealSense D435 RGB-D perception, 6-DoF grasp/place synthesis, 3D ESDF RRT-Connect + CHOMP-lite planning, and 500 Hz disturbance monitoring & recovery.
- **Four-Gauntlet holdout validation**:
  - **G1 Cross-embodiment**: `92%` nominal / `92%` calibrated wiring / `80%` calibrated camera across 5 morphologies (`0%` without calibration); honest 10-robot asset audit.
  - **G2 Clutter & native tasks**: `88.0%` MuJoCo (`23.7×` faster planning than MPLib 0.1.1, `3.9×` lower force than top-down) and `85.0%` ManiSkill 3.0 (`6.1×` faster planning, 16 unseen YCB shapes).
  - **G3 Live recovery**: `40/40 (100%)` recovery across mid-air drop, knock, camera bump, and live rewiring (`50–200 ms` detection, `0` false alarms in 30 nominal trials).

### Compiler-Guided Self-Healing Agents (`v0.2.1`)
- **DSL ergonomics & line-numbered compiler diagnostics** (`rua/program.py`): Non-motion `sense()` allowed before `tune()`, static checks for dormant `on_event` errors (`return`, subscript mutation, unknown settings), and actionable error messages.
- **Single-transaction compile-repair loop** (`rua/pipeline.py`, `rua/client.py`, `rua/sdk.py`): HAL-free `validate_source()` + off-HAL retry within the shared request deadline (`compile_retries=1` default).
- **Multi-model G4 holdout verification**: Frontier reasoning models reach `6/6 (100%)` in `8.28–9.69 s`; fast flash models jump from `60.0% -> 93.3% (+33.3 pp)` on 5-seed holdout with `0/30 ProgramError`.

## Planned · `v0.3+`

| Priority | Milestone | Verification Target |
| --- | --- | --- |
| 1 | **Physical bench validation** | Bring up SO-101, YAM, Franka, and UR5e via `LeRobotHAL` / `ROS2HAL` with measured jaw travel, calibration residuals, contact peaks, and 2 s post-release stability. |
| 2 | **Optional learned perception & grasp backends** | Paired evaluation of Contact-GraspNet and SigLIP2 alongside the pure-geometry path on identical frames, noise, and step budgets. |
| 3 | **Dexterous multi-finger manipulation** | Tactile & finger-level primitives for in-hand reorientation and slip recovery on held-out objects. |
| 4 | **Bimanual coordination** | Dual-arm handoffs and shared-load transport with inter-arm collision checking and single-hand drop recovery. |
