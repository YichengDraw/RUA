# RUA architecture

[Quickstart](../README.md#5-minute-quickstart) · [Benchmark protocol](BENCHMARKS.md) · [Driver guide](#writing-a-robot-driver) · [Roadmap](../ROADMAP.md)

A shelf transfer illustrates the two entry points. Give [`UniversalGraspPlaceEngine`](../rua/engine.py) a robot description, a live device and a target. It selects a grasp, checks that the same grasp can reach the shelf and executes the transfer. To let an agent change the destination during approach, give [`Session`](../rua/sdk.py) the same device and `engine.registry()`. The session owns the command loop while a provider generates a replacement program.

## Module map and two-zone firewall

The `v2.0.0` package contains **89 Python files**, including package initializers. The hardware abstraction layer (`RobotHAL` + `RobotAccessProtocol` in `rua/hal/rap.py`) separates device I/O from decisions, while the `v2.0.0` **Code-as-S0-Atomic-Skills + Two-Tier Physical Harness** (`rua/skills/` and `rua/harness/`) lives strictly inside **Zone 1** (pure Python stdlib + NumPy, zero `eval`/`exec`, zero simulator imports). An abstract syntax tree (AST) represents source code as nodes such as imports, calls and literals. [The hygiene tests](../tests/unit/test_hygiene.py) inspect these nodes and source text across `rua/`.

| Zone | Files | Responsibility |
| --- | ---: | --- |
| 1 · [Package root](../rua/__init__.py) | 20 | Public API, shared types, `UniversalManipulationEngine` entry point, `Session`, `AgenticSession` (`agentic.py`), offline HTML5 `studio.py` (`v2.0`), program, pipeline, events, registry, CLI (`rua inspect`, `rua skills`, `rua flywheel`, `rua studio`) and receipts |
| 1 · [skills](../rua/skills/__init__.py) | 9 | `v2.0.0` 500 Hz `S0` atomic skill substrate: typed `SkillCard` + `PatchSlot` (`inputs`/`outputs` ports), 5-combinator `SkillRegistry`/`BoundGraph` (`pipe`, `seq`, `par`, `select`, `recover`) with static dataflow checking, content-addressed `SkillCache` (`LibraryRef`, rollback, `N_forgotten == 0`), and **28 compact (`840–1,680 B`) skills** across **5 physical species** (`faults`, `dexterous`, `dynamic`, `aerial`, `locomotion`) |
| 1 · [harness](../rua/harness/__init__.py) | 5 | `v2.0.0` Two-Tier Physical Harness: AST-whitelisted non-`eval`/non-`exec` pure-NumPy IR compiler (`PatchSandbox`, `<= 40 LOC`, `< 2,000 B`, `< 500 us/step`, abs + slew clamps), async `Dispatcher` (Tier 1 JSON/DSL composition + Tier 2 micro-patch, `phase_fence` + `human_takeover` causal fence + `Watcher` hook), offline `Forge` (`N_forgotten == 0`), and `TrajectoryFlywheel` (`flywheel.py`, masked-prompt SFT/DPO/RL JSONL exporter) |
| 1 · [hal](../rua/hal/__init__.py), [providers](../rua/providers/__init__.py) | 4 + 5 | Sensor contract, unified cross-species `Describe / Read / Write` RAP protocol (`rap.py`), offline device, planner protocol, mock, HTTP and CLI transports |
| 1 · [primitives](../rua/primitives/__init__.py) except `manipulation.py` | 3 | Policy contracts, registry and basic joint, hold and jaw actions |
| 2 · [morphology](../rua/morphology/__init__.py), [calibration](../rua/calibration/__init__.py) | 4 + 3 | Robot topology, kinematics, actuator identification and camera fitting |
| 2 · [perception](../rua/perception/__init__.py), [grasp](../rua/grasp/__init__.py) | 4 + 3 | Scene reconstruction, optional VFM open-vocab grounding (`vfm.py`), grasp and placement candidates |
| 2 · [planning](../rua/planning/__init__.py), [recovery](../rua/recovery/__init__.py), [manipulation](../rua/primitives/manipulation.py) | 3 + 3 + 1 | 3D ESDF paths, event detection, retries and 11-primitive shared action runtime |
| 2 · [articulation](../rua/articulation/__init__.py), [mating](../rua/mating/__init__.py), [nonprehensile](../rua/nonprehensile/__init__.py) | 3 + 3 + 4 | Online 1-DoF screw-axis ID & manifold tracking (M2), compliant spiral mating (M3), planar pushing, uprighting, surface tracing & virtual tool-tip frames (M4) |
| 2 · [bimanual](../rua/bimanual/__init__.py) | 4 | Dual-arm `DualArmMuJoCoHAL`, capsule-pair `DualArmCollisionChecker`, and `BimanualCoordinator` for handoff, coupled dual-carry and stabilized insertion (M5) |
| 2 · [sim](../rua/sim/__init__.py), [hardware](../rua/hardware/__init__.py) | 4 + 4 | MuJoCo, ManiSkill, sensor noise, device bridges and safety limits |

**Zone 1** directly imports only standard-library modules, NumPy and RUA modules. [Package exports](../rua/__init__.py) resolve lazily. Importing `rua` or using the offline session requires only NumPy. Selecting the full engine pulls in Zone 2 geometry modules, some of which import SciPy at module load.

**Zone 2** has per-package dependency lists. Load simulator, vision-model and device SDKs inside the functions that need them. Morphology can read a compiled robot model at setup. Perception, grasp, planning, recovery and calibration cannot import the simulator. The checks also flag known privileged fields and APIs, dynamic code execution, private constants, credential removal and adapter filename forks.

The static checks work together with the runtime interface. The [benchmark wrapper](../benchmarks/baselines.py) passes observations and commands, while a separate [auditor](../benchmarks/auditor.py) reads physical truth. Keep contact extrema, simulator masks, object poses and cloned rollouts out of the policy. The labelled Tier-C oracle is an evaluation-only exception.

## From a robot description to a tool frame

1. **Split arm and hand.** [`MorphologyAnalyzer`](../rua/morphology/analyzer.py) walks active joint paths. Their shared prefix ends at the lowest common ancestor (LCA) of the finger branches. This gives the serial arm and candidate hand joints. A single chain needs an extra terminal-joint check. `from_urdf` returns one morphology and `from_mjcf` returns a list of independent arm morphologies.
2. **Measure the jaw.** The MJCF sweep samples nine actuator fractions, including coupled or tendon-driven motion. [Hand analysis](../rua/morphology/hand.py) tracks opposing collision patches on different fingers. Relative travel gives the closing axis. Projected inner surfaces give the aperture and contact region. The hand frame locates the tool centre point (TCP) relative to the wrist.
3. **Find the opposing digit.** With four or more digits, remove each root in turn and fit the remaining knuckle row by singular value decomposition (SVD). The best-aligned remaining row identifies the isolated thumb candidate. With three digits any two roots define a line, so the classifier uses root spacing and opposing motion.
4. **Predict geometry.** [Forward kinematics](../rua/morphology/kinematics.py) maps measured joints to link poses, capsule approximations and the TCP. Calibration, self-masking and clearance checks share this robot geometry.

## Online calibration

**Channel identification.** If a positive command on one port moves another joint backwards, the controller needs both a permutation and a sign. [`OnlineActuatorCalibrator`](../rua/calibration/actuators.py) can construct zero-mean probe sequences from a discrete cosine transform (DCT) basis. With three basis vectors, each channel gets a distinct direction on the unit sphere $S^2$. It matches encoder traces to probes by maximum absolute correlation under a one-to-one assignment, then estimates sign, gain and lag. `OnlineWiringWatcher` checks subsequent responses. The [G1 protocol](BENCHMARKS.md#g1-cross-embodiment) uses explicit positive and negative channel probes with the response fitter.

**Markerless camera pose.** [`SelfCalibCamera`](../rua/calibration/camera.py) pairs depth frames with encoder readings from several arm poses. A robust table-plane fit separates static support from moving links. With an initial camera pose and intrinsics it can fit link motion against the table reference. The general path uses iterative closest point (ICP) registration against forward-kinematic link capsules, downweighting depth outliers and optionally refining focal length. The output is a camera transform, intrinsics and a residual. Wrist calibration estimates the camera-to-wrist mount across poses.

Use `engine.calibrate_actuators(...)` and `engine.calibrate_fixed_camera(...)` when the corresponding mapping needs estimation. Calibration moves the robot. Keep probe motions within the device's operating envelope.

## From depth to a grasp and a destination

[`ScenePerceiver`](../rua/perception/scene.py) projects valid depths into a common frame. [Point-cloud processing](../rua/perception/pointcloud.py) removes robot points, filters noise, estimates the support plane and groups connected 3D points, optionally splitting edges by perceptual colour distance in CIELAB. Each cluster yields geometry, normals and an oriented bounding box. [`OpenVocabGrounder`](../rua/perception/vfm.py) resolves queries using colour, shape and spatial relations. An optional vision-language model can score image crops. Geometry remains available when the model is disabled or unavailable.

A pose in $SE(3)$ specifies a position and a rotation. [`GraspSynthesizer`](../rua/grasp/grasp_synth.py) samples opposing contacts, top, side and rim pinches, and enclosing multi-finger grasps. It checks aperture and the volume swept by the approaching hand. The engine tests inverse kinematics for candidate grasps **and** their destinations before committing to a transfer.

[`PlaceSynthesizer`](../rua/grasp/place_synth.py) preserves the tool pose relative to the grasped object. Let $O_g$ and $O_p$ be the object's world poses at grasp and placement, and $G_g$ the tool's world pose at grasp. The target tool pose is

$$
G_p = O_p\,O_g^{-1}\,G_g .
$$

$O_g^{-1}G_g$ expresses the tool in the object's frame. Applying $O_p$ moves the same grasp to the target. This assumes the object stays fixed in the hand.

| Mode | Geometric constraint |
| --- | --- |
| `upright` | Choose a stable orientation and support height at the target |
| `stack` | Fit the object footprint on another object's top |
| `pack` | Search for unoccupied space inside a container, accounting for the rim |
| `insert` | Match the projected footprint to the opening and check insertion clearance |
| `support` | Find an elevated surface with space for entry and retreat under a ceiling |
| `hold` | The engine moves the grasped object to an XYZ goal and maintains closure. This is a separate delivery mode from the five release modes. |

## Motion and recovery

[`ESDFBuilder`](../rua/planning/esdf.py) voxelizes obstacles and the table. Its 3D Euclidean signed distance field (ESDF) gives the distance to occupied or free space. [`MotionPlanner`](../rua/planning/planner.py) checks joint limits, link capsules, self-collision and any attached-object radius along the motion.

The planner first tests a direct joint path. When blocked, RRT-Connect grows two search trees from the start and goal until they meet. Shortcutting removes unnecessary bends. CHOMP-lite smooths the path using clearance gradients. The planner rechecks the resampled path and can return to the verified tree path if smoothing loses clearance. The result includes waypoints, minimum clearance, planner identity and success.

**Two clocks.** In the audited MuJoCo loop, the simulator advances at 500 Hz and the controller acts at 20 Hz. Each command spans 25 substeps. The monitor receives sensor updates at control ticks. The fast path keeps issuing commands during provider requests. [G3](BENCHMARKS.md#g3-live-recovery) reports simulation time to the first matching alarm. [G4](BENCHMARKS.md#g4-live-agent) measures wall time from request dispatch.

[`DisturbanceMonitor`](../rua/recovery/monitor.py) combines jaw motion, encoder tracking, available effort and changes in visual references. [`RecoveryStrategy`](../rua/recovery/engine.py) keeps the current phase, retry count and recovery outcome in a shared skill context and receipt.

| Signal | Local response |
| --- | --- |
| Slip | Tighten the grasp before resuming the carry |
| Drop | Open, retract, re-sense and return to approach |
| Obstruction | Back off and request a new path |
| Camera or motor fault | Refit the camera while holding or probe the actuator routing |
| Retry budget exhausted | Hold and signal escalation to the caller |

The G3 runner fixes the pinch and wrist orientation, adds a sensor-based target reacquisition step after a knock and controls the single retry. Those results apply to that configuration.

## Code-as-S0-Atomic-Skills & Two-Tier Physical Harness (`v2.0.0`)

`RUA v2.0.0` extends the two-clock architecture beyond tabletop arms into **500 Hz cross-species physical intelligence** across **5 distinct physical species** (`dexterous multi-finger hands`, `dynamic acrobatic & ballistic dual-arm systems`, `zero-URDF blind-body manipulators`, `aerial SE(3) quadrotors`, and `12-DoF torque-controlled quadrupeds`):

```mermaid
flowchart TB
    subgraph FAST["500 Hz Real-Time Control Loop (Deterministic Pure NumPy · Zone 1)"]
        OBS["RAP Describe/Read/Write Sensor Obs<br/>(Encoders, IMU, Pose · Zero Privilege)"] --> BG["BoundGraph of S0 Atomic Skills<br/>(pipe · seq · par · select · recover)"]
        BG --> PS["Optional Tier-2 PatchSlot<br/>(AST-IR Compiled · <=40 LOC · Clamped & Slew-Limited)"]
        PS --> ACT["500 Hz Actuator Command"]
    end
    subgraph SLOW["Asynchronous Off-HAL Physical Harness (Non-Blocking · Atomic Tick Swap)"]
        D["Dispatcher"] -->|"Tier 1: 1-Line JSON/DSL Skill Composition"| R["SkillRegistry (28 Compact S0 Skills · 5 Species)"]
        D -->|"Tier 2: Bounded Micro-Patch (1-Retry Feedback)"| SB["PatchSandbox (Pure AST Interpreter · Zero eval/exec)"]
        SB -->|"Verified Delta -> Atomic Swap"| PS
        R -->|"Verified Graph -> Atomic Swap"| BG
        F["Offline Forge & SkillCache"] -->|"LibraryRef Pin · Regression Gate (N_forgotten == 0)"| R
    end
    OBS -.->|"Causal Residual / Fault Events"| D
```

1. **Compact 500 Hz S0 Atomic Skill Substrate ([`rua/skills/`](../rua/skills/__init__.py))** — 28 pure-NumPy skills (`840–1,680 B` each) organized into five cross-species families:
   - **`faults`** (`probe_kinematics_blind`, `update_local_jacobian`, `detect_fault_and_mask`, `reduced_dof_solve`, `fist_push_to_goal`, `fist_turn_valve`): Zero-URDF blind self-calibration, forgetting-factor RLS Jacobian tracking, causal encoder-residual fault masking, and reduced-DoF non-prehensile control.
   - **`dexterous`** (`detect_finger_fault`, `hand_cradle_guard`, `tri_finger_gait`, `dual_finger_pinch_spin`, `wrist_assist_roll`): Causal 2-finger lock/sever detection (`40 ms`) and graceful survival gaits for 24-DoF Shadow Hand and 16-DoF Allegro Hand.
   - **`dynamic`** (`ballistic_launch_profile`, `parabolic_impact_predict`, `soft_catch_impedance`, `upright_pole_lqr`, `dynamic_slalom_reference`, `tray_accel_servo`): Dual-arm ballistic toss-and-catch (`>= 150 ms` free flight) and unattached inverted-pole high-speed S-curve balancing.
   - **`aerial`** (`estimate_body_motion`, `wind_observer_ff`, `gate_spline_track`, `se3_attitude_wind_hold`, `precision_hover_drop`, `rotor_allocate`): Bandwidth-separated SE(3) geometric attitude control, 3D storm wind observer (`3.4–4.1 m/s²`), and quadrotor motor mixing.
   - **`locomotion`** (`estimate_base_attitude`, `detect_leg_fault`, `trot_gait_phase`, `body_balance_posture`, `quadruped_leg_ik`): Closed-form 3-DoF analytical leg IK, causal lock/sever leg fault detection (`36–44 ms`), automatic diagonal-trot to 3-legged tripod limp switching, and roll/pitch posture stabilization for 12-DoF torque-controlled quadrupeds (`Unitree Go2`).
2. **Unified Cross-Species RAP Protocol ([`rua/hal/rap.py`](../rua/hal/rap.py))** — Every physical embodiment exposes the exact same 3-method **`Describe / Read / Write`** contract (`SpeciesDescriptor`, typed `ActionBound` limits, deterministic `to_capabilities()`), keeping per-species adapter overhead thin (`65–95 LOC`) while sharing 100% of `Dispatcher`, `PatchSandbox`, `SkillCache`, `Forge`, `Studio`, and `Flywheel`.
2. **Non-`eval`/Non-`exec` AST Patch Sandbox ([`rua/harness/sandbox.py`](../rua/harness/sandbox.py))** — Parses candidate Tier-2 micro-patches (`<= 40 LOC`, `< 2,000 B`) with `ast.parse`, rejects imports/loops/dunders/disallowed calls, and evaluates the AST directly over NumPy arrays inside a bounded operation budget with hard output bounds, slew-rate clamps, and per-tick `500 us` overrun watchdogs (automatically disarming any overrunning patch).
3. **Asynchronous Two-Tier `Dispatcher`, Causal Fence & `Forge` ([`rua/harness/dispatcher.py`](../rua/harness/dispatcher.py), [`rua/harness/forge.py`](../rua/harness/forge.py))** — Tier 1 composes verified `S0` skill graphs in a single JSON/DSL expression with static dataflow & actuator-port verification; Tier 2 injects bounded residual micro-patches into typed `PatchSlot`s with 1-retry compiler feedback. Physics never pauses while an LLM replies: proposals swap atomically at the next 500 Hz tick boundary, guarded by a **three-axis Causal Context Fence** (`library_ref_id`, `capability_version`, and `phase_fence` + `human_takeover` + `Watcher` transition hook) so stale or operator-overridden proposals are discarded cleanly. Every episode honestly records `model_activated`, `delta_loc`, `request_to_ready_s`, `step_us_p95`, and `deadline_miss_rate`. Content-addressed `SkillCache` and `Forge` enforce **`N_forgotten == 0`** across regression suites—acting as the **FDE Field Scene-Eval Interface** where every factory edge case becomes an immutable physical audit predicate rather than a brittle prompt hack.
4. **Harness Shelf-Life Stratification & Progressive Skill Removal** — RUA explicitly separates **Long-Lived Physical Infrastructure** (hardware contracts, 500 Hz `Physics & Fault Kernels` such as SE(3) attitude/wind observer, discrete LQR, RLS blind Jacobian, causal fault masking, `PatchSandbox`, and `Causal Fence`) from **Thin / Ephemeral Task Skills** (`fist_push_to_goal`, `fist_turn_valve`, task schedules) designed to thin out and be removed progressively as frontier foundation models (`GPT-6.x`, `Qwen3.8+`, `π1`-class models) grow stronger—making RUA a ship that rises with foundation model scaling rather than a temporary crutch.
5. **Structured Embodied Data Flywheel ([`rua/harness/flywheel.py`](../rua/harness/flywheel.py), `rua flywheel`)** — Every SHA-256 verified execution receipt automatically exports into training-ready SFT/RL and paired DPO JSONL datasets with **`masked_prompt`** (stripping intermediate compiler-repair chatter so next-generation S2+S1 / RL / VLA models learn clean direct recovery), `advantage` (`+1.0` / `-1.0`), and exact `(benchmark, condition, seed)` matched `(chosen, rejected)` preference pairs.

## Universal manipulation modes (`v1.2.0`–`v1.3.0`)

`UniversalManipulationEngine` (backwards-compatible alias `UniversalGraspPlaceEngine`) unifies four single-arm zero-privilege manipulation modes over the same `RobotHAL`, morphology, ESDF planner, and bounded DSL runtime, while `BimanualCoordinator`, `AgenticSession`, `OpenVocabGrounder`, and `rua studio` extend RUA to dual-arm coordination, closed-loop agentic replanning, open-vocabulary grounding, and offline cryptographic receipt inspection:

1. **M1 · Prehensile Grasp & Place (`pick_and_place`)** — 6-DoF grasp synthesis, coupled placement feasibility, 3D ESDF RRT-Connect + CHOMP-lite transit, low-resolution sparse-scene cluster recovery, and 500 Hz disturbance recovery.
2. **M2 · Articulated Manipulation (`articulate` · [`rua/articulation/`](../rua/articulation/__init__.py))** — Localizes handles from RGB-D geometry/colour without URDF joint metadata, probes to collect initial displacement samples, fits a 1-DoF prismatic or revolute screw axis online via [`ScrewAxisIdentifier`](../rua/articulation/screw_id.py), and tracks the tangent manifold compliantly while damping transverse residual load and caching the discovered axis for signed closing strokes.
3. **M3 · Tight-Clearance Compliant Mating (`mate` · [`rua/mating/`](../rua/mating/__init__.py))** — Fits the socket rim plane and opening from noisy RGB-D (`estimate_socket_entry_from_cloud`, including bezel-slab vertical midpoint recovery on oblique side faces), performs guarded axial touchdown to measure the physical contact plane, searches via an Archimedean spiral ([`SpiralSearchPolicy`](../rua/mating/spiral_search.py)) with tendon-safe unloaded transfer lifts, progressive light probes, anchored jaw-collapse guards, counterbore-ledge spiral resumption, compliant lateral relaxation, and wedge backoff recovery.
4. **M4 · Non-Prehensile Manipulation & Tool Composition (`push_object`, `upright_object`, `use_tool`, `trace_surface` · [`rua/nonprehensile/`](../rua/nonprehensile/__init__.py))** — Closed-loop visual-servoing planar pushing and pulling for ungraspable/large objects, extrinsic uprighting of fallen bars (`upright.py`), compliant surface tracing, and SE(3) virtual tool-tip frame composition ([`ToolFrameAdapter`](../rua/nonprehensile/tool_frame.py), with secondary-axis recovery for tail-occluded L-hooks and linear cantilever-droop self-masking for poking tools).
5. **M5 · Dual-Arm Bimanual Coordination ([`rua/bimanual/`](../rua/bimanual/__init__.py))** — [`BimanualCoordinator`](../rua/bimanual/coordinator.py) pairs two zero-privilege arms across [`DualArmCollisionChecker`](../rua/bimanual/collision.py) (exact capsule-pair clearance between moving links + held objects) and executes three coordinated primitives: **re-grasp handoff** with verified shared-hold substeps, **coupled rigid-bar dual-carry** with elevated-hover ESDF transit, minimal-tilt sub-arc re-pitching, and corner-clearance verification, and **stabilized bimanual mating** where Arm A anchors a loose housing corner with calibrated preload while Arm B runs quantile-yaw-aligned compliant spiral search with counterbore resumption.
6. **Closed-Loop Multi-Turn Agentic Runtime ([`rua/agentic.py`](../rua/agentic.py))** — [`AgenticSession`](../rua/agentic.py) wraps the two-clock `Session` with an explicit `observe -> plan -> execute -> verify -> replan` loop using structured, zero-privilege `summarize_scene()` JSON state diffs (never raw ground truth) so live LLMs detect unexpected obstacles (e.g., blocked target zones or surprise relocations) and generate corrective multi-turn DSL programs.
7. **Open-Vocabulary VFM Grounding ([`rua/perception/vfm.py`](../rua/perception/vfm.py))** — [`OpenVocabGrounder`](../rua/perception/vfm.py) pairs 3D point-cloud clustering and relational geometry with optional zero-shot Vision-Language scoring (CLIP / SigLIP / OpenCLIP via `transformers` on multi-view crops) while transparently falling back to deterministic geometry whenever VFM weights are absent.
8. **Offline Studio Receipt Inspector ([`rua/studio.py`](../rua/studio.py))** — `rua studio <receipts/> --export report.html` generates a zero-dependency, self-contained HTML5 dashboard that verifies canonical SHA-256 digests client-side, renders interactive 3D/top-down trajectories, compares multi-turn agentic diffs, and inspects G1–G11 receipts completely offline.

## Bounded programs and live amendments

A `PlannerProvider` returns program text. [`program.py`](../rua/program.py) interprets an allowlisted Python syntax subset as a domain-specific language (DSL). The source limit is 16 KiB, the tree limit is 4,096 nodes, the interpreter budget is 8,192 operations and a plan has 1–256 commands. Registered Python policies and drivers are trusted application code.

[`Pipeline`](../rua/pipeline.py) checks symbolic arguments, numeric bounds, integer fields and required capabilities before swapping the queue. Its HAL-free helper `validate_source()` runs inside the off-HAL planning worker (`Session(..., compile_retries=1)`), feeding line-numbered compiler diagnostics back to the provider within the same request deadline while the robot holds live standby. [`EventPolicy`](../rua/events.py) invokes `on_event(event, state, params)` with the current observation-derived state and resolved settings. A valid local replacement takes effect as a unit. If the hook returns no commands, the session can request a new plan. The provider worker handles generation and the run thread owns device commands.

The default registry exposes `hold`, `move_joint` and `grip`. `engine.registry()` exposes **11 manipulation primitives** — `sense`, `calibrate`, `move_pose`, `grasp`, `place`, `recover`, `articulate`, `mate`, `push`, `upright`, and `trace_surface` — through [`ManipulationRuntime`](../rua/primitives/manipulation.py). For example, the [G8 workshop benchmark](../benchmarks/gauntlet8_workshop_agent.py) chains four stages across M1–M3 in a single bounded program:

```python
sense()
articulate("handle", target_mm=180)
sense()
grasp("red", squeeze_mm=3)
mate("socket", search_radius_mm=15, depth_mm=32)
articulate("handle", target_mm=-180)
```

To add an action, register a class with a [`PrimitiveSpec`](../rua/primitives/base.py), configure each invocation in `bind(hal, params)` and return one `ControlOutput` from `step(obs, context)`. The host sends the final command even when its `done` flag is true. Inspect `registry.describe()` to see what an agent can tune.

## Writing a robot driver

1. Implement [`RobotHAL`](../rua/hal/contract.py) with `capabilities`, `reset(*, seed=None)`, `observe()`, `step(action, *, mode="joint_pos")` and `close()`. Advertise actual action modes, sensor availability, arm count and degrees of freedom. A live session requires `live_physics=True`.
2. Return immutable `RobotObservation` snapshots with monotonic nanosecond timestamps. Keep the same joint order for position `q`, velocity `dq` and optional effort. Convert angular channels to radians and jaw separation to metres. Expose a `gripper_width_index` only for a compatible command channel.
3. Provide `CameraFrame` data as aligned `uint8` RGB and `float32` metric depth. Encode missing returns as zero. The optional 3 × 3 intrinsics describe projection. The 4 × 4 extrinsics map **camera to world** or **camera to wrist**. Keep acquisition timestamps at or before the observation time.
4. Configure [`SafetyLimits`](../rua/hardware/safety.py) per device. [`LeRobotHAL`](../rua/hardware/lerobot_hal.py) and [`ROS2HAL`](../rua/hardware/ros2_hal.py) already inherit `SafetyWatchdog`. For a custom driver return `SafetyWatchdog(driver, limits=limits, fk_fn=fk)`. Effort checks need measurements and limits. Workspace checks need forward kinematics and bounds. The software heartbeat runs on calls to `observe` and `step`. Keep an independent device stop available if the host stops responding.
5. Register a factory locally with `@rua.register_hal("bench_arm")` or publish it under `[project.entry-points."rua.adapters"]`. [`rua.list_hals()`](../rua/registry.py) lists names without loading every driver. Pass device settings to `rua.make_hal(...)` and give the resulting instance to `Session`, which closes it and the provider on exit.

The [hardware tests](../tests/unit/test_sim_hardware.py) use test devices and transports. Check observation units, direction, jaw scale, latency and watchdog trips before enabling trajectories on a physical bench. The [roadmap](../ROADMAP.md) tracks hardware validation.

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests/unit/test_hygiene.py tests/unit/test_hal_contract.py tests/unit/test_sim_hardware.py
python -m pytest -q
```
