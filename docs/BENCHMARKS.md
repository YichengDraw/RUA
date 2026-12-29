# RUA v2.0.0 · Benchmark protocol and results

[Overview](../README.md) · [`v2.0.0` Five-Species Holdout (`G12–G16`, `800–804`)](#v200-five-species-sealed-holdout-g12g16-seeds-800804) · [Offline Forge & Skill Removal](#live-offline-forge-n_forgotten--0--progressive-skill-removal-v200) · [`v2.0.0` 67-Receipt SHA-256 Ledger](#v200-67-receipt-sha-256-ledger) · [`v1.3.0` Holdout (`G1–G11`, `600–604`)](#v130-sealed-holdout-g1g11-seeds-600604) · [Reproduce](#reproduce)

These sealed holdout runs measure **sixteen physical benchmarks (`G1–G16`)** across **five physical species** in live 500 Hz MuJoCo 3.16 and ManiSkill 3.0 simulation. Below, the **`v2.0.0` Fresh Sealed Holdout (`seeds 800–804` / `800–802`, `1,034` episodes across `67/67` SHA-256 verified receipts)** evaluates the frozen `v2.0.0` **Code-as-S0-Atomic-Skills + Two-Tier Physical Harness** (`cd4d862` / `a34a810` / `6bc54fc`) across **5 live LLMs × 3 paradigms** (`Static S0`, `Scratch-Coding LLM`, `RUA Tier 1`, `RUA v2.0`), **1× real-time Cold Start**, **live 500 Hz `Offline Forge` (`N_forgotten == 0`)**, **3-level `Progressive Skill Removal`**, and **`G9` legacy zero-regression (`9/9 = 100%`)**—followed by preserved `v1.3.0` (`600–604`), `v1.2.0` (`500–504`), `v1.1.0` (`400–404`), `v1.0.0` (`300–304`), and `v0.2.0–v0.3.0` historical archives.

## `v2.0.0` Five-Species Sealed Holdout (`G12–G16`, seeds `800–804`)

All `v2.0.0` trials execute on untouched sealed holdout seeds (`800–804` for Static S0, Mock, and Forge holdout; `800–802` / `800–801` for live multi-model API sweeps) with zero simulator privileges and strict external 500 Hz auditing (`qualified_success` requires BOTH physical task completion AND real-time compliance `step_us_p95 < 2,000 us`, deadline miss `< 5%`). All 67 JSON receipts pass canonical SHA-256 verification and are bundled into the offline `rua_v20_studio.html` inspector (`4.06 MB`, `0` external links, `0` private leaks) and `rua_v20_flywheel.jsonl` dataset (`1.63 MB`, `579` masked-prompt SFT/RL + `84` matched DPO pairs) attached to Release `v2.0.0`.

### Five-Species × Five-Model × Three-Paradigm Matrix & Factory Economics (`G12–G16`)

| Model / Paradigm | G12 Dexterous (Shadow/Allegro) | G13 Dynamic Acrobatics | G14 Blind Body (Zero-URDF) | G15 Aerial Storm (Skydio X2) | G16 Quadruped (Unitree Go2) | **Macro SR** | Mean Ready | Mean ΔLOC | Mean Out Tok | `p95` Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Static S0** (0 LLM, `n=130`) | 10.0% | 30.0% | 10.0% | 50.0% | 30.0% | **26.0%** | 0.0 s | 0.0 | 0 | 209 us |
| **GPT-6.3 Astra** · Scratch-Coding (`n=36`) | 0.0% | 0.0% | 0.0% | 37.5% | 0.0% | **7.5%** | 104.0 s | 48.1 | 451 | 53 us |
| **Qwen 3.8 Flash** · Scratch-Coding (`n=36`) | 62.5% | 0.0% | 0.0% | 0.0% | 0.0% | **12.5%** | 30.6 s | 114.4 | 3,033 | 58 us |
| **GPT-6.2 Sol** · Scratch-Coding (`n=20`) | — | 0.0% | — | 75.0% | 0.0% | **25.0%** | 61.3 s | 98.8 | 1,116 | 111 us |
| **GPT-6.3 Astra · RUA Tier 1** (`n=56`) | 81.2% | 75.0% | **50.0%** | **100.0%** | 41.7% | **69.6%** | 20.5 s | **1.0** | **103** | 278 us |
| **Qwen 3.8 Flash · RUA Tier 1** (`n=56`) | **100.0%** | 50.0% | 37.5% | 75.0% | 41.7% | **60.8%** | **3.7 s** | **0.9** | 260 | 281 us |
| **Qwen 3.8 Flash · RUA v2.0** (`n=62`) | **100.0%** | 66.7% | 25.0% | **91.7%** | 50.0% | **66.7%** | **3.7 s** | **2.7** | 803 | 270 us |
| **GPT-6.3 Astra · RUA v2.0** (ungated T2, `n=62`) | 68.8% | **83.3%** | 12.5%\* | **100.0%** | **58.3%** | **64.6%** | 20.4 s | 7.2 | 177 | 313 us |
| **GPT-6.2 Sol · RUA v2.0** (`n=62`) | **87.5%** | 50.0% | **50.0%** | 75.0% | 33.3% | **59.2%** | 14.0 s | 5.1 | 202 | 300 us |
| **GPT-6 Sol · RUA v2.0** (`G12–G15`, `n=50`) | **87.5%** | 50.0% | 43.8% | 83.3% | — | **66.1%** | 15.9 s | 4.5 | 135 | 275 us |
| **Qwen 3.8 Omni · RUA v2.0** (`G12–G15`, `n=50`) | 81.2% | 66.7% | 18.8% | 83.3% | — | **62.5%** | 5.3 s | 7.9 | 898 | 228 us |
| **RUA v2.0 Mock** (Ref Upper-Bound, `n=130`) | 77.5% | 90.0% | 42.5% | 100.0% | 60.0% | **74.0%** | 0.0 s | 3.7 | 0 | 308 us |

### G16 · 5th Physical Species: 12-DoF Menagerie `Unitree Go2` Quadruped Breakdown (`seeds 800–804` / `800–802`)

[Runner](../benchmarks/gauntlet16_quadruped_fault.py) · 500 Hz torque-controlled MuJoCo Menagerie `unitree_go2/go2.xml` · noisy IMU + 12D encoders + foot forces · external audit: walk `>= 1.80 m` (healthy) / `>= 1.20 m` (faulted), `base_z >= 0.165 m`, `tilt <= 42°`, `step_us_p95 < 2,000 us`.

| Model & Paradigm | Seeds | Healthy | Single-Leg Lock | Single-Leg Sever (`0 Nm`) | Ice Slip (`μ=0.18`) + Fault | **Overall G16** | Activation | Mean Ready | Mean ΔLOC | `p95` Step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Static S0** (0 LLM) | `800–804` | 100% | 20% | 0% | 0% | **30.0%** | 0% | — | 0.0 | 215 us |
| **GPT-6.3 Astra · Scratch** | `800–801` | 0% | 0% | 0% | 0% | **0.0%** | 0% | 120.1 s | 0.0 | — |
| **GPT-6.2 Sol · Scratch** | `800–801` | 0% | 0% | 0% | 0% | **0.0%** | 62% | 96.0 s | 87.9 | 109 us |
| **Qwen 3.8 Flash · Scratch** | `800–801` | 0% | 0% | 0% | 0% | **0.0%** | 100% | 26.0 s | 124.6 | 45 us |
| **GPT-6.3 Astra · RUA T1** | `800–802` | 100% | 33% | 33% | 0% | **41.7%** | 100% | 17.6 s | 1.0 | 363 us |
| **Qwen 3.8 Flash · RUA T1** | `800–802` | 100% | 33% | 33% | 0% | **41.7%** | 100% | 3.3 s | 1.0 | 369 us |
| **Qwen 3.8 Flash · RUA v2.0** | `800–802` | 100% | **67%** | 33% | 0% | **50.0%** | 83% | **2.7 s** | 0.8 | 331 us |
| **GPT-6.2 Sol · RUA v2.0** | `800–802` | 67% | **67%** | 0% | 0% | **33.3%** | 100% | 14.1 s | 4.2 | 394 us |
| **GPT-6.3 Astra · RUA v2.0** | `800–802` | **100%** | **67%** | **33%** | **33%** | **58.3%** | **100%** | 16.7 s | 6.9 | 412 us |
| **RUA v2.0 Mock** (Ref) | `800–804` | 100% | **100%** | **40%** | 0% | **60.0%** | 100% | 0.0 s | 4.0 | 395 us |

### Live `Offline Forge` (`N_forgotten == 0`) & `Progressive Skill Removal` (`v2.0.0`)

#### A. Live 500 Hz `Offline Forge` Self-Evolution on `G14` Blind-Body (`dev 0–1 -> sealed holdout 800–804`, `40` eps)

[Runner](../benchmarks/gauntlet_forge_evolution.py) · Real `rua.harness.Forge` + `SkillCache` + `PatchSandbox` regression gate (`N_forgotten == 0` strictly enforced on dev before promotion).

| Provider / Model | Candidates Eval | Promoted (`SkillCache`) | Regressions Blocked (Cases) | `push_box` Dev → Holdout | `turn_valve` Dev → Holdout | **Overall Sealed Holdout** | Holdout `N_forgotten` | `LibraryRef` |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| **Incumbent Fixed Tier 1 (`v1`)** | 0 | 0 | 0 | `25.0%` → `20.0%` | `62.5%` → `25.0%` | **22.5%** | 0 | `a6a20076da005b27` |
| **Ungated Zero-Shot Tier 2 (`Astra`)** | — | — | 0 | — | — | **12.5%** (collapsed) | — | — |
| **Live `GPT-6.3 Astra` + Forge** | 8 (`530` out tok) | **3** (`v4`) | **4 (`10` cases)** | `25.0% -> 50.0%` → `15.0%` | `62.5% -> 87.5%` → **`45.0%` (+20 pp, `0` forg)** | **30.0% (+17.5 pp vs ungated T2)** | 2 (`push_box` 2-seed dev overfit) | `524344db2e2f1e90` |
| **Reference `Mock` + Forge** | 4 | **2** (`v3`) | **2 (`4` cases)** | `25.0% -> 37.5%` → `20.0%` | `62.5% -> 75.0%` → **`65.0%` (+40 pp, `0` forg)** | **42.5% (+20.0 pp)** | 2 (`push_box`) | `aa5f96ef2c260ba7` |
| **Live `Qwen 3.8 Flash` + Forge** | 8 | 0 (`v1`) | 0 (`8/8` AST caught) | `25.0%` → `20.0%` | `62.5%` → `25.0%` | **22.5% (`0` harm)** | **0** | `a6a20076da005b27` |

#### B. 3-Level `Progressive Skill Removal` Ablation (Harness Shelf-Life Stratification, `seeds 800–802`)

[Runner](../benchmarks/gauntlet_skill_removal.py) · Mid-level skills (`wind_observer_ff` on `G15`; `body_balance_posture` on `G16`) are literally deleted from `SkillRegistry` in Level 1.

| Model | `G15` Storm: **L0 Full S0** | `G15` Storm: **L1 (`wind_observer_ff` DELETED)** | `G15` Storm: **L2 Scratch** | `G16` Leg Lock: **L0 Full S0** | `G16` Leg Lock: **L1 (`body_balance_posture` DELETED)** | `G16` Leg Lock: **L2 Scratch** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPT-6.3 Astra** | **100.0%** | **33.3%** | 37.5% (`G15` all) | **66.7%** | **66.7%** | **0.0%** |
| **GPT-6.2 Sol** | **75.0%** | **66.7%** | 75.0% (`G15` all) | **66.7%** | **66.7%** | **0.0%** |
| **Qwen 3.8 Flash** | **91.7%** | **33.3%** (`26-LOC AST patch`) | **0.0%** | **66.7%** | **66.7%** | **0.0%** |

#### C. 1× Real-Time Cold Start (0 Pause) & `G9` Legacy Zero-Regression (`N_forgotten == 0`)

- **Cold Start (`1×` wall-clock pacing, `seeds 800–801`)**: On `G15 Storm Gates` (`10 s` flight), **`Qwen 3.8 Flash` (`2.7 s` ready)** achieves **`100%` mid-flight activation and `50.0%` physical pass**, while slower **`GPT-6.3 Astra` (`~20 s` ready)** achieves **`0%` activation / `0.0%` pass** during the `10 s` flight; on `G12` (`6 s` rotation), `Qwen 3.8 Flash` activates `100%` (`4.7 s`) vs Astra `0%`.
- **Legacy `G9` Zero-Regression (`g9_zero_regression_check.json`, `Dual-Panda`, `seeds 0–2`)**: **`9/9 (100.0%)`** (`handoff 3/3`, `dual_carry 3/3 @ 0.00° tilt`, `stabilized_insert 3/3 @ 6.83 mm drift vs 32.02 mm unassisted`) vs `0/9` single-arm (**`N_forgotten == 0`**).

### `v2.0.0` 67-Receipt SHA-256 Ledger

<details>
<summary>Expand all 67/67 SHA-256 verified <code>v2.0.0</code> receipts (<code>1,034</code> episodes)</summary>

| Receipt File | Episodes | Key Result | Canonical SHA-256 (`[:16]`) |
| --- | ---: | --- | --- |
| `ablation_l1_astra63_holdout.json` | 6 | qual 50.0% | `eefcb3bc9426c3d7` |
| `ablation_l1_qwen38flash_holdout.json` | 6 | qual 50.0% | `d68c53bc0ff857f6` |
| `ablation_l1_sol62_holdout.json` | 6 | qual 66.7% | `dc85c35e774f0296` |
| `forge_evolution_g14_astra63_holdout.json` | 80 | hold 22.5% -> 30.0% (prom=3, blk=4) | `08d514415597bfbe` |
| `forge_evolution_g14_mock_holdout.json` | 80 | hold 22.5% -> 42.5% (prom=2, blk=2) | `6a1b934a4f5d9601` |
| `forge_evolution_g14_qwen38flash_holdout.json` | 80 | hold 22.5% -> 22.5% (prom=0, blk=0) | `bbc93a55c673825c` |
| `g12_cold_astra63_holdout.json` | 2 | qual 0.0% | `15fee57c4a5fa2ae` |
| `g12_cold_qwen38flash_holdout.json` | 2 | qual 0.0% | `43a514934884977c` |
| `g12_rua_t1_astra63_holdout.json` | 16 | qual 81.2% | `05a1fa1de7de54a6` |
| `g12_rua_t1_qwen38flash_holdout.json` | 16 | qual 100.0% | `b525b0b3fc1e7316` |
| `g12_rua_v2_astra63_holdout.json` | 16 | qual 68.8% | `1ef1f58c795d913c` |
| `g12_rua_v2_mock_holdout.json` | 40 | qual 77.5% | `06910f13bd5631e5` |
| `g12_rua_v2_qwen38flash_holdout.json` | 16 | qual 100.0% | `da8891c90eaf0a76` |
| `g12_rua_v2_qwen38omni_holdout.json` | 16 | qual 81.2% | `69bdb8abdef510c9` |
| `g12_rua_v2_sol60_holdout.json` | 16 | qual 87.5% | `8c0b2df9d3a32d00` |
| `g12_rua_v2_sol62_holdout.json` | 16 | qual 87.5% | `9711cd99dbf57a41` |
| `g12_scratch_astra63_holdout.json` | 8 | qual 0.0% | `478c6b22a3855c4f` |
| `g12_scratch_qwen38flash_holdout.json` | 8 | qual 62.5% | `92bedb4a75993142` |
| `g12_static_s0_holdout.json` | 40 | qual 10.0% | `54d797182d797408` |
| `g13_rua_t1_astra63_holdout.json` | 4 | qual 75.0% | `5bccb0ae6f9ce4de` |
| `g13_rua_t1_qwen38flash_holdout.json` | 4 | qual 50.0% | `8a3af56958c60198` |
| `g13_rua_v2_astra63_holdout.json` | 6 | qual 83.3% | `6109d239028a1e45` |
| `g13_rua_v2_mock_holdout.json` | 10 | qual 90.0% | `277442e599eafeff` |
| `g13_rua_v2_qwen38flash_holdout.json` | 6 | qual 66.7% | `3e976ec40f7d0371` |
| `g13_rua_v2_qwen38omni_holdout.json` | 6 | qual 66.7% | `d8aac847cf98929f` |
| `g13_rua_v2_sol60_holdout.json` | 6 | qual 50.0% | `206e7a144807952a` |
| `g13_rua_v2_sol62_holdout.json` | 6 | qual 50.0% | `cce354bf72a927ec` |
| `g13_scratch_astra63_holdout.json` | 4 | qual 0.0% | `9f10e168041ef9f0` |
| `g13_scratch_qwen38flash_holdout.json` | 4 | qual 0.0% | `eaec41987e50d118` |
| `g13_scratch_sol62_holdout.json` | 4 | qual 0.0% | `79d04776f5fea499` |
| `g13_static_s0_holdout.json` | 10 | qual 30.0% | `2d2a4cec8980a694` |
| `g14_rua_t1_astra63_holdout.json` | 16 | qual 50.0% | `f50239ddd6bcbbc9` |
| `g14_rua_t1_qwen38flash_holdout.json` | 16 | qual 37.5% | `0490f0db442bc973` |
| `g14_rua_v2_astra63_holdout.json` | 16 | qual 12.5% | `d7ed2c5f0402f657` |
| `g14_rua_v2_mock_holdout.json` | 40 | qual 42.5% | `f52fee83c73e4df4` |
| `g14_rua_v2_qwen38flash_holdout.json` | 16 | qual 25.0% | `a83d9165dfb4325f` |
| `g14_rua_v2_qwen38omni_holdout.json` | 16 | qual 18.8% | `a2cbaf0c9910f959` |
| `g14_rua_v2_sol60_holdout.json` | 16 | qual 43.8% | `5f97deee9d709d7d` |
| `g14_rua_v2_sol62_holdout.json` | 16 | qual 50.0% | `46381c9c4e84c2f9` |
| `g14_scratch_astra63_holdout.json` | 8 | qual 0.0% | `402c455a5b381546` |
| `g14_scratch_qwen38flash_holdout.json` | 8 | qual 0.0% | `087990e4699d058b` |
| `g14_static_s0_holdout.json` | 40 | qual 10.0% | `fbc4791463cbe52f` |
| `g15_cold_astra63_holdout.json` | 2 | qual 0.0% | `4d1177397cfe3b8d` |
| `g15_cold_qwen38flash_holdout.json` | 2 | qual 50.0% | `396a8851e1c21ffc` |
| `g15_rua_t1_astra63_holdout.json` | 8 | qual 100.0% | `26b6fb64a38912bf` |
| `g15_rua_t1_qwen38flash_holdout.json` | 8 | qual 75.0% | `dc45962d42408fe4` |
| `g15_rua_v2_astra63_holdout.json` | 12 | qual 100.0% | `9f0f4960c2dbce34` |
| `g15_rua_v2_mock_holdout.json` | 20 | qual 100.0% | `d5e9c3b66b49774b` |
| `g15_rua_v2_qwen38flash_holdout.json` | 12 | qual 91.7% | `f1d19340acdda0f5` |
| `g15_rua_v2_qwen38omni_holdout.json` | 12 | qual 83.3% | `c93dbd6c9cea0bcd` |
| `g15_rua_v2_sol60_holdout.json` | 12 | qual 83.3% | `f4c5b1ad9f3f77f8` |
| `g15_rua_v2_sol62_holdout.json` | 12 | qual 75.0% | `9b9fc15a8aab37a9` |
| `g15_scratch_astra63_holdout.json` | 8 | qual 37.5% | `9d0402ec78fe87fa` |
| `g15_scratch_qwen38flash_holdout.json` | 8 | qual 0.0% | `29f67fd23e8809c3` |
| `g15_scratch_sol62_holdout.json` | 8 | qual 75.0% | `dfb3c17ac5d1da7c` |
| `g15_static_s0_holdout.json` | 20 | qual 50.0% | `55e27ad8640bd7a1` |
| `g16_rua_t1_astra63_holdout.json` | 12 | qual 41.7% | `62c51848a7cdc699` |
| `g16_rua_t1_qwen38flash_holdout.json` | 12 | qual 41.7% | `7f1fdf5fdebfce49` |
| `g16_rua_v2_astra63_holdout.json` | 12 | qual 58.3% | `c8d7f7ae63224e19` |
| `g16_rua_v2_mock_holdout.json` | 20 | qual 60.0% | `880a8fd2a08ae33a` |
| `g16_rua_v2_qwen38flash_holdout.json` | 12 | qual 50.0% | `5fd432384b858d2b` |
| `g16_rua_v2_sol62_holdout.json` | 12 | qual 33.3% | `e32b0e94eae01979` |
| `g16_scratch_astra63_holdout.json` | 8 | qual 0.0% | `d88fe788dba24e16` |
| `g16_scratch_qwen38flash_holdout.json` | 8 | qual 0.0% | `87ed11a8cc66b8ba` |
| `g16_scratch_sol62_holdout.json` | 8 | qual 0.0% | `6bae3ee9462ed28b` |
| `g16_static_s0_holdout.json` | 20 | qual 30.0% | `70ad005642cf51d5` |
| `g9_zero_regression_check.json` | 18 | dual-arm 9/9 (100%) | `51170888ce76ee99` |

</details>

---

## `v1.3.0` Sealed Holdout (`G1–G11`, seeds `600–604`)

All `v1.3.0` runs evaluate the frozen `v1.3.0` codebase (`cb0bf60`) on a **brand-new untouched holdout split (`seeds 600–604` or `600–602`)** that was never inspected during development. Every JSON receipt passes `rua.studio.load_receipt` / `benchmarks.auditor.verify_receipt` (`20/20` SHA-256 match) and is bundled into the zero-external-link `rua_v13_studio.html` report (`4.53 MB`, `0` external/private leaks) attached to Release `v1.3.0`.

### G9 Dual-Arm Bimanual Coordination (`v1.3.0`, 60 episodes)

[Runner](../benchmarks/gauntlet9_bimanual.py) · 500 Hz MuJoCo `DualArmMuJoCoHAL` · RealSense D435 noise · `Dual-Panda` & `Dual-XArm7` · `seeds 600–604` · **0 execution errors, 0 inter-arm collisions**.

| Robot | Task | Dual-Arm (`v1.3.0`) | Single-Arm Baseline | Key Physical Diagnostics |
| --- | --- | ---: | ---: | --- |
| Dual-Panda | `bimanual_handoff` | **5/5 (100%)** | 0/5 (0%) | Landing XY `18.0 mm`, min arm clearance `25.7 mm`, `0.1 mm` unsupported fall |
| Dual-XArm7 | `bimanual_handoff` | **5/5 (100%)** | 0/5 (0%) | Landing XY `17.2 mm`, min arm clearance `12.7 mm`, `3.9 mm` unsupported fall |
| Dual-Panda | `bimanual_dual_carry` | **5/5 (100%)** | 0/5 (0%) | Final tilt **`0.00°`** vs `8.5°` single-carry, XY err `16.0 mm`, min clearance `150.9 mm` |
| Dual-XArm7 | `bimanual_dual_carry` | **5/5 (100%)** | 0/5 (0%) | Final tilt **`0.00°`** vs `26.4°` single-carry, XY err `7.0 mm`, min clearance `128.6 mm` |
| Dual-Panda | `bimanual_stabilize_insert` | **4/5 (80%)** | 1/5 (20%) | Socket drift `28.44 -> 7.48 mm` (**`-20.96 mm`**), mean depth `12.2 -> 42.1 mm` |
| Dual-XArm7 | `bimanual_stabilize_insert` | **3/5 (60%)** | 2/5 (40%) | Socket drift `11.25 -> 4.79 mm` (**`-6.47 mm`**), mean depth `21.9 -> 54.0 mm`, tilt **`0.00°`**, peak force `321.6 -> 207.4 N` |
| **All G9** | **3 bimanual tasks × 2 cells** | **27/30 (90.0%)** | **3/30 (10.0%)** | **+80.0 pp** overall (**+10.0 pp vs `v1.2.0`**, **+40.0 pp vs `v1.0.0`**); `handoff` **`10/10 (100%)`**, `dual_carry` **`10/10 (100%)`**, drift **`-69.1%`** (`19.85 -> 6.13 mm`) |

### G10 Closed-Loop Multi-Turn Agentic Workshop (`v1.3.0`)

[Runner](../benchmarks/gauntlet10_agentic.py) · 500 Hz MuJoCo Panda · RealSense D435 noise · paired `rua_agentic` vs `single_shot` · **22/22 (100.0%) across all three providers** (`1` upstream DeepSeek HTTP 402 quota error on `DSH single_shot s602`).

| Provider & Model | Seeds | `surprise_blocked_zone` (Agentic / 1-Shot) | `surprise_two_zone_relocate` (Agentic / 1-Shot) | Total (Agentic / 1-Shot) | Mean XY err (mm) | Mean Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Oracle Mock** | `600–604` | **5/5 (100%)** / 0/5 (0%) | **5/5 (100%)** / 0/5 (0%) | **10/10 (100.0%)** / **0/10 (0%)** | **6.0** / 290.0 | 0.00 s |
| **Codex CLI `gpt-6.2-sol`** | `600–602` | **3/3 (100%)** / 2/3 (66.7%) | **3/3 (100%)** / 0/3 (0%) | **6/6 (100.0%)** / 2/6 (33.3%) | **5.2** / 163.6 | **9.64 s** |
| **DSH `deepseek-flash`** | `600–602` | **3/3 (100%)** / 2/3 (66.7%) | **3/3 (100%)** / 0/3 (0%) | **6/6 (100.0%)** / 2/6 (33.3%) | **7.6** / 163.2 | 18.01 s |

### G11 Open-Vocabulary VFM Grounding & Closed-Loop Pick (`v1.3.0`, 96 paired queries)

[Runner](../benchmarks/gauntlet11_vfm_grounding.py) · `openai/clip-vit-base-patch32` (`100%` active) vs deterministic `rua_geometry_only` on identical noisy RGB-D frames (`seeds 600–602`, 0 errors).

| Suite | Method | Queries | Top-1 Accuracy | Mean Centroid Err | Closed-Loop Pick (`--execute`) | Mean Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `maniskill_ycb_clutter` | `rua_geometry_only` | 30 | 18/30 (60.0%) | 153.7 mm | 10/30 (33.3%) | 2.4 ms |
| `maniskill_ycb_clutter` | **`rua_vfm` (CLIP ViT-B/32)** | 30 | **21/30 (70.0%, +10.0 pp)** | **130.5 mm (-15.1%)** | **14/30 (46.7%, +13.3 pp)** | 649.5 ms |
| `mujoco_relational` | `rua_geometry_only` | 18 | 14/18 (77.8%) | 44.1 mm | — | 4.3 ms |
| `mujoco_relational` | **`rua_vfm` (CLIP ViT-B/32)** | 18 | **14/18 (77.8%, +0.0 pp)** | 57.8 mm | — | 38.9 ms |

### G1–G8 Core & Universal Single-Arm Holdout (`v1.3.0`, seeds `600–604` / `600–602`)

| Gauntlet | Suite / Scope | `v1.3.0` RUA Result | Paired Baseline / Notes |
| --- | --- | --- | --- |
| **G1** | 10 robots × `600–602` (150 eps) | **8 working arms 64/72 (88.9%)** (**`UR5e` unlocked `7/9 = 77.8%`**, **`Kinova3` unlocked `4/9 = 44.4%`**, `Panda/IIWA/XArm7/Sawyer/i2rt_yam 9/9 = 100%`, `Jaco 8/9`); all 10 arms **`21/30 / 21/30 / 22/30` (`64/90 = 71.1%`, +15.5 pp vs `v1.2.0`)** | Wiring− `0/30`, Camera− `5/30`, **`0` errors across all 150 runs**; camera err `0.19° / 1.94 mm`; `agilex_piper` (`1.12 N < 1.37 N` actuator limit) & `unitree_z1` (`46°` scissor-wedge + `joint5 ±77°`) physical limits honestly disclosed |
| **G2** | MuJoCo × `600–604` (100 eps) | **23/25 (92.0%)** (`tabletop/clutter/divider 5/5`, `shelf/bin 4/5`) | Top-down A `14/25 (56.0%, 148.7 N)` vs RUA `60.2 N` (**2.5× gentler**); Joint-RRT B `22/24 (91.7%)`; Oracle C `12/25 (48.0%)`; `0` errors |
| **G2** | ManiSkill × `600–604` (40 eps) | **9/10 (90.0%)**: `PickCube-v1` **5/5 (100%)**, `StackCube-v1` **4/5 (80%)** | `B · MPLib` unavailable under NumPy 2.2.6 ABI; Top-down A `9/10`, Oracle C `10/10` |
| **G3** | Live Recovery × `600–604` (40 eps) | Recovery ON **20/20 (100.0%)** (`drop / knock / bump / rewire` all **5/5**) | Recovery OFF **0/20 (0.0%)**; XY err **`9.3 vs 779.3 mm`**, peak force **`21.9 N` vs `197.6 N`** (**9.0× gentler**), `50 ms` drop/bump detection, `0` errors |
| **G4** | Agent DX (`600–604` / `600–602`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%, comp `8/9`)** | `0` errors across all 33 eps; live mean ready **`10.61 s`** (`gpt-6.2-sol`) / **`23.49 s`** (`deepseek-flash`), XY err `8–10 mm` |
| **G5** | Articulation × `600–604` (90 eps) | **All 3 robots 36/45 (80.0%, +4.4 pp vs `v1.2.0`)** · **`XArm7 15/15 (100%)`**, **`Panda 14/15 (93.3%)`**, `i2rt_yam` drawer **5/5 (100%)**, door `2/5` | Blind pull `26/45 (57.8%)`, doors **`1/15 (6.7%)`** vs RUA **`11/15 (73.3%)`** (**+66.7 pp**); `0` errors |
| **G6** | Mating × `600–604` (40 eps) | MuJoCo **7/10 (70.0%)** (**`Panda 5/5 = 100%`**, `XArm7 2/5`); **ManiSkill `PegInsertionSide-v1` UNLOCKED `2/5 (40.0%)`** (`PlugCharger 0/5`) | MuJoCo open-loop **0/10 (0.0%)** (**+70.0 pp**); **first-ever zero-privilege `PegInsertionSide-v1` holdout unlock** (`1/5` direct, `2/5` spiral+regrip); `PlugCharger` `2/5` on dev `0–4`, `0/5` on `600–604` |
| **G7** | Non-Prehensile × `600–604` (50 eps) | MuJoCo **12/15 (80.0%)** (`push 5/5`, `upright 5/5`, `L-hook 2/5`); **ManiSkill 18/30 (60.0%, +10.0 pp vs `v1.2.0`, record)** (`PushCube 5/5`, `PullCube 5/5`, **`PokeCube 4/5`**, **`PullCubeTool 2/5`**, `LiftPegUpright 2/5`) | MuJoCo open-loop push `0/5` (`224 vs 28 mm`); `PokeCube` doubled (`40% -> 80%`), `PullCubeTool` doubled (`20% -> 40%`); `PushT-v1 0/5` open frontier |
| **G8** | 4-Stage Workshop (`600–604` / `600–602`) | **Codex `gpt-6.2-sol`** **2/3 (66.7%, comp `3/3`, `11.21 s` ready)** · **Mock 2/5 (40.0%, doubled vs `v1.2.0`, comp `5/5`)** · DSH `0/3` (HTTP 402 quota exhaustion) | `0` code errors on Mock & Codex; DeepSeek API balance exhausted (`HTTP 402 Insufficient Balance`) during Menagerie rerun (honestly reported) |

---

## `v1.2.0` Sealed Holdout (`G1–G11`, seeds `500–504`)

All `v1.2.0` runs evaluate the frozen `v1.2.0` codebase (`4435af6`) on a **brand-new untouched holdout split (`seeds 500–504` or `500–502`)** that was never inspected during development. Every JSON receipt passes `benchmarks.auditor.verify_receipt` (`20/20` SHA-256 match) and is bundled into the zero-external-link `rua_v12_studio.html` report attached to Release `v1.2.0`.

### G9 Dual-Arm Bimanual Coordination (`v1.2.0`, 60 episodes)

[Runner](../benchmarks/gauntlet9_bimanual.py) · 500 Hz MuJoCo `DualArmMuJoCoHAL` · RealSense D435 noise · `Dual-Panda` & `Dual-XArm7` · `seeds 500–504` · **0 execution errors, 0 inter-arm collisions**.

| Robot | Task | Dual-Arm (`v1.2.0`) | Single-Arm Baseline | Key Physical Diagnostics |
| --- | --- | ---: | ---: | --- |
| Dual-Panda | `bimanual_handoff` | **4/5 (80%)** | 0/5 (0%) | Passing XY `4.1 mm`, min arm clearance `88.9 mm`, `0.0 mm` unsupported fall |
| Dual-XArm7 | `bimanual_handoff` | **5/5 (100%)** | 0/5 (0%) | Landing XY `6.9 mm`, min arm clearance `12.2 mm`, `0.0 mm` unsupported fall |
| Dual-Panda | `bimanual_dual_carry` | **5/5 (100%)** | 0/5 (0%) | Final tilt **`0.00°`** vs `4.5°` single-carry, XY err `13.0 mm`, min clearance `141.5 mm` |
| Dual-XArm7 | `bimanual_dual_carry` | **5/5 (100%)** | 0/5 (0%) | Final tilt **`0.00°`** vs `26.4°` single-carry, XY err `3.8 mm`, min clearance `127.1 mm` (**+60 pp vs `v1.1.0`**) |
| Dual-Panda | `bimanual_stabilize_insert` | **2/5 (40%)** | 2/5 (40%) | Socket drift `22.06 -> 6.72 mm` (**`-15.34 mm`**), mean depth `22.3 -> 24.2 mm`, peak force `43.7 -> 35.5 N` |
| Dual-XArm7 | `bimanual_stabilize_insert` | **3/5 (60%)** | 2/5 (40%) | Socket drift `28.35 -> 6.07 mm` (**`-22.28 mm`**), mean depth `21.3 -> 43.2 mm`, tilt **`0.02°`**, peak force `316.2 -> 216.9 N` |
| **All G9** | **3 bimanual tasks × 2 cells** | **24/30 (80.0%)** | **4/30 (13.3%)** | **+66.7 pp** overall (**+16.7 pp vs `v1.1.0`**, **+30.0 pp vs `v1.0.0`**); `dual_carry` **`10/10 (100%)`**, drift **`-74.6%`** (`25.21 -> 6.40 mm`) |

### G10 Closed-Loop Multi-Turn Agentic Workshop (`v1.2.0`)

[Runner](../benchmarks/gauntlet10_agentic.py) · 500 Hz MuJoCo Panda · RealSense D435 noise · paired `rua_agentic` vs `single_shot` · **20/22 (90.9%)** across all three providers (`1` `BudgetExceeded` error row on `DSH s500`).

| Provider & Model | Seeds | `surprise_blocked_zone` (Agentic / 1-Shot) | `surprise_two_zone_relocate` (Agentic / 1-Shot) | Total (Agentic / 1-Shot) | Mean XY err (mm) | Mean Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Oracle Mock** | `500–504` | **4/5 (80%)** / 0/5 (0%) | **5/5 (100%)** / 0/5 (0%) | **9/10 (90.0%)** / **0/10 (0%)** | **43.6** / 289.4 | 0.00 s |
| **Codex CLI `gpt-6.2-sol`** | `500–502` | **3/3 (100%)** / 3/3 (100%) | **3/3 (100%)** / 3/3 (100%) | **6/6 (100.0%)** / 6/6 (100.0%) | **5.3** / 5.7 | **19.60 s** |
| **DSH `deepseek-flash`** | `500–502` | **2/3 (66.7%)** / 3/3 (100%) | **3/3 (100%)** / 1/3 (33.3%) | **5/6 (83.3%)** / 4/6 (66.7%) | 69.5 / 68.1 | 21.35 s |

### G11 Open-Vocabulary VFM Grounding & Closed-Loop Pick (`v1.2.0`, 96 paired queries)

[Runner](../benchmarks/gauntlet11_vfm_grounding.py) · `openai/clip-vit-base-patch32` (`100%` active) vs deterministic `rua_geometry_only` on identical noisy RGB-D frames (`seeds 500–502`, 0 errors).

| Suite | Method | Queries | Top-1 Accuracy | Mean Centroid Err | Closed-Loop Pick (`--execute`) | Mean Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `maniskill_ycb_clutter` | `rua_geometry_only` | 30 | 16/30 (53.3%) | 180.1 mm | 7/30 (23.3%) | 3.3 ms |
| `maniskill_ycb_clutter` | **`rua_vfm` (CLIP ViT-B/32)** | 30 | **21/30 (70.0%, +16.7 pp)** | **137.6 mm (-23.6%)** | **10/30 (33.3%, +10.0 pp)** | 784.6 ms |
| `mujoco_relational` | `rua_geometry_only` | 18 | 14/18 (77.8%) | 43.2 mm | — | 6.9 ms |
| `mujoco_relational` | **`rua_vfm` (CLIP ViT-B/32)** | 18 | **15/18 (83.3%, +5.6 pp)** | **41.6 mm (-3.7%)** | — | 82.9 ms |

### G1–G8 Core & Universal Single-Arm Holdout (`v1.2.0`, seeds `500–504` / `500–502`)

| Gauntlet | Suite / Scope | `v1.2.0` RUA Result | Paired Baseline / Notes |
| --- | --- | --- | --- |
| **G1** | 10 robots × `500–502` (150 eps) | **6 working arms 49/54 (90.7%)** (`Nom 17/18`, `Wir+ 16/18`, `Cam+ 16/18`); **`IIWA` climbs to `8/9 (88.9%)`** (`Nom 3/3, Cam+ 3/3, Wir+ 2/3`); all 10 arms `17/30 / 17/30 / 16/30` | Wiring− `0/30` (1 MuJoCo QACC clock-drift err on uncalibrated `UR5e s502`); Camera− `5/30`; `0` errors across all 90 Nom/Wir+/Cam+ runs; `Panda/XArm7/Sawyer/i2rt_yam` **9/9 (100%)**, `Kinova3 Wir+ 1/3`; camera err `0.30° / 5.84 mm` |
| **G2** | MuJoCo × `500–504` (100 eps) | **24/25 (96.0%, +8.0 pp vs `v1.1.0`)** (`tabletop/clutter/divider/shelf 5/5`, `bin 4/5`) | Top-down A `12/25 (48.0%, 164.7 N)` vs RUA `58.0 N` (**2.8× gentler**); Joint-RRT B `22/25 (88.0%)`; Oracle C `13/25 (52.0%)`; `0` errors |
| **G2** | ManiSkill × `500–504` (40 eps) | **9/10 (90.0%)**: `PickCube-v1` **5/5 (100%)**, `StackCube-v1` **4/5 (80%)** | `B · MPLib` unavailable under NumPy 2.2.6 ABI; Top-down A `7/10 (80.2 mm)`, Oracle C `9/10 (7.1 mm)` vs RUA **`8.0 mm`** err (**10× tighter** than A) |
| **G3** | Live Recovery × `500–504` (40 eps) | Recovery ON **19/20 (95.0%)** (`drop / knock / bump` **5/5**, `rewire 4/5`) | Recovery OFF **0/20 (0.0%)**; XY err `26.4 vs 473.5 mm`, peak force **`46.3 N` vs `200.5 N`** (**4.3× gentler**), `0` errors |
| **G4** | Agent DX (`500–504` / `500–502`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` errors across all 33 eps; live mean ready **`11.59 s`** (`gpt-6.2-sol`, `9.13–14.10 s`) / **`21.07 s`** (`deepseek-flash`, `2.69–58.72 s`) |
| **G5** | Articulation × `500–504` (90 eps) | **All 3 robots 34/45 (75.6%)** · **`XArm7 15/15 (100%)`**, `Panda 12/15`, `i2rt_yam` drawer **5/5 (100%)**, door `2/5` | Blind pull `21/45 (46.7%)`, doors **`1/15 (6.7%)`** vs RUA **`9/15 (60.0%)`** (**+53.3 pp**); `0` errors |
| **G6** | Mating × `500–504` (40 eps) | MuJoCo **8/10 (80.0%, +10.0 pp vs `v1.1.0`)** (**`Panda` doubled `2/5 -> 4/5 = 80%`**, `XArm7 4/5 = 80%`); ManiSkill `0/10` | MuJoCo open-loop **3/10 (30.0%)** (`Panda 0/5`); RUA passes seat `45.0 mm` depth, `0.91 mm` radial err, `0` jaw-spread; `PlugCharger` `2/5` on dev `0–4`, `0/5` on `500–504` horizon |
| **G7** | Non-Prehensile × `500–504` (50 eps) | MuJoCo **14/15 (93.3%, +20.0 pp vs `v1.1.0`)** (`push 5/5`, `upright 5/5`, **`L-hook 4/5 = 80%`**); ManiSkill **15/30 (50.0%, +16.7 pp vs `v1.1.0`)** (`PushCube 5/5`, `PullCube 5/5`, `PokeCube 2/5`, `LiftPegUpright 2/5`, **`PullCubeTool 1/5`**) | MuJoCo open-loop push `0/5` (`215.4 vs 22.6 mm`); MuJoCo L-hook doubled (`40% -> 80%`); ManiSkill **first-ever sealed holdout pass on `PullCubeTool-v1`**; `PushT-v1 0/5` open frontier |
| **G8** | 4-Stage Workshop (`500–504` / `500–502`) | **Codex `gpt-6.2-sol`** **2/3 (66.7%, doubled vs `v1.1.0`, comp `3/3`)** · **DSH `deepseek-flash`** **2/3 (66.7%)** · Mock **1/5 (20.0%, comp `5/5`)** | **Live LLMs 4/6 (66.7%, +16.7 pp)**, `0` execution errors; all 5 passing runs seat **`44.0 mm`** (`1.04–1.56 mm` rad) & close drawer to **`0.00 mm`** |

---

## `v1.1.0` Sealed Holdout (`G1–G11`, seeds `400–404`)

All `v1.1.0` runs evaluate the frozen `v1.1.0` codebase (`523c503`) on a **brand-new untouched holdout split (`seeds 400–404` or `400–402`)** that was never inspected during development. Every JSON receipt passes `benchmarks.auditor.verify_receipt` (`20/20` SHA-256 match) and is bundled into the zero-external-link `rua_v11_studio.html` report attached to Release `v1.1.0`.

### G9 Dual-Arm Bimanual Coordination (`v1.1.0`, 60 episodes)

[Runner](../benchmarks/gauntlet9_bimanual.py) · 500 Hz MuJoCo `DualArmMuJoCoHAL` · RealSense D435 noise · `Dual-Panda` & `Dual-XArm7` · `seeds 400–404` · **0 execution errors, 0 inter-arm collisions**.

| Robot | Task | Dual-Arm (`v1.1.0`) | Single-Arm Baseline | Key Physical Diagnostics |
| --- | --- | ---: | ---: | --- |
| Dual-Panda | `bimanual_handoff` | **3/5 (60%)** | 0/5 (0%) | Landing XY `23.4 mm`, min arm clearance `144.1 mm`, `0.0 mm` unsupported fall |
| Dual-XArm7 | `bimanual_handoff` | **4/5 (80%)** | 0/5 (0%) | Landing XY `14.2 mm`, min arm clearance `66.5 mm` |
| Dual-Panda | `bimanual_dual_carry` | **5/5 (100%)** | 0/5 (0%) | Final tilt **`0.00°`** vs `12.8°` single-carry, XY err `16.0 mm`, min clearance `138.3 mm` |
| Dual-XArm7 | `bimanual_dual_carry` | **2/5 (40%)** | 0/5 (0%) | Final tilt **`0.26°`** vs `26.4°` single-carry, min clearance `88.0 mm` |
| Dual-Panda | `bimanual_stabilize_insert` | **3/5 (60%)** | 2/5 (40%) | Socket drift `7.27 -> 4.22 mm` (`-3.05 mm`), mean depth `43.9 -> 54.2 mm`, tilt `0.16°` |
| Dual-XArm7 | `bimanual_stabilize_insert` | **2/5 (40%)** | 2/5 (40%) | Socket drift `24.05 -> 10.54 mm` (**`-13.51 mm`**), mean depth `20.0 -> 34.1 mm`, tilt `18.1° -> 3.15°`, peak force `404.3 -> 324.2 N` |
| **All G9** | **3 bimanual tasks × 2 cells** | **19/30 (63.3%)** | **4/30 (13.3%)** | **+50.0 pp** overall (**+13.3 pp vs `v1.0.0`**); `stabilized_insert` **`10% -> 50%`**, drift **`-53%`** (`15.7 -> 7.4 mm`), tilt **`5.5×`** lower |

### G10 Closed-Loop Multi-Turn Agentic Workshop (`v1.1.0`)

[Runner](../benchmarks/gauntlet10_agentic.py) · 500 Hz MuJoCo Panda · RealSense D435 noise · paired `rua_agentic` vs `single_shot` · **22/22 (100.0%) across all three providers**.

| Provider & Model | Seeds | `surprise_blocked_zone` (Agentic / 1-Shot) | `surprise_two_zone_relocate` (Agentic / 1-Shot) | Total (Agentic / 1-Shot) | Mean XY err (mm) | Mean Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Oracle Mock** | `400–404` | **5/5 (100%)** / 0/5 (0%) | **5/5 (100%)** / 0/5 (0%) | **10/10 (100%)** / **0/10 (0%)** | **4.8** / 289.3 | 0.00 s |
| **Codex CLI `gpt-6.2-sol`** | `400–402` | **3/3 (100%)** / 3/3 (100%) | **3/3 (100%)** / 2/3 (66.7%) | **6/6 (100%)** / 5/6 (83.3%) | **5.5** / 37.0 | **10.53 s** |
| **DSH `deepseek-flash`** | `400–402` | **3/3 (100%)** / 2/3 (66.7%) | **3/3 (100%)** / 2/3 (66.7%) | **6/6 (100%)** / 4/6 (66.7%) | **7.1** / 99.6 | 12.10 s |

### G11 Open-Vocabulary VFM Grounding & Closed-Loop Pick (`v1.1.0`, 96 paired queries)

[Runner](../benchmarks/gauntlet11_vfm_grounding.py) · `openai/clip-vit-base-patch32` (`100%` active) vs deterministic `rua_geometry_only` on identical noisy RGB-D frames (`seeds 400–402`, 0 errors).

| Suite | Method | Queries | Top-1 Accuracy | Mean Centroid Err | Closed-Loop Pick (`--execute`) | Mean Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `maniskill_ycb_clutter` | `rua_geometry_only` | 30 | 16/30 (53.3%) | 189.6 mm | 7/30 (23.3%) | 3.1 ms |
| `maniskill_ycb_clutter` | **`rua_vfm` (CLIP ViT-B/32)** | 30 | **22/30 (73.3%, +20.0 pp)** | **107.2 mm (-43.5%)** | **12/30 (40.0%, +16.7 pp)** | 261.8 ms |
| `mujoco_relational` | `rua_geometry_only` | 18 | 15/18 (83.3%) | 49.3 mm | — | 5.3 ms |
| `mujoco_relational` | **`rua_vfm` (CLIP ViT-B/32)** | 18 | **15/18 (83.3%, +0.0 pp)** | **42.6 mm (-13.6%)** | — | 70.9 ms |

### G1–G8 Core & Universal Single-Arm Holdout (`v1.1.0`, seeds `400–404` / `400–402`)

| Gauntlet | Suite / Scope | `v1.1.0` RUA Result | Paired Baseline / Notes |
| --- | --- | --- | --- |
| **G1** | 10 robots × `400–402` (150 eps) | **6 working arms 50/54 (92.6%)** (`Nom 16/18`, **`Wir+ 18/18 = 100%`**, `Cam+ 16/18`); **`IIWA` unlocked `6/9`** (`Wir+ 3/3 = 100%`); all 10 arms `16/30 / 18/30 / 16/30` | Wiring− `0/30`, Camera− `3/30`, `0` errors; `Panda/XArm7/Sawyer/i2rt_yam` **9/9 (100%)** each, `Jaco 8/9`; camera err `0.20° / 1.91 mm`; 4 upstream MJCF limits (`UR5e/Kinova3/agilex_piper/unitree_z1`) |
| **G2** | MuJoCo × `400–404` (100 eps) | **22/25 (88.0%)** (`tabletop/clutter 5/5`, `divider/shelf/bin 4/5`) | Top-down A `11/25 (44.0%, 191.9 N)` vs RUA `50.9 N` (**3.8× gentler**); Joint-RRT B `21/25 (84.0%)`; Oracle C `13/25 (52.0%)` |
| **G2** | ManiSkill × `400–404` (40 eps) | **9/10 (90.0%, +20.0 pp vs `v1.0.0`)**: `StackCube-v1` **5/5 (100%)**, `PickCube-v1` **4/5 (80%)** | `B · MPLib` unavailable under NumPy 2.2.6 ABI; Top-down A `8/10 (57.6 mm)`, Oracle C `7/10 (40.7 mm)` vs RUA **`8.9 mm`** err |
| **G3** | Live Recovery × `400–404` (40 eps) | Recovery ON **20/20 (100.0%)** (`drop / knock / bump / rewire` 5/5 each) | Recovery OFF **0/20 (0.0%)**; XY err **`9.7 mm`**, peak force **`21.9 N` vs `220.6 N`** (**10.1× gentler**), `50 ms` drop/bump detection |
| **G4** | Agent DX (`400–404` / `400–402`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` errors across all 33 eps; live ready `9.45–14.33 s` (`gpt-6.2-sol`) / `15.27–33.23 s` (`deepseek-flash`), tilt est `9.99°–10.00°` |
| **G5** | Articulation × `400–404` (90 eps) | **All 3 robots 36/45 (80.0%)** · `Panda + XArm7` **29/30 (96.7%)** (`XArm7 15/15`, `Panda 14/15`) · `i2rt_yam` drawer **5/5 (100%)**, door **2/5** | Blind pull `25/45 (55.6%)`, doors **`0/15 (0%)`** vs RUA **`11/15 (73.3%)`**; mean axis err **`0.86°`** (**9× sharper**); YAM drawer `40% -> 100%` |
| **G6** | Mating × `400–404` (40 eps) | MuJoCo **7/10 (70.0%)** (`XArm7 5/5 = 100%`, `Panda 2/5`); ManiSkill `0/10` | MuJoCo open-loop **0/10 (0.0%)**; XArm7 `45.0 mm` depth, `0.85 mm` rad, `0.0°` tilt; Panda spiral snag & ManiSkill horizon open frontier |
| **G7** | Non-Prehensile × `400–404` (50 eps) | MuJoCo **11/15 (73.3%)** (`push 5/5`, `upright 4/5`, `L-hook 2/5`); ManiSkill **10/30 (33.3%)** (`PushCube 4/5`, `PullCube 4/5`, `PokeCube 2/5`) | MuJoCo open-loop push `0/5` (`203.1 mm` vs `14.5 mm` err); `LiftPegUpright/PullCubeTool/PushT 0/5` open frontier |
| **G8** | 4-Stage Workshop (`400–404` / `400–402`) | **DSH `deepseek-flash`** **2/3 (66.7%, up from 0%)** · **Codex `gpt-6.2-sol`** **1/3 (33.3%, comp `3/3`)** · Mock **1/5 (20.0%, comp `5/5`)** | `0` execution errors; passing runs hit `44.0 mm` depth & `0.0–3.2 mm` final drawer; drawer-confined peg grasp is top `v1.2` target |

---

## `v1.0.0` Sealed Holdout (`G1–G11`, seeds `300–304`)

All `v1.0.0` runs evaluate the frozen `v1.0.0` engine on a **brand-new untouched holdout split (`seeds 300–304` or `300–302`)** that was never inspected during development or showcase rendering. Every JSON receipt is verified by `benchmarks.auditor.verify_receipt` (`100%` SHA-256 match) and bundled into the offline `rua_v10_studio.html` report attached to Release `v1.0.0`.

### G9 Dual-Arm Bimanual Coordination (`v1.0.0`, 60 episodes)

[Runner](../benchmarks/gauntlet9_bimanual.py) · 500 Hz MuJoCo `DualArmMuJoCoHAL` · RealSense D435 noise · `Dual-Panda` & `Dual-XArm7` · `seeds 300–304` · **0 execution errors, 0 inter-arm collisions**.

| Robot | Task | Dual-Arm (`v1.0.0`) | Single-Arm Baseline | Key Physical Diagnostics |
| --- | --- | ---: | ---: | --- |
| Dual-Panda | `bimanual_handoff` | **4/5 (80%)** | 0/5 (0%) | Landing XY `20.9 mm`, min arm clearance `88.9 mm`, `0.0 mm` unsupported fall |
| Dual-XArm7 | `bimanual_handoff` | **5/5 (100%)** | 0/5 (0%) | Landing XY `17.5 mm`, min arm clearance `12.5 mm` |
| Dual-Panda | `bimanual_dual_carry` | **4/5 (80%)** | 0/5 (0%) | Final tilt **`0.0°`** vs `12.6°` single-carry, min clearance `188.1 mm` |
| Dual-XArm7 | `bimanual_dual_carry` | **1/5 (20%)** | 0/5 (0%) | Final tilt `5.3°` vs `21.1°` single-carry, min clearance `212.7 mm` |
| Dual-Panda | `bimanual_stabilize_insert` | 0/5 (0%) | 0/5 (0%) | Socket drift `10.8 -> 7.6 mm` (`-3.2 mm`), mean depth `21.3 -> 33.8 mm`, tilt `8.4° -> 1.0°` |
| Dual-XArm7 | `bimanual_stabilize_insert` | **1/5 (20%)** | 1/5 (20%) | Socket drift `30.3 -> 6.9 mm` (**`-23.4 mm`**), mean depth `39.0 -> 43.4 mm`, peak force `385.4 -> 263.4 N` |
| **All G9** | **3 bimanual tasks × 2 cells** | **15/30 (50.0%)** | **1/30 (3.3%)** | **+46.7 pp** overall (`handoff 9/10`, `dual_carry 5/10`, `stabilize_insert` cuts drift **`-13.3 mm`**) |

### G10 Closed-Loop Multi-Turn Agentic Workshop (`v1.0.0`)

[Runner](../benchmarks/gauntlet10_agentic.py) · 500 Hz MuJoCo Panda · RealSense D435 noise · paired `rua_agentic` (`AgenticSession` multi-turn `observe -> plan -> execute -> verify -> replan` via zero-privilege `summarize_scene()`) vs `single_shot` (`Session` one-shot).

| Provider & Model | Seeds | `surprise_blocked_zone` (Agentic / 1-Shot) | `surprise_two_zone_relocate` (Agentic / 1-Shot) | Total (Agentic / 1-Shot) | Mean XY err (mm) | Mean Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Oracle Mock** | `300–304` | **5/5 (100%)** / 0/5 (0%) | **5/5 (100%)** / 0/5 (0%) | **10/10 (100%)** / **0/10 (0%)** | **4.6** / 289.8 | 0.00 s |
| **DSH `deepseek-flash`** | `300–302` | **3/3 (100%)** / 2/3 (66.7%) | **3/3 (100%)** / 3/3 (100%) | **6/6 (100%)** / 5/6 (83.3%) | **6.4** / 69.9 | 19.44 s |
| **Codex CLI `gpt-6.2-sol`** | `300–302` | 2/3 (66.7%) / 3/3 (100%) | **3/3 (100%)** / 1/3 (33.3%) | **5/6 (83.3%)** / 4/6 (66.7%) | **9.6** / 67.4 | **8.96 s** |

### G11 Open-Vocabulary VFM Grounding & Closed-Loop Pick (`v1.0.0`, 96 paired queries)

[Runner](../benchmarks/gauntlet11_vfm_grounding.py) · `openai/clip-vit-base-patch32` (`100%` active) vs deterministic `rua_geometry_only` on identical noisy RGB-D frames (`seeds 300–302`, 0 errors).

| Suite | Method | Queries | Top-1 Accuracy | Mean Centroid Err | Closed-Loop Pick (`--execute`) | Mean Grounding |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `maniskill_ycb_clutter` | `rua_geometry_only` | 30 | 18/30 (60.0%) | 161.6 mm | 10/30 (33.3%) | 2.9 ms |
| `maniskill_ycb_clutter` | **`rua_vfm` (CLIP ViT-B/32)** | 30 | **25/30 (83.3%, +23.3 pp)** | **77.3 mm (-52.2%)** | **15/30 (50.0%, +16.7 pp)** | 1893.0 ms |
| `mujoco_relational` | `rua_geometry_only` | 18 | 16/18 (88.9%) | 30.9 mm | — | 5.9 ms |
| `mujoco_relational` | **`rua_vfm` (CLIP ViT-B/32)** | 18 | **16/18 (88.9%, +0.0 pp)** | **30.9 mm** | — | 49.9 ms |

### G1–G8 Upgraded Single-Arm & Chained-Agent Holdout (`v1.0.0`, seeds `300–304` / `300–302`)

| Gauntlet | Suite / Scope | `v1.0.0` RUA Result | Paired Baseline / Notes |
| --- | --- | --- | --- |
| **G1** | 10 robots × `300–302` (150 eps) | 5 core arms **44/45 (97.8%)** (`Nom 15/15`, `Wir+ 15/15`, `Cam+ 14/15`); all 10 arms `15/30 / 15/30 / 14/30` | Wiring− `0/30` (1 clock-drift err on `UR5e s302`); Camera− `5/30`; `Panda/XArm7/Sawyer/Jaco` 9/9 (100%) |
| **G2** | MuJoCo × `300–304` (100 eps) | **23/25 (92.0%)** (`tabletop 5/5, clutter 5/5, shelf 5/5, bin 5/5, divider 3/5`) | Top-down A `11/25 (44.0%, 149.2 N)` vs RUA `52.1 N`; Joint-RRT B `22/25 (88.0%)`; Oracle C `13/25 (52.0%)` |
| **G2** | ManiSkill × `300–304` (40 eps) | `PickCube-v1` **5/5 (100%)**, `StackCube-v1` **2/5 (40%)** (`7/10 = 70%`) | `B · MPLib` unavailable under NumPy 2.2.6 ABI; Top-down A `8/10`, Oracle C `10/10` |
| **G3** | Live Recovery × `300–304` (40 eps) | Recovery ON **20/20 (100.0%)** (`drop / knock / bump / rewire` 5/5 each) | Recovery OFF **0/20 (0.0%)**; XY err `9.8 mm`, peak force `22.0 N` vs `234.0 N` |
| **G4** | Agent DX (`300–304` / `300–302`) | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | `0` errors across all 33 eps; live ready `8.29–10.86 s` (`gpt-6.2-sol`) / `9.64–23.51 s` (`deepseek-flash`), tilt est `9.99°–10.00°` |
| **G5** | Articulation × `300–304` (90 eps) | `Panda + XArm7` **26/30 (86.7%)** (`XArm7 15/15`, `Panda 11/15`); 6-DoF YAM door **2/5**, drawer `2/5` | Blind pull `20/30 (66.7%)`; doors **7/10 (70%)** vs `1/10 (10%)`; door/valve axis err **`0.011°–0.063°`** |
| **G6** | Mating × `300–304` (40 eps) | MuJoCo **8/10 (80.0%)** (`XArm7 5/5`, `Panda 3/5`); ManiSkill `0/10` | MuJoCo open-loop **1/10 (10.0%)** (`XArm7 0/5`); XArm7 `45.0 mm` depth, `0.77 mm` rad, `0.0°` tilt |
| **G7** | Non-Prehensile × `300–304` (50 eps) | MuJoCo **12/15 (80.0%)** (`push 5/5`, `upright 5/5`, `L-hook 2/5`); ManiSkill **12/30 (40.0%)** (`PushCube 4/5`, `PullCube 4/5`, `PokeCube 2/5`, `LiftPegUpright 2/5`) | MuJoCo open-loop push `0/5`; upright `0.00°` tilt (`12.45 N`); `PullCubeTool/PushT` `0/5` (zero `withdrawal_blocked`) |
| **G8** | 4-Stage Workshop (`300–304` / `300–302`) | Mock **3/5 (60.0%)** (comp `5/5`) · **Codex `gpt-6.2-sol`** **3/3 (100.0%)** · **DSH `deepseek-flash`** **0/3 (0%, comp `1/3`)** | Live `gpt-6.2-sol`: `44.0 mm` depth, `0.88 mm` rad, `0.0°` tilt, `0.00 mm` drawer, `10.21 s` ready, `0` repairs |

---

## Historical Archive (`v0.2.0–v0.3.0`, seeds `100–119` / `200–209`)

## Scoring

**Split discipline.** Use separate development seeds for implementation and tuning. Freeze code, assets, prompts and settings before a holdout. The reported runs use explicit subsets of 100–119 and a fresh 200–209 for G3. A rerun on any of these seeds is a replay. Use a new, untouched split to evaluate changes informed by these failures. The two G1 panels overlap in both robot identities and seeds.

**Controller inputs.** The [SensorHAL wrapper](../benchmarks/baselines.py) exposes observations and commands through the [RobotHAL contract](../rua/hal/contract.py). The policy gets robot geometry, task goals, RGB-D, available camera metadata, joint positions and velocities, and available effort, jaw or tactile signals. The fixture can perturb the scene and the auditor can inspect object state and contacts. Only the separately labelled **Tier-C (Privileged Oracle)** receives a source object pose. The other methods get neither object poses nor simulator masks. G2 methods share the same initial RGB-D digest for all 25 MuJoCo and 40 ManiSkill scene–seed pairs. Subsequent observations follow each controller's own actions.

**Sensor noise.** The [RealSense D435 preset](../rua/sim/noise.py) corrupts rendered depth between 0.10 and 3.5 m. For depth $z$ in metres, the axial Gaussian standard deviation is $0.0012 + 0.003z^2$ metres. At depth edges above 0.02 m, the model uses 20% flying-pixel probability and 15% edge dropout. Random dropout is 0.5%. Zero depth denotes a missing return. RGB also receives photometric jitter. Camera displacement is a separate intervention. These are simulated sensor effects.

**MuJoCo physical success.** The [auditor](../benchmarks/auditor.py) reads substep extrema from the simulator outside the policy. A 20 Hz command lasts 25 physics substeps of 2 ms each (500 Hz). Each scored episode has zero missing control ticks. The auditor checks all of the following.

| Check | Criterion |
| --- | --- |
| Lift | Object centre rises at least 45 mm above its initial height |
| Place | Final horizontal error ≤60 mm, plus height error ≤40 mm for a 3D goal |
| Release and settle | Released, followed by 40 idle control ticks covering at least 2.0 s of simulation |
| Final stability | Supported, tilt ≤20°, linear speed <0.025 m/s and angular speed <0.25 rad/s |

The stability check reads the **end** of the settling window. Force and penetration are diagnostics. Each force entry averages the maximum contact force in each episode, including failed episodes. A controller can finish its command queue and still fail placement. ManiSkill uses its own terminal task score, detailed in [G2](#g2-clutter-and-native-tasks).

**Reading the tables.** Rates use every scheduled trial, including errors. All eight receipts report zero execution errors. Continuous values are arithmetic means over available measurements. A dash marks a missing or inapplicable value. Planning time sums the recorded planner calls in an episode. It excludes perception, grasp and placement synthesis, agent reasoning and physical execution.

## G1 Cross-embodiment

[Runner](../benchmarks/gauntlet1_embodiment.py) · MuJoCo tabletop · 400 control ticks including calibration · red box to a fixed task target, with the workspace scaled for shorter arms.

Each robot–seed pair runs five conditions. **Nominal** uses the supplied wiring and camera metadata. **Wiring** permutes the arm command channels and flips signs. **Camera** displaces the first camera with a 12° and 5 cm perturbation while the reported pose stays stale. **Off** and **on** indicate whether the controller estimates the correction.

For this experiment the controller probes both polarities of each arm channel around the reset pose and fits the permutation and signs. It uses four depth views, measured joints, supplied intrinsics and the old extrinsics for the camera fit. These perturbations are tested separately. The two calibrated columns measure complete pick-and-place success.

### Five morphologies

Seeds 100–104 · 5 trials per cell · 5 robots × 5 seeds × 5 conditions = **125 episodes**.

| Robot | Nominal | Wiring off | Wiring on | Camera off | Camera on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panda | 100% | 0% | 100% | 0% | 80% |
| XArm7 | 100% | 0% | 100% | 0% | 80% |
| Sawyer | 100% | 0% | 100% | 0% | 100% |
| Jaco | 100% | 0% | 80% | 0% | 80% |
| i2rt_yam | 60% | 0% | 80% | 0% | 60% |
| **All** | **23/25 (92%)** | **0/25 (0%)** | **23/25 (92%)** | **0/25 (0%)** | **20/25 (80%)** |

The wiring map was exact in 25/25 trials. Mean tool-centre tracking error after the fit was 0.000083689 m. Camera translation and rotation errors averaged 0.012173 m and 0.78712°. On Jaco with wiring calibration, all five command sequences finished and four objects passed the stability check.

<details>
<summary>Five morphologies · detailed checks and stage timings</summary>

N = nominal, W = wiring, C = camera. The signs + and − indicate calibration on and off.

**Physical checks** · Percent of scheduled episodes passing each individual check. Distances are in metres, force in N and penetration in mm.

| Robot · case | Done % | Lift % | Place % | Release % | Stable % | XY error | Height error | Rise | Peak N | Pen. mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panda · N | 100 | 100 | 100 | 100 | 100 | 0.0069095 | 1.6664e-05 | 0.1322 | 50.451 | 1.5436 |
| Panda · W− | 0 | 20 | 0 | 0 | 0 | 2.6379 | 86.585 | 0.013576 | 4613.6 | 11.164 |
| Panda · W+ | 100 | 100 | 100 | 100 | 100 | 0.0064227 | 1.6664e-05 | 0.13525 | 47.037 | 1.5813 |
| Panda · C− | 0 | 0 | 0 | 0 | 0 | 0.36332 | 1.6664e-05 | 0 | 230.42 | 0.91209 |
| Panda · C+ | 80 | 80 | 80 | 80 | 80 | 0.07907 | 1.6664e-05 | 0.10642 | 28.908 | 0.887 |
| XArm7 · N | 100 | 100 | 100 | 100 | 100 | 0.0094434 | 1.6664e-05 | 0.13181 | 21.17 | 0.77156 |
| XArm7 · W− | 0 | 0 | 0 | 0 | 0 | 0.36332 | 1.6664e-05 | 0 | 1.6278 | 0.4899 |
| XArm7 · W+ | 100 | 100 | 100 | 100 | 100 | 0.0062938 | 1.6664e-05 | 0.13101 | 21.562 | 0.732 |
| XArm7 · C− | 0 | 0 | 0 | 0 | 0 | 0.36332 | 1.6664e-05 | 0 | 1.6278 | 0.4899 |
| XArm7 · C+ | 80 | 100 | 80 | 80 | 80 | 0.078397 | 0.10867 | 0.21376 | 21.357 | 0.71165 |
| Sawyer · N | 100 | 100 | 100 | 100 | 100 | 0.0077605 | 1.6664e-05 | 0.12772 | 10.581 | 1.3027 |
| Sawyer · W− | 0 | 0 | 0 | 0 | 0 | 0.35517 | 0.0010117 | 0.0034798 | 36324 | 9.7364 |
| Sawyer · W+ | 100 | 100 | 100 | 100 | 100 | 0.0083736 | 1.6664e-05 | 0.12563 | 9.65 | 1.1671 |
| Sawyer · C− | 0 | 0 | 0 | 0 | 0 | 0.36332 | 1.6664e-05 | 0 | 3309.4 | 0.93073 |
| Sawyer · C+ | 100 | 100 | 100 | 100 | 100 | 0.0089601 | 1.6664e-05 | 0.12461 | 12.039 | 1.2055 |
| Jaco · N | 100 | 100 | 100 | 100 | 100 | 0.018142 | 1.6664e-05 | 0.1266 | 13.902 | 3.3803 |
| Jaco · W− | 0 | 0 | 0 | 100 | 60 | 2.1185 | 102.45 | 0.010793 | 3154.3 | 26.931 |
| Jaco · W+ | 100 | 100 | 100 | 100 | 80 | 0.017068 | 0.00041666 | 0.12426 | 20.37 | 3.9231 |
| Jaco · C− | 0 | 0 | 0 | 0 | 0 | 0.36332 | 1.6664e-05 | 0 | 1.7562 | 0.98686 |
| Jaco · C+ | 80 | 80 | 80 | 80 | 80 | 0.086786 | 1.6664e-05 | 0.10112 | 11.498 | 2.9801 |
| i2rt_yam · N | 60 | 100 | 80 | 100 | 60 | 0.075087 | 0.030678 | 0.13108 | 6.4724 | 1.2013 |
| i2rt_yam · W− | 0 | 0 | 0 | 0 | 0 | 0.37676 | 1.6664e-05 | 0.0011728 | 252.07 | 6.1489 |
| i2rt_yam · W+ | 80 | 100 | 80 | 80 | 80 | 0.076202 | 0.024769 | 0.12711 | 9.0875 | 1.1202 |
| i2rt_yam · C− | 0 | 0 | 0 | 0 | 0 | 0.36058 | 1.6664e-05 | 0 | 14.891 | 0.65723 |
| i2rt_yam · C+ | 60 | 60 | 60 | 60 | 60 | 0.15031 | 1.6664e-05 | 0.077209 | 4.3742 | 0.7888 |
| All · N | 92 | 100 | 96 | 100 | 92 | 0.023468 | 0.006149 | 0.12988 | 20.515 | 1.6399 |
| All · W− | 0 | 4 | 0 | 20 | 12 | 1.1703 | 37.807 | 0.0058045 | 8869 | 10.894 |
| All · W+ | 96 | 100 | 96 | 96 | 92 | 0.022872 | 0.0050471 | 0.12865 | 21.541 | 1.7047 |
| All · C− | 0 | 0 | 0 | 0 | 0 | 0.36277 | 1.6664e-05 | 0 | 711.62 | 0.79536 |
| All · C+ | 80 | 84 | 80 | 80 | 80 | 0.080704 | 0.021747 | 0.12462 | 15.635 | 1.3146 |

**Stage means** · Milliseconds per episode with an observation for that stage.

| Robot · case | Perceive | ESDF | Grasp | Plan | Place |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panda · N | 225.03 | 13.984 | 90.025 | 35.193 | 29.071 |
| Panda · W− | 286.74 | 21.19 | 142.43 | 83.402 | 39.508 |
| Panda · W+ | 225.73 | 14.529 | 96.077 | 34.766 | 29.927 |
| Panda · C− | 559.88 | 90.115 | 926.4 | 337.98 | 77.955 |
| Panda · C+ | 226.14 | 23.69 | 90.268 | 213.55 | 27.11 |
| XArm7 · N | 374.76 | 23.915 | 86.075 | 12.362 | 33.483 |
| XArm7 · W− | 353.52 | 16.492 | – | 3.1296 | – |
| XArm7 · W+ | 382.27 | 24.274 | 112.21 | 12.603 | 32.51 |
| XArm7 · C− | 348.12 | 19.906 | 184.8 | 193.98 | 513.65 |
| XArm7 · C+ | 377.44 | 24.741 | 107.25 | 12.656 | 32.91 |
| Sawyer · N | 122.02 | 6.4906 | 62.676 | 72.243 | 26.391 |
| Sawyer · W− | 118.76 | 6.2658 | 62.465 | 4.663 | 25.788 |
| Sawyer · W+ | 119.59 | 6.7824 | 66.802 | 73.653 | 27.894 |
| Sawyer · C− | 656 | 30.391 | 3638.5 | 597.56 | 160.51 |
| Sawyer · C+ | 117.1 | 6.3574 | 73.738 | 75.35 | 28.103 |
| Jaco · N | 135.18 | 7.65 | 83.941 | 6.9374 | 14.086 |
| Jaco · W− | 350.64 | 15.207 | 100.98 | 45.388 | 17.086 |
| Jaco · W+ | 137.15 | 7.63 | 84.977 | 7.0389 | 13.963 |
| Jaco · C− | 283.61 | 15.849 | 40.541 | 196.19 | 93.685 |
| Jaco · C+ | 190.76 | 8.6548 | 88.253 | 5.8275 | 14.318 |
| i2rt_yam · N | 143.01 | 5.9843 | 371.46 | 35.544 | 1316 |
| i2rt_yam · W− | 100.83 | 3.918 | 320.99 | 8.1966 | 1272.3 |
| i2rt_yam · W+ | 99.348 | 4.1614 | 153.81 | 13.928 | 94.534 |
| i2rt_yam · C− | 223.23 | 10.411 | 1832 | 110.96 | 113.15 |
| i2rt_yam · C+ | 117.17 | 5.2532 | 380.76 | 227.56 | 1520.6 |
| All · N | 200 | 11.605 | 138.84 | 32.456 | 283.8 |
| All · W− | 242.1 | 12.614 | 157.47 | 28.956 | 354.42 |
| All · W+ | 192.82 | 11.475 | 102.77 | 28.398 | 39.766 |
| All · C− | 414.17 | 33.334 | 1401.9 | 307.61 | 170.79 |
| All · C+ | 205.72 | 13.739 | 150.54 | 101.96 | 337.53 |

**Calibration and motion** · Lengths in metres. TCP is the tool centre point. Speed columns are final linear and angular speeds.

| Robot · case | Min. clearance | Jaw at reset | TCP error | Fit residual | Rotation (°) | Translation | m/s | rad/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panda · N | 0.0038943 | 0.079 | – | – | – | – | 1.2678e-10 | 4.5012e-09 |
| Panda · W− | 0.0038644 | 0.079 | – | – | – | – | 18.429 | 5.0938 |
| Panda · W+ | 0.0038943 | 0.079 | 1.0915e-05 | – | – | – | 1.4358e-10 | 9.7068e-09 |
| Panda · C− | 0.0043652 | 0.079 | – | – | – | – | 1.2107e-10 | 4.1329e-09 |
| Panda · C+ | 0.0042791 | 0.079 | – | 0.018975 | 1.928 | 0.03027 | 1.282e-10 | 5.8209e-09 |
| XArm7 · N | 0.019088 | 0.088861 | – | – | – | – | 1.1556e-10 | 3.5918e-09 |
| XArm7 · W− | 0.024247 | 0.088861 | – | – | – | – | 1.283e-10 | 3.8676e-09 |
| XArm7 · W+ | 0.019357 | 0.088861 | 0.00013966 | – | – | – | 1.3437e-10 | 5.5209e-09 |
| XArm7 · C− | 0.024009 | 0.088861 | – | – | – | – | 1.1981e-10 | 3.5557e-09 |
| XArm7 · C+ | 0.019647 | 0.088861 | – | 0.012372 | 0.09041 | 0.00090237 | 7.3922e-05 | 0.00017883 |
| Sawyer · N | 0.013875 | 0.0605 | – | – | – | – | 1.2804e-10 | 5.1299e-09 |
| Sawyer · W− | 0.013875 | 0.0605 | – | – | – | – | 0.0003857 | 0.003083 |
| Sawyer · W+ | 0.013827 | 0.0605 | 1.5117e-05 | – | – | – | 1.1897e-10 | 3.163e-09 |
| Sawyer · C− | 0.016607 | 0.0605 | – | – | – | – | 1.216e-10 | 2.4287e-09 |
| Sawyer · C+ | 0.014169 | 0.0605 | – | 0.0019702 | 0.055337 | 0.0016177 | 1.2464e-10 | 2.6368e-09 |
| Jaco · N | 0.019797 | 0.11713 | – | – | – | – | 1.2693e-10 | 2.5096e-09 |
| Jaco · W− | 0.019128 | 0.11713 | – | – | – | – | 20.045 | 4.121 |
| Jaco · W+ | 0.019008 | 0.11713 | 1.4132e-06 | – | – | – | 1.3046e-10 | 2.5609e-09 |
| Jaco · C− | 0.019538 | 0.11713 | – | – | – | – | 1.1562e-10 | 3.4008e-09 |
| Jaco · C+ | 0.023192 | 0.11713 | – | 0.0060541 | 0.085704 | 0.00078201 | 1.2812e-10 | 3.9954e-09 |
| i2rt_yam · N | 0.0045934 | 0.074648 | – | – | – | – | 0.0009308 | 0.001963 |
| i2rt_yam · W− | 0.0045934 | 0.074648 | – | – | – | – | 1.1371e-10 | 2.7992e-09 |
| i2rt_yam · W+ | 0.0048802 | 0.074648 | 0.00025134 | – | – | – | 0.00030892 | 0.00078554 |
| i2rt_yam · C− | 0.0033904 | 0.074648 | – | – | – | – | 1.1726e-10 | 2.3137e-09 |
| i2rt_yam · C+ | 0.0048802 | 0.074648 | – | 0.017141 | 1.7762 | 0.027292 | 1.2772e-10 | 2.3761e-09 |
| All · N | 0.01225 | 0.084027 | – | – | – | – | 0.00018616 | 0.0003926 |
| All · W− | 0.013141 | 0.084027 | – | – | – | – | 7.6948 | 1.8436 |
| All · W+ | 0.012193 | 0.084027 | 8.3689e-05 | – | – | – | 6.1784e-05 | 0.00015711 |
| All · C− | 0.013772 | 0.084027 | – | – | – | – | 1.1907e-10 | 3.1663e-09 |
| All · C+ | 0.013581 | 0.084027 | – | 0.011303 | 0.78712 | 0.012173 | 1.4785e-05 | 3.5769e-05 |

</details>

### Ten robots

Seeds 100–101 · 2 trials per cell · 10 robots × 2 seeds × 5 conditions = **100 episodes**. This expands the asset set by five models.

| Robot | Nominal | Wiring off | Wiring on | Camera off | Camera on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panda | 100% | 0% | 100% | 0% | 100% |
| UR5e | 0% | 0% | 0% | 0% | 0% |
| IIWA | 0% | 0% | 0% | 0% | 0% |
| Kinova3 | 0% | 0% | 0% | 0% | 0% |
| XArm7 | 100% | 0% | 100% | 0% | 100% |
| Sawyer | 100% | 0% | 100% | 0% | 100% |
| Jaco | 100% | 0% | 100% | 0% | 100% |
| agilex_piper | 0% | 0% | 0% | 0% | 0% |
| i2rt_yam | 50% | 0% | 50% | 0% | 50% |
| unitree_z1 | 0% | 0% | 0% | 0% | 0% |
| **All** | **9/20 (45%)** | **0/20 (0%)** | **9/20 (45%)** | **0/20 (0%)** | **9/20 (45%)** |

The fitted wiring matched all 20 injected maps. Final placement succeeded in 9 of those trials. Mean camera errors were 0.019086 m and 1.4817°. The wider asset test exposes limitations that the smaller panel misses.

<details>
<summary>Ten robots · detailed checks and stage timings</summary>

N = nominal, W = wiring, C = camera. The signs + and − indicate calibration on and off.

**Physical checks** · Percent of scheduled episodes passing each individual check. Distances are in metres, force in N and penetration in mm.

| Robot · case | Done % | Lift % | Place % | Release % | Stable % | XY error | Height error | Rise | Peak N | Pen. mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panda · N | 100 | 100 | 100 | 100 | 100 | 0.0070299 | 1.6664e-05 | 0.13372 | 99.44 | 2.4576 |
| Panda · W− | 0 | 50 | 0 | 0 | 0 | 6.0515 | 216.46 | 0.033941 | 4451.7 | 13.423 |
| Panda · W+ | 100 | 100 | 100 | 100 | 100 | 0.0063899 | 1.6664e-05 | 0.13748 | 98.149 | 2.4183 |
| Panda · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 573.51 | 1.5453 |
| Panda · C+ | 100 | 100 | 100 | 100 | 100 | 0.0046482 | 1.6664e-05 | 0.13068 | 53.863 | 0.99147 |
| UR5e · N | 0 | 0 | 0 | 0 | 0 | 0.36443 | 1.6664e-05 | 0 | 63.684 | 2.6468 |
| UR5e · W− | 0 | 0 | 0 | 0 | 0 | 0.38264 | 0.0010309 | 0.0054122 | 4887.4 | 23.11 |
| UR5e · W+ | 0 | 0 | 0 | 0 | 0 | 0.364 | 1.6664e-05 | 0 | 64.522 | 2.7928 |
| UR5e · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 3.3003 | 3.7394 |
| UR5e · C+ | 0 | 0 | 0 | 0 | 0 | 0.36466 | 1.6664e-05 | 0 | 62.088 | 2.8177 |
| IIWA · N | 0 | 100 | 0 | 100 | 50 | 0.36181 | 0.0010167 | 0.14121 | 71.79 | 14.545 |
| IIWA · W− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 93.759 | 12.337 |
| IIWA · W+ | 0 | 100 | 0 | 100 | 0 | 0.35936 | 0.0020167 | 0.095271 | 70.234 | 14.446 |
| IIWA · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 65.95 | 14.217 |
| IIWA · C+ | 0 | 50 | 0 | 50 | 0 | 0.26893 | 0.0010167 | 0.064675 | 80.115 | 14.344 |
| Kinova3 · N | 0 | 50 | 0 | 100 | 50 | 1.8361 | 11.516 | 0.063721 | 1369.7 | 19.153 |
| Kinova3 · W− | 0 | 0 | 0 | 0 | 0 | 5.8904 | 41.675 | 0.018607 | 5340.8 | 19.555 |
| Kinova3 · W+ | 0 | 0 | 0 | 50 | 50 | 0.37148 | 1.6664e-05 | 0.002747 | 98.477 | 3.7641 |
| Kinova3 · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 2.7207 | 3.1785 |
| Kinova3 · C+ | 0 | 0 | 0 | 50 | 50 | 0.37272 | 1.6664e-05 | 0.0033273 | 98.783 | 4.9243 |
| XArm7 · N | 100 | 100 | 100 | 100 | 100 | 0.010578 | 1.6664e-05 | 0.13261 | 21.066 | 0.69497 |
| XArm7 · W− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 1.5189 | 0.48969 |
| XArm7 · W+ | 100 | 100 | 100 | 100 | 100 | 0.0024791 | 1.6664e-05 | 0.13386 | 22.009 | 0.94137 |
| XArm7 · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 1.5189 | 0.48969 |
| XArm7 · C+ | 100 | 100 | 100 | 100 | 100 | 0.0083315 | 1.6664e-05 | 0.13601 | 21.303 | 0.81351 |
| Sawyer · N | 100 | 100 | 100 | 100 | 100 | 0.005259 | 1.6664e-05 | 0.12828 | 10.404 | 1.418 |
| Sawyer · W− | 0 | 0 | 0 | 0 | 0 | 0.34736 | 0.0015042 | 0.0035982 | 51438 | 14.556 |
| Sawyer · W+ | 100 | 100 | 100 | 100 | 100 | 0.0089746 | 1.6664e-05 | 0.12554 | 9.2438 | 1.2302 |
| Sawyer · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 8196.4 | 0.48972 |
| Sawyer · C+ | 100 | 100 | 100 | 100 | 100 | 0.0082225 | 1.6664e-05 | 0.12528 | 8.4659 | 1.3607 |
| Jaco · N | 100 | 100 | 100 | 100 | 100 | 0.01416 | 1.6664e-05 | 0.12939 | 9.1611 | 3.1886 |
| Jaco · W− | 0 | 0 | 0 | 100 | 50 | 0.43433 | 0.0010167 | 0.0075853 | 1383.7 | 27.331 |
| Jaco · W+ | 100 | 100 | 100 | 100 | 100 | 0.018732 | 1.6664e-05 | 0.12712 | 12.325 | 3.231 |
| Jaco · C− | 0 | 0 | 0 | 0 | 0 | 0.36514 | 1.6664e-05 | 0 | 1.8398 | 1.7322 |
| Jaco · C+ | 100 | 100 | 100 | 100 | 100 | 0.016127 | 1.6664e-05 | 0.12586 | 12.545 | 3.2087 |
| agilex_piper · N | 0 | 0 | 0 | 50 | 50 | 0.36064 | 2.9092e-05 | 0.00048172 | 1.872 | 0.80869 |
| agilex_piper · W− | 0 | 0 | 0 | 50 | 50 | 0.36103 | 2.9092e-05 | 0 | 184.58 | 9.5934 |
| agilex_piper · W+ | 0 | 0 | 0 | 100 | 100 | 0.36156 | 2.4525e-05 | 0.0010084 | 2.0867 | 1.0053 |
| agilex_piper · C− | 0 | 0 | 0 | 0 | 0 | 0.36103 | 2.9092e-05 | 0 | 1.5036 | 0.49826 |
| agilex_piper · C+ | 0 | 0 | 0 | 100 | 100 | 0.36248 | 2.9092e-05 | 0.00080813 | 2.417 | 1.017 |
| i2rt_yam · N | 50 | 100 | 50 | 100 | 50 | 0.17766 | 0.063459 | 0.13061 | 6.5485 | 1.3792 |
| i2rt_yam · W− | 0 | 0 | 0 | 0 | 0 | 0.36119 | 1.6664e-05 | 0 | 282.87 | 3.4235 |
| i2rt_yam · W+ | 50 | 100 | 50 | 50 | 50 | 0.18587 | 0.061897 | 0.1277 | 5.7443 | 1.1984 |
| i2rt_yam · C− | 0 | 0 | 0 | 0 | 0 | 0.36119 | 1.6664e-05 | 0 | 34.698 | 0.90747 |
| i2rt_yam · C+ | 50 | 50 | 50 | 50 | 50 | 0.18479 | 1.6664e-05 | 0.06678 | 3.4215 | 0.71408 |
| unitree_z1 · N | 0 | 0 | 0 | 0 | 0 | 7.1644 | 62.884 | 0.015112 | 462.35 | 28.767 |
| unitree_z1 · W− | 0 | 0 | 0 | 0 | 0 | 0.36146 | 1.6664e-05 | 0 | 1.5189 | 0.4899 |
| unitree_z1 · W+ | 0 | 50 | 0 | 0 | 0 | 7.8989 | 52.967 | 0.052471 | 478.6 | 21.042 |
| unitree_z1 · C− | 0 | 0 | 0 | 0 | 0 | 0.36146 | 1.6664e-05 | 0 | 1.5189 | 0.4899 |
| unitree_z1 · C+ | 0 | 0 | 0 | 0 | 0 | 0.36146 | 1.6664e-05 | 0 | 1.5189 | 0.4899 |
| All · N | 45 | 65 | 45 | 75 | 60 | 1.0302 | 7.4464 | 0.087514 | 211.6 | 7.5058 |
| All · W− | 0 | 5 | 0 | 15 | 10 | 1.492 | 25.814 | 0.0069143 | 6806.6 | 12.431 |
| All · W+ | 45 | 65 | 45 | 70 | 60 | 0.95777 | 5.3031 | 0.080319 | 86.14 | 5.207 |
| All · C− | 0 | 0 | 0 | 0 | 0 | 0.36396 | 1.7907e-05 | 0 | 888.3 | 2.7287 |
| All · C+ | 45 | 50 | 45 | 65 | 60 | 0.19524 | 0.00011791 | 0.065343 | 34.452 | 3.0681 |

**Stage means** · Milliseconds per episode with an observation for that stage.

| Robot · case | Perceive | ESDF | Grasp | Plan | Place |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panda · N | 231.17 | 14.329 | 89.086 | 5.9548 | 28.845 |
| Panda · W− | 299.82 | 29.037 | 117.19 | 113.15 | 28.797 |
| Panda · W+ | 228.46 | 16.082 | 106.62 | 28.946 | 28.909 |
| Panda · C− | 418.63 | 99.692 | 1037 | 787.05 | 70.205 |
| Panda · C+ | 169.09 | 10.778 | 87.182 | 62.012 | 25.364 |
| UR5e · N | 213.53 | 10.978 | 185.27 | 837.09 | 44.461 |
| UR5e · W− | 144.65 | 7.1562 | 119.76 | 398.23 | 32.998 |
| UR5e · W+ | 286 | 17.5 | 281.23 | 965.27 | 54.521 |
| UR5e · C− | 407.87 | 16.236 | 51.464 | 1685.2 | 102.37 |
| UR5e · C+ | 201.61 | 12.376 | 149.46 | 835.01 | 45.52 |
| IIWA · N | 132.52 | 8.8279 | 96.805 | 82.271 | 35.504 |
| IIWA · W− | 120.62 | 8.0333 | 99.969 | 83.347 | 37.686 |
| IIWA · W+ | 125.91 | 7.9389 | 102.23 | 74.099 | 24.134 |
| IIWA · C− | 472.71 | 26.962 | 190.21 | 621.91 | 276.7 |
| IIWA · C+ | 418.03 | 21.487 | 182.27 | 184.41 | 42.458 |
| Kinova3 · N | 430.4 | 22.413 | 367.65 | 40.694 | 99.548 |
| Kinova3 · W− | 351.05 | 17.377 | 163.77 | 51.513 | 51.391 |
| Kinova3 · W+ | 415.81 | 20.928 | 369.52 | 36.879 | 99.449 |
| Kinova3 · C− | 433.09 | 24.97 | 978 | 430.61 | 2712.6 |
| Kinova3 · C+ | 405.19 | 21.946 | 346.16 | 68.184 | 97.216 |
| XArm7 · N | 410.06 | 31.712 | 104.93 | 14.702 | 39.119 |
| XArm7 · W− | 358.71 | 18.409 | – | 3.0332 | – |
| XArm7 · W+ | 385.68 | 24.422 | 118.65 | 12.226 | 34.654 |
| XArm7 · C− | 293.55 | 17.566 | 320.56 | 2.6481 | 986.97 |
| XArm7 · C+ | 376.75 | 23.575 | 100.05 | 13.714 | 38.19 |
| Sawyer · N | 131.08 | 6.6793 | 65.836 | 72.116 | 26.314 |
| Sawyer · W− | 118.7 | 6.3862 | 63.866 | 4.7393 | 26.399 |
| Sawyer · W+ | 117.83 | 6.3848 | 83.462 | 73.901 | 30.035 |
| Sawyer · C− | 554.32 | 27.617 | 6852.7 | 315.39 | 223.6 |
| Sawyer · C+ | 110.91 | 6.4229 | 50.795 | 73.535 | 26.071 |
| Jaco · N | 140.36 | 7.7721 | 78.53 | 6.6674 | 14.247 |
| Jaco · W− | 191.99 | 9.7701 | 119.12 | 8.0467 | 20.34 |
| Jaco · W+ | 135.1 | 7.4757 | 91.366 | 6.6937 | 13.812 |
| Jaco · C− | 208.89 | 12.53 | 36.312 | 54.46 | 11.538 |
| Jaco · C+ | 131.56 | 7.6617 | 72.474 | 6.4973 | 13.966 |
| agilex_piper · N | 148.83 | 7.21 | 3212.2 | 77.677 | 1343.8 |
| agilex_piper · W− | 108.06 | 4.845 | 2924.6 | 5.8453 | 1292.7 |
| agilex_piper · W+ | 143.13 | 6.8638 | 2031.1 | 54.588 | 1375.3 |
| agilex_piper · C− | 285.07 | 12.28 | 31.297 | 84.508 | 122.99 |
| agilex_piper · C+ | 143.62 | 6.7253 | 1220.5 | 54.486 | 118.42 |
| i2rt_yam · N | 146.63 | 5.6053 | 512.8 | 58.504 | 1872.7 |
| i2rt_yam · W− | 96.46 | 3.7202 | 448.98 | 7.308 | 1851.7 |
| i2rt_yam · W+ | 100.1 | 3.8168 | 115.22 | 11.274 | 100.36 |
| i2rt_yam · C− | 345.43 | 13.664 | 436.53 | 160.45 | 112.62 |
| i2rt_yam · C+ | 142.78 | 7.1822 | 82.458 | 411.3 | 51.648 |
| unitree_z1 · N | 304.07 | 21.369 | 1296.9 | 94.313 | 2017.3 |
| unitree_z1 · W− | 99.401 | 7.0037 | 1087.1 | 6.8677 | 1925.3 |
| unitree_z1 · W+ | 246.83 | 17.187 | 984.78 | 17.911 | 2903.4 |
| unitree_z1 · C− | 353.39 | 31.396 | 1720.9 | 2.6009 | 2079.2 |
| unitree_z1 · C+ | 126.02 | 13.862 | 1416.1 | – | 2531.2 |
| All · N | 228.86 | 13.69 | 601 | 133.78 | 552.19 |
| All · W− | 188.95 | 11.174 | 571.59 | 75.08 | 585.26 |
| All · W+ | 218.48 | 12.86 | 428.42 | 133.98 | 466.46 |
| All · C− | 377.3 | 28.291 | 1468.5 | 460.24 | 746.55 |
| All · C+ | 222.56 | 13.201 | 370.75 | 189.91 | 181.52 |

**Calibration and motion** · Lengths in metres. TCP is the tool centre point. Speed columns are final linear and angular speeds.

| Robot · case | Min. clearance | Jaw at reset | TCP error | Fit residual | Rotation (°) | Translation | m/s | rad/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panda · N | 0.0038943 | 0.079 | – | – | – | – | 1.3805e-10 | 7.2981e-09 |
| Panda · W− | 0.0038943 | 0.079 | – | – | – | – | 46.072 | 12.735 |
| Panda · W+ | 0.0038943 | 0.079 | 1.1182e-05 | – | – | – | 1.3368e-10 | 7.072e-09 |
| Panda · C− | 0.0050715 | 0.079 | – | – | – | – | 1.3364e-10 | 6.9234e-09 |
| Panda · C+ | 0.0044903 | 0.079 | – | 0.018038 | 0.31773 | 0.0035945 | 1.3172e-10 | 7.159e-09 |
| UR5e · N | 0.0028084 | 0.070409 | – | – | – | – | 1.1399e-10 | 2.6054e-09 |
| UR5e · W− | 0.0028086 | 0.070409 | – | – | – | – | 0.00086639 | 0.0089474 |
| UR5e · W+ | 0.0032797 | 0.070409 | 8.7552e-07 | – | – | – | 1.054e-10 | 3.3366e-09 |
| UR5e · C− | 0.00046424 | 0.070409 | – | – | – | – | 1.2384e-10 | 2.004e-09 |
| UR5e · C+ | 0.0027815 | 0.070409 | – | 0.023348 | 0.064822 | 0.0014682 | 1.096e-10 | 2.8543e-09 |
| IIWA · N | 0.0017137 | 0.084193 | – | – | – | – | 1.3496e-10 | 3.7878e-09 |
| IIWA · W− | 0.0017137 | 0.084193 | – | – | – | – | 1.2115e-10 | 3.0952e-09 |
| IIWA · W+ | 0.0015656 | 0.084193 | 1.0668e-05 | – | – | – | 1.154e-10 | 2.6094e-09 |
| IIWA · C− | 0.0031593 | 0.084193 | – | – | – | – | 1.2181e-10 | 4.1726e-09 |
| IIWA · C+ | 0.0046865 | 0.084193 | – | 0.0055532 | 0.088381 | 0.0011854 | 1.231e-10 | 3.6482e-09 |
| Kinova3 · N | 0.01881 | 0.071834 | – | – | – | – | 10.669 | 18.22 |
| Kinova3 · W− | 0.013683 | 0.071834 | – | – | – | – | 20.251 | 17.457 |
| Kinova3 · W+ | 0.01983 | 0.071834 | 3.5406e-06 | – | – | – | 1.2425e-10 | 1.683e-09 |
| Kinova3 · C− | 0.019602 | 0.071834 | – | – | – | – | 1.2509e-10 | 3.7567e-09 |
| Kinova3 · C+ | 0.018785 | 0.071834 | – | 0.0041484 | 0.064611 | 0.0016478 | 1.1299e-10 | 2.9778e-09 |
| XArm7 · N | 0.019423 | 0.088861 | – | – | – | – | 1.1263e-10 | 3.6563e-09 |
| XArm7 · W− | 0.024197 | 0.088861 | – | – | – | – | 1.3703e-10 | 5.4472e-09 |
| XArm7 · W+ | 0.021807 | 0.088861 | 0.00013999 | – | – | – | 1.5727e-10 | 1.0231e-08 |
| XArm7 · C− | 0.02431 | 0.088861 | – | – | – | – | 1.1265e-10 | 3.0679e-09 |
| XArm7 · C+ | 0.021647 | 0.088861 | – | 0.012622 | 0.13926 | 0.0010742 | 1.1106e-10 | 2.2729e-09 |
| Sawyer · N | 0.012124 | 0.0605 | – | – | – | – | 1.2616e-10 | 5.7308e-09 |
| Sawyer · W− | 0.012124 | 0.0605 | – | – | – | – | 0.00096425 | 0.0077076 |
| Sawyer · W+ | 0.012028 | 0.0605 | 1.5085e-05 | – | – | – | 1.2926e-10 | 3.0646e-09 |
| Sawyer · C− | 0.021856 | 0.0605 | – | – | – | – | 1.1814e-10 | 2.1555e-09 |
| Sawyer · C+ | 0.01297 | 0.0605 | – | 0.0019279 | 0.038077 | 0.0018332 | 1.1984e-10 | 3.2403e-09 |
| Jaco · N | 0.021255 | 0.11713 | – | – | – | – | 1.3097e-10 | 3.023e-09 |
| Jaco · W− | 0.019357 | 0.11713 | – | – | – | – | 1.0313e-10 | 2.4179e-09 |
| Jaco · W+ | 0.020058 | 0.11713 | 1.6874e-06 | – | – | – | 1.3003e-10 | 1.5347e-09 |
| Jaco · C− | 0.019425 | 0.11713 | – | – | – | – | 1.1462e-10 | 3.7237e-09 |
| Jaco · C+ | 0.021086 | 0.11713 | – | 0.0056956 | 0.073161 | 0.00094601 | 1.2981e-10 | 6.3423e-09 |
| agilex_piper · N | 0.026306 | 0 | – | – | – | – | 6.672e-12 | 7.3707e-09 |
| agilex_piper · W− | 0.026488 | 0 | – | – | – | – | 6.6722e-12 | 3.9366e-09 |
| agilex_piper · W+ | 0.025894 | 0 | 0.00021548 | – | – | – | 2.1888e-05 | 0.00043965 |
| agilex_piper · C− | 0.023885 | 0 | – | – | – | – | 1.0731e-11 | 1.6641e-08 |
| agilex_piper · C+ | 0.018339 | 0 | – | 0.0050422 | 0.12279 | 0.0021577 | 4.8947e-11 | 1.9502e-09 |
| i2rt_yam · N | 0.0048802 | 0.074648 | – | – | – | – | 0.00077446 | 0.0028935 |
| i2rt_yam · W− | 0.0048802 | 0.074648 | – | – | – | – | 1.1711e-10 | 2.4083e-09 |
| i2rt_yam · W+ | 0.0048802 | 0.074648 | 0.00024811 | – | – | – | 0.0007723 | 0.0019638 |
| i2rt_yam · C− | 0.0026456 | 0.074648 | – | – | – | – | 1.3199e-10 | 1.5751e-09 |
| i2rt_yam · C+ | 0.0048802 | 0.074648 | – | 0.034304 | 3.7688 | 0.062701 | 1.2815e-10 | 2.0118e-09 |
| unitree_z1 · N | 7.8947e-05 | 0 | – | – | – | – | 24.864 | 67.597 |
| unitree_z1 · W− | 0.014298 | 0 | – | – | – | – | 1.0294e-10 | 2.8447e-09 |
| unitree_z1 · W+ | 0.014298 | 0 | 0.00018446 | – | – | – | 22.853 | 40.5 |
| unitree_z1 · C− | 0.015496 | 0 | – | – | – | – | 1.1727e-10 | 3.6505e-09 |
| unitree_z1 · C+ | – | 0 | – | 0.0036828 | 10.14 | 0.11425 | 1.2783e-10 | 2.709e-09 |
| All · N | 0.011376 | 0.064657 | – | – | – | – | 3.5534 | 8.582 |
| All · W− | 0.011958 | 0.064657 | – | – | – | – | 6.6325 | 3.0208 |
| All · W+ | 0.013194 | 0.064657 | 8.3108e-05 | – | – | – | 2.2854 | 4.0503 |
| All · C− | 0.014275 | 0.064657 | – | – | – | – | 1.1098e-10 | 4.7671e-09 |
| All · C+ | 0.012738 | 0.064657 | – | 0.011436 | 1.4817 | 0.019086 | 1.1431e-10 | 3.5166e-09 |

</details>

## G2 Clutter and native tasks

[Runner](../benchmarks/gauntlet2_clutter.py) · Panda · noisy RGB-D · four methods per scene and seed.

| Method | What changes |
| --- | --- |
| **RUA Full** | Six-degree-of-freedom (6-DoF) grasp and placement, 3D distance-field planning and feedback |
| **A** | Four-degree-of-freedom top-down grasp, linear motion and recovery disabled. This changes several components together. |
| **B** | RUA's 6-DoF pipeline with **MPLib 0.1.1**, RRT-Connect and local distance-field refinement. This is the planner comparison. |
| **C** | **Tier-C (Privileged Oracle)** supplies the source pose. The controller still needs a feasible grasp, transport and placement. |

B used the native `mplib` backend for all 79 logged MuJoCo calls and all 85 logged ManiSkill calls. The pose oracle is a diagnostic with additional inputs. It can still fail contact or path constraints.

### MuJoCo

Seeds 100–104 · 400 control ticks · 5 scenes × 5 seeds × 4 methods = **100 episodes**. Values are successful stable placements.

| Scene | RUA Full | A | B · MPLib | C · privileged |
| --- | ---: | ---: | ---: | ---: |
| Tabletop | 5/5 | 5/5 | 4/5 | 5/5 |
| Clutter | 5/5 | 5/5 | 5/5 | 5/5 |
| Divider | 4/5 | 1/5 | 4/5 | 3/5 |
| Shelf | 4/5 | 0/5 | 4/5 | 0/5 |
| Bin | 4/5 | 0/5 | 4/5 | 0/5 |
| **All** | **22/25 (88.0%)** | **11/25 (44.0%)** | **21/25 (84.0%)** | **13/25 (52.0%)** |

| Method | Mean plan (ms) | Mean peak force (N) | Mean peak penetration (mm) |
| --- | ---: | ---: | ---: |
| RUA Full | 58.217 | 46.687 | 1.595 |
| A | – | 180.97 | 1.3638 |
| B · MPLib | 1379.7 | 67.328 | 1.8724 |
| C · privileged | 89.689 | 123.36 | 1.7188 |

B took **23.7×** as long to plan on average (1379.7 vs 58.2 ms, 25 observations per method). Its slowest episode took 15,596.6 ms. The medians were 267.6 ms for B and 57.0 ms for Full. Full had one more success than B. The **3.9×** force ratio compares **A** with Full (181.0 vs 46.7 N), driven especially by divider contacts.

<details>
<summary>MuJoCo · detailed checks and stage timings</summary>

**Physical checks** · Percent of scheduled episodes passing each individual check. Distances are in metres, force in N and penetration in mm.

| Scene · method | Done % | Lift % | Place % | Release % | Stable % | XY error | Height error | Rise | Peak N | Pen. mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tabletop · Full | 100 | 100 | 100 | 100 | 100 | 0.0069095 | 1.6664e-05 | 0.1322 | 50.451 | 1.5436 |
| tabletop · A | 100 | 100 | 100 | 100 | 100 | 0.0071517 | 1.6664e-05 | 0.13377 | 13.888 | 0.97609 |
| tabletop · B | 80 | 100 | 80 | 100 | 80 | 0.078836 | 0.00041666 | 0.15454 | 53.738 | 2.9579 |
| tabletop · C | 100 | 100 | 100 | 100 | 100 | 0.0032663 | 1.6664e-05 | 0.13126 | 55.423 | 1.1366 |
| clutter · Full | 100 | 100 | 100 | 100 | 100 | 0.0053111 | 1.6664e-05 | 0.13736 | 16.393 | 0.96273 |
| clutter · A | 100 | 100 | 100 | 100 | 100 | 0.0055974 | 1.6664e-05 | 0.13869 | 11.944 | 0.87643 |
| clutter · B | 100 | 100 | 100 | 100 | 100 | 0.0054158 | 1.6664e-05 | 0.13818 | 16.393 | 0.96273 |
| clutter · C | 100 | 100 | 100 | 100 | 100 | 0.002834 | 1.6664e-05 | 0.13936 | 27.788 | 0.96792 |
| divider · Full | 80 | 100 | 80 | 100 | 80 | 0.077371 | 0.053959 | 0.33749 | 104.42 | 2.6814 |
| divider · A | 40 | 40 | 40 | 40 | 20 | 0.19966 | 0.00021666 | 0.096946 | 606.01 | 2.8568 |
| divider · B | 80 | 100 | 80 | 100 | 80 | 0.077391 | 0.053959 | 0.33613 | 104.42 | 2.6814 |
| divider · C | 60 | 60 | 60 | 60 | 60 | 0.11299 | 1.6664e-05 | 0.19219 | 184.01 | 3.6203 |
| shelf · Full | 80 | 80 | 80 | 80 | 80 | 0.052695 | 0.033417 | 0.14224 | 16.002 | 1.0755 |
| shelf · A | 0 | 0 | 0 | 0 | 0 | 0.201 | 0.16702 | 0 | 1.4231 | 0.48878 |
| shelf · B | 80 | 80 | 80 | 80 | 80 | 0.052776 | 0.033417 | 0.15055 | 15.774 | 0.96739 |
| shelf · C | 0 | 0 | 0 | 0 | 0 | 0.19458 | 0.16702 | 0.00088089 | 64.885 | 1.8647 |
| bin · Full | 100 | 100 | 100 | 100 | 80 | 0.013499 | 1.6664e-05 | 0.15358 | 46.174 | 1.712 |
| bin · A | 0 | 0 | 0 | 0 | 0 | 0.33956 | 1.6664e-05 | 0 | 271.58 | 1.6209 |
| bin · B | 80 | 100 | 80 | 100 | 80 | 0.064341 | 0.00021666 | 0.18241 | 146.32 | 1.7925 |
| bin · C | 0 | 0 | 0 | 0 | 0 | 0.33956 | 1.6664e-05 | 0 | 284.7 | 1.0044 |
| All · Full | 92 | 96 | 92 | 96 | 88 | 0.031157 | 0.017485 | 0.18057 | 46.687 | 1.595 |
| All · A | 48 | 48 | 48 | 48 | 44 | 0.15059 | 0.033457 | 0.073881 | 180.97 | 1.3638 |
| All · B | 84 | 96 | 84 | 96 | 84 | 0.055752 | 0.017605 | 0.19236 | 67.328 | 1.8724 |
| All · C | 52 | 52 | 52 | 52 | 52 | 0.13064 | 0.033417 | 0.092738 | 123.36 | 1.7188 |

**Stage means** · Milliseconds per episode with an observation for that stage.

| Scene · method | Perceive | ESDF | Grasp | Plan | Place |
| --- | ---: | ---: | ---: | ---: | ---: |
| tabletop · Full | 217.82 | 14.267 | 94.374 | 37.601 | 30.848 |
| tabletop · A | 220.42 | – | 5.2739 | – | 29.615 |
| tabletop · B | 304.27 | 20.636 | 95.218 | 3253.3 | 30.59 |
| tabletop · C | 221.28 | 14.253 | 83.478 | 44.594 | 36.027 |
| clutter · Full | 220.97 | 14.098 | 91.95 | 5.6964 | 12.269 |
| clutter · A | 221.43 | – | 4.6175 | – | 12.763 |
| clutter · B | 218.53 | 14.342 | 92.05 | 49.712 | 12.219 |
| clutter · C | 217.22 | 14.155 | 72.205 | 5.9951 | 19.984 |
| divider · Full | 303.97 | 19.795 | 947.79 | 66.101 | 69.103 |
| divider · A | 278.08 | – | 4.5966 | – | 14.422 |
| divider · B | 312.85 | 21.807 | 934.88 | 1942.1 | 68.32 |
| divider · C | 562.64 | 35.548 | 1015.6 | 175.5 | 46.901 |
| shelf · Full | 386.81 | 20.228 | 581.64 | 82.76 | 1385.1 |
| shelf · A | 380.96 | – | 12.221 | – | 1885.4 |
| shelf · B | 381.11 | 20.296 | 578.47 | 1117.3 | 1379 |
| shelf · C | 424.84 | 21.971 | 1094 | 29.665 | 13029 |
| bin · Full | 108.69 | 8.2483 | 76.859 | 98.927 | 21.086 |
| bin · A | 95.225 | – | 4.1385 | – | 12.832 |
| bin · B | 147.65 | 10.913 | 152.49 | 536.14 | 18.565 |
| bin · C | 183.59 | 13.594 | 201.59 | 192.69 | 19.358 |
| All · Full | 247.65 | 15.327 | 358.52 | 58.217 | 303.67 |
| All · A | 239.22 | – | 6.1695 | – | 391 |
| All · B | 272.88 | 17.599 | 370.62 | 1379.7 | 301.75 |
| All · C | 321.92 | 19.904 | 493.37 | 89.689 | 2630.3 |

**Clearance and settling** · Clearance in metres and final speeds after the settling interval.

| Scene · method | Min. clearance | m/s | rad/s | Settle (s) |
| --- | ---: | ---: | ---: | ---: |
| tabletop · Full | 0.0038943 | 1.2678e-10 | 4.5012e-09 | 2 |
| tabletop · A | – | 1.2569e-10 | 4.6148e-09 | 2 |
| tabletop · B | 0.0038943 | 1.3656e-10 | 3.6621e-09 | 2 |
| tabletop · C | 0.0038943 | 1.2005e-10 | 2.4099e-09 | 2 |
| clutter · Full | 0.0038943 | 1.405e-10 | 1.4821e-09 | 2 |
| clutter · A | – | 1.3106e-10 | 2.9747e-09 | 2 |
| clutter · B | 0.0038943 | 1.3205e-10 | 1.8097e-09 | 2 |
| clutter · C | 0.0038943 | 1.3725e-10 | 3.9326e-09 | 2 |
| divider · Full | 0.0024603 | 0.00019163 | 0.00098392 | 2 |
| divider · A | – | 1.5325e-10 | 7.5887e-09 | 2 |
| divider · B | 0.0024603 | 0.00019159 | 0.00098353 | 2 |
| divider · C | 0.0033199 | 1.2772e-10 | 4.0093e-09 | 2 |
| shelf · Full | 0.0038943 | 8.668e-05 | 0.0023357 | 2 |
| shelf · A | – | 1.3969e-05 | 0.00039619 | 2 |
| shelf · B | 0.0038943 | 3.6816e-05 | 0.00099894 | 2 |
| shelf · C | 0.0038943 | 2.1906e-05 | 0.00060574 | 2 |
| bin · Full | 0.0049553 | 1.3031e-10 | 3.0819e-09 | 2 |
| bin · A | – | 1.0192e-10 | 3.6231e-09 | 2 |
| bin · B | 0.0049557 | 1.4864e-10 | 7.228e-09 | 2 |
| bin · C | 0.0020132 | 1.2632e-10 | 1.8287e-09 | 2 |
| All · Full | 0.0038197 | 5.5662e-05 | 0.00066392 | 2 |
| All · A | – | 2.7939e-06 | 7.9243e-05 | 2 |
| All · B | 0.0038198 | 4.5681e-05 | 0.0003965 | 2 |
| All · C | 0.0034032 | 4.3814e-06 | 0.00012115 | 2 |

</details>

### ManiSkill 3.0

GPU RGB-D rendering with D435 noise · 50-step native horizon · 40 task–seed pairs × 4 methods = **160 episodes**. Each controller uses the same Panda base frame, a 0.48 rad maximum joint step and 2 mm requested clearance.

| Task | Seeds | RUA Full | A | B · MPLib | C · privileged |
| --- | --- | ---: | ---: | ---: | ---: |
| PickCube-v1 | 100–109 | 10/10 (100%) | 9/10 (90%) | 10/10 (100%) | 10/10 (100%) |
| StackCube-v1 | 100–109 | 10/10 (100%) | 9/10 (90%) | 10/10 (100%) | 8/10 (80%) |
| PickSingleYCB-v1 | 100–119 | 14/20 (70%) | 11/20 (55%) | 14/20 (70%) | 13/20 (65%) |
| **All** | | **34/40 (85.0%)** | **29/40 (72.5%)** | **34/40 (85.0%)** | **31/40 (77.5%)** |

Both pick tasks supply the delivery XYZ to all methods and require the object to be held at the goal. StackCube targets the green support localized from RGB-D. The runner records `native_success` from the last environment evaluation at termination or truncation. These rows carry `audit_status="native"`, so the MuJoCo auditor's `scored` count is zero.

Full and B had identical success outcomes on all 40 pairs. Mean planning time was **4.6018 ms** for Full and **28.04 ms** for B, a **6.1×** ratio over 39 measured episodes per method. All 40 count toward success. The 20 YCB draws cover 16 distinct model IDs.

<details>
<summary>ManiSkill · detailed checks and stage timings</summary>

**Native diagnostics** · Distances in metres. The environment may terminate before the engine returns a completion flag.

| Task · method | Done % | Final error | Lift | Min. clearance | Step limit (rad) | Requested clearance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PickCube-v1 · Full | – | 0.0080595 | 0.12826 | 0.0060205 | 0.48 | 0.002 |
| PickCube-v1 · A | 0 | 0.039108 | 0.11047 | – | 0.48 | 0.002 |
| PickCube-v1 · B | – | 0.0080637 | 0.12829 | 0.0060206 | 0.48 | 0.002 |
| PickCube-v1 · C | – | 0.009957 | 0.13416 | 0.0051745 | 0.48 | 0.002 |
| StackCube-v1 · Full | – | 0.0059472 | 0.12289 | 0.0055818 | 0.48 | 0.002 |
| StackCube-v1 · A | – | 0.015417 | 0.12096 | – | 0.48 | 0.002 |
| StackCube-v1 · B | – | 0.0058059 | 0.12287 | 0.0055821 | 0.48 | 0.002 |
| StackCube-v1 · C | 0 | 0.037592 | 0.10993 | 0.005963 | 0.48 | 0.002 |
| PickSingleYCB-v1 · Full | 5 | 0.04954 | 0.10257 | 0.0063388 | 0.48 | 0.002 |
| PickSingleYCB-v1 · A | 5 | 0.079989 | 0.086846 | – | 0.48 | 0.002 |
| PickSingleYCB-v1 · B | 5 | 0.04954 | 0.10257 | 0.0063391 | 0.48 | 0.002 |
| PickSingleYCB-v1 · C | – | 0.062062 | 0.098051 | 0.0063737 | 0.48 | 0.002 |
| All · Full | 2.5 | 0.028272 | 0.11407 | 0.0060631 | 0.48 | 0.002 |
| All · A | 2.5 | 0.053626 | 0.10128 | – | 0.48 | 0.002 |
| All · B | 2.5 | 0.028238 | 0.11407 | 0.0060633 | 0.48 | 0.002 |
| All · C | 0 | 0.042918 | 0.11005 | 0.0059715 | 0.48 | 0.002 |

**Stage means** · Milliseconds per episode with an observation for that stage.

| Task · method | Perceive | ESDF | Grasp | Plan | Place |
| --- | ---: | ---: | ---: | ---: | ---: |
| PickCube-v1 · Full | 37.733 | 1.6061 | 23.586 | 4.037 | 2.744 |
| PickCube-v1 · A | 37.197 | – | 3.0212 | – | 1.978 |
| PickCube-v1 · B | 37.469 | 1.5286 | 23.434 | 22.575 | 2.775 |
| PickCube-v1 · C | 37.606 | 1.4444 | 21.407 | 4.3734 | 2.7469 |
| StackCube-v1 · Full | 79.454 | 2.9821 | 35.733 | 4.5882 | 10.002 |
| StackCube-v1 · A | 79.017 | – | 4.4343 | – | 9.0268 |
| StackCube-v1 · B | 77.616 | 2.7461 | 35.319 | 27.157 | 9.8736 |
| StackCube-v1 · C | 78.071 | 2.755 | 244.1 | 4.7867 | 248.57 |
| PickSingleYCB-v1 · Full | 86.859 | 1.4453 | 138.34 | 4.9062 | 67.718 |
| PickSingleYCB-v1 · A | 72.893 | – | 3.4111 | – | 2.2053 |
| PickSingleYCB-v1 · B | 85.958 | 1.3957 | 139.44 | 31.38 | 61.681 |
| PickSingleYCB-v1 · C | 96.665 | 1.6729 | 36.869 | 5.3391 | 11.371 |
| All · Full | 72.726 | 1.8697 | 83.998 | 4.6018 | 37.045 |
| All · A | 65.5 | – | 3.5694 | – | 3.8538 |
| All · B | 71.75 | 1.7665 | 84.408 | 28.04 | 34.003 |
| All · C | 77.252 | 1.8863 | 84.81 | 4.964 | 68.514 |

</details>

## G3 Live recovery

[Runner](../benchmarks/gauntlet3_recovery.py) · Panda tabletop · seeds 200–209 · 400 control ticks · 5 conditions × 10 seeds × 3 methods = **150 episodes**.

All three methods use a vertical pinch and fixed wrist orientation. The recovery runner holds grasp geometry constant and owns the retry logic. **ON** responds to sensor events and can retry once. **OFF** records the same alarms without recovery. **D** fixes its waypoints in advance and logs alarms in the background.

| Condition | ON | OFF | D · open-loop | Detection ms ON / OFF / D | ON recovery steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 10/10 | 10/10 | 9/10 | – | – |
| Mid-air drop | 10/10 | 0/10 | 0/10 | 50 / 50 / 50 | 27 |
| Lateral knock | 10/10 | 0/10 | 0/10 | 200 / 200 / 200 | 9.8 |
| Camera bump | 10/10 | 0/10 | 0/10 | 50 / 50 / 50 | 67.5 |
| Live rewiring | 10/10 | 0/10 | 0/10 | 200 / 200 / 1930 | 90.5 |
| **Disturbed only** | **40/40 (100.0%)** | **0/40 (0.0%)** | **0/40 (0.0%)** | **125 / 125 / 557.5** | **48.7** |

The 30 nominal trials had **zero false alarms**, ten trials per method. All 120 disturbed trials had valid injections and matching detections. Detection latency runs from injection to the first matching alarm on the **simulation clock**. Recovery steps count the local intervention before the retry. Mean episode peak forces for the disturbed trials were **19.223 N** (ON), **204.4 N** (OFF) and **135.08 N** (D). The largest OFF mean was 769.99 N during rewiring.

| Intervention | Trigger and scoring evidence |
| --- | --- |
| Mid-air drop | Force the jaw open at carry tick 10. The object must be ≥45 mm above its start, fall to within 15 mm of it in 0.70 s and rise ≥45 mm again. All 10 ON trials achieved a true relift, versus 0/10 for OFF and D each. Mean height at injection was 0.090417 m for ON. |
| Lateral knock | Impulse at tick 8. The audit requires 80–120 mm horizontal displacement after 400 ms. Mean displacement was 0.11463 m. ON reacquires a settled target from successive images. |
| Camera bump | Rotate fixed cameras by 12° about X and translate 50 mm after the reference frame. ON uses five calibration poses. Mean post-fit errors were 0.14577° and 2.7217 mm. |
| Live rewiring | Swap and invert the first two arm channels at tick 8. ON lets the servos settle, probes relative joint displacements and retries with the new mapping. |

<details>
<summary>Recovery · detailed checks and stage timings</summary>

**Physical checks** · Percent of scheduled episodes passing each individual check. Distances are in metres, force in N and penetration in mm.

| Condition · method | Done % | Lift % | Place % | Release % | Stable % | XY error | Height error | Rise | Peak N | Pen. mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal · ON | 100 | 100 | 100 | 100 | 100 | 0.0076371 | 1.6664e-05 | 0.13372 | 12.965 | 0.93529 |
| nominal · OFF | 100 | 100 | 100 | 100 | 100 | 0.0076371 | 1.6664e-05 | 0.13372 | 12.965 | 0.93529 |
| nominal · D | 100 | 100 | 100 | 90 | 90 | 0.010594 | 1.6664e-05 | 0.096081 | 22.291 | 1.9381 |
| midair_drop · ON | 100 | 100 | 100 | 100 | 100 | 0.010254 | 1.6664e-05 | 0.13555 | 15.81 | 5.1715 |
| midair_drop · OFF | 0 | 100 | 0 | 100 | 100 | 0.36263 | 1.6664e-05 | 0.093808 | 14.308 | 5.1715 |
| midair_drop · D | 100 | 100 | 0 | 90 | 90 | 0.25147 | 1.6664e-05 | 0.082078 | 28.619 | 4.6785 |
| lateral_knock · ON | 100 | 100 | 100 | 100 | 100 | 0.0073756 | 1.6664e-05 | 0.13129 | 31.665 | 2.0373 |
| lateral_knock · OFF | 0 | 0 | 0 | 0 | 0 | 0.36254 | 1.6664e-05 | 0.021831 | 31.665 | 2.0373 |
| lateral_knock · D | 100 | 0 | 0 | 90 | 90 | 0.36254 | 1.6664e-05 | 0.021831 | 31.665 | 2.0373 |
| camera_bump · ON | 100 | 100 | 100 | 100 | 100 | 0.0052367 | 1.6664e-05 | 0.13647 | 14.362 | 0.99718 |
| camera_bump · OFF | 0 | 0 | 0 | 0 | 0 | 0.36242 | 1.6664e-05 | 0 | 1.6258 | 0.48999 |
| camera_bump · D | 100 | 0 | 20 | 100 | 60 | 0.10268 | 0.0015717 | 0.013276 | 478.41 | 3.9513 |
| live_rewire · ON | 100 | 100 | 100 | 100 | 100 | 0.0070257 | 1.6664e-05 | 0.13601 | 15.057 | 0.99909 |
| live_rewire · OFF | 0 | 0 | 0 | 0 | 0 | 0.36165 | 0.00061666 | 0.0073975 | 769.99 | 7.6758 |
| live_rewire · D | 100 | 0 | 0 | 90 | 90 | 0.36242 | 1.6664e-05 | 0 | 1.6258 | 0.48999 |
| All · ON | 100 | 100 | 100 | 100 | 100 | 0.007473 | 1.6664e-05 | 0.13483 | 19.223 | 2.3013 |
| All · OFF | 0 | 25 | 0 | 25 | 25 | 0.36231 | 0.00016666 | 0.030759 | 204.4 | 3.8436 |
| All · D | 100 | 25 | 5 | 92.5 | 82.5 | 0.26978 | 0.00040542 | 0.029296 | 135.08 | 2.7893 |

**Stage means** · Milliseconds per episode with an observation for that stage.

| Condition · method | Perceive | ESDF | Grasp | Plan | Place |
| --- | ---: | ---: | ---: | ---: | ---: |
| nominal · ON | 199.41 | 0 | 0.024933 | 22.606 | 22.524 |
| nominal · OFF | 200.93 | 0 | 0.024484 | 22.632 | 22.551 |
| nominal · D | 80.47 | 0 | – | 11.573 | – |
| midair_drop · ON | 401.83 | 0 | 0.050581 | 50.251 | 48.553 |
| midair_drop · OFF | 199.42 | 0 | 0.024928 | 22.791 | 22.523 |
| midair_drop · D | 79.854 | 0 | – | 11.448 | – |
| lateral_knock · ON | 289.29 | 0 | 0.050108 | 136.85 | 37.195 |
| lateral_knock · OFF | 205.35 | 0 | 0.025039 | 21.159 | 24.714 |
| lateral_knock · D | 82.776 | 0 | – | 11.416 | – |
| camera_bump · ON | 234.03 | 0 | 0.025917 | 20.843 | 26.378 |
| camera_bump · OFF | 419.99 | 0 | 0.028563 | 41.757 | 8.0596 |
| camera_bump · D | 145.68 | 0 | – | 13.393 | – |
| live_rewire · ON | 390.26 | 0 | 0.048023 | 91.614 | 49.778 |
| live_rewire · OFF | 197.32 | 0 | 0.024086 | 51.121 | 22.287 |
| live_rewire · D | 79.438 | 0 | – | 11.408 | – |
| All · ON | 328.85 | 0 | 0.043657 | 74.889 | 40.476 |
| All · OFF | 255.52 | 0 | 0.025654 | 34.207 | 19.687 |
| All · D | 96.936 | 0 | – | 11.916 | – |

**Clearance and settling** · Clearance in metres and final speeds after the settling interval.

| Condition · method | Min. clearance | m/s | rad/s | Settle (s) |
| --- | ---: | ---: | ---: | ---: |
| nominal · ON | 0.0038943 | 1.2952e-10 | 4.4852e-09 | 2 |
| nominal · OFF | 0.0038943 | 1.2952e-10 | 4.4852e-09 | 2 |
| nominal · D | – | 1.1797e-10 | 3.2702e-09 | 2 |
| midair_drop · ON | 0.0038943 | 1.2577e-10 | 4.6933e-09 | 2 |
| midair_drop · OFF | 0.0038943 | 1.2093e-10 | 3.1464e-09 | 2 |
| midair_drop · D | – | 1.2287e-10 | 3.1318e-09 | 2 |
| lateral_knock · ON | 0.0038943 | 1.1972e-10 | 2.6276e-09 | 2 |
| lateral_knock · OFF | 0.0038943 | 1.1561e-10 | 3.5875e-09 | 2 |
| lateral_knock · D | – | 1.1941e-10 | 1.796e-09 | 2 |
| camera_bump · ON | 0.0038943 | 1.2962e-10 | 4.0113e-09 | 2 |
| camera_bump · OFF | 0.0050865 | 1.36e-10 | 4.7653e-09 | 2 |
| camera_bump · D | – | 9.3047e-05 | 0.0036257 | 2 |
| live_rewire · ON | 0.0038149 | 1.234e-10 | 3.6465e-09 | 2 |
| live_rewire · OFF | 0.0038943 | 1.2737e-10 | 3.4977e-09 | 2 |
| live_rewire · D | – | 1.2509e-10 | 1.5191e-09 | 2 |
| All · ON | 0.0038744 | 1.2463e-10 | 3.7447e-09 | 2 |
| All · OFF | 0.0041923 | 1.2498e-10 | 3.7492e-09 | 2 |
| All · D | – | 2.3262e-05 | 0.00090642 | 2 |

</details>

## G4 Live agent

[Runner](../benchmarks/gauntlet4_agent_dx.py) · Panda tabletop · 20 Hz live control · 10,000-tick budget · the same noisy sensor boundary and independent MuJoCo placement audit.

- **Compose** requests a red-box transfer to the left zone. The prompt specifies `sense`, `grasp` and `place`, 3 mm squeeze and 18 mm placement clearance.
- **Amend** changes the destination to the right zone during approach. The replacement program must implement the new goal.
- **Escalate** tilts the side camera by 10°. A local event handler holds for four ticks. Persistent displacement triggers a request to re-sense and increase both squeeze and clearance. The fixture estimates the tilt correction from depth-derived table normals.

The physical audit and the program check (`composition_ok`) both passed on **12/12 live** and **15/15 scripted** episodes. These are constrained composition tests. The live runs use `CodexCLIProvider`. Low and High Effort label separate batches, each with two seeds per scenario. The mock returns predetermined programs. The open-loop controls appear only for composition and have no agent timing.

| Batch | Seeds | Compose | Amend | Escalate | Physical total | D · compose only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Live CLI Reasoning Agent — Low Effort | 100–101 | 2/2 | 2/2 | 2/2 | **6/6 (100%)** | 1/2 |
| Live CLI Reasoning Agent — High Effort | 100–101 | 2/2 | 2/2 | 2/2 | **6/6 (100%)** | – |
| Deterministic mock | 100–104 | 5/5 | 5/5 | 5/5 | **15/15 (100%)** | 4/5 |

### Request latency

Each number is a **scenario mean in seconds**. Compose uses the initial request. Amend and escalate use the replacement request. The live scenario means span **9.15–9.99 s to ready** and **9.45–10.26 s to action**. There are two observations per live cell. Individual episodes vary.

- **Ready** (`request_to_ready_s`) starts at dispatch and includes queueing, model reasoning, streaming, validation and binding.
- **Action** (`request_to_action_s`) starts at the same dispatch and ends at the first changed approach, carry or place command sent to the HAL. Standby, sensing and unchanged targets are excluded.
- **Change → ready/action** starts at the amendment or escalation event. **Session** covers the full live run, including any earlier request and physical command sequence.

| Batch / task | Ready (s) | Action (s) | Change → ready (s) | Change → action (s) | Session (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low / compose | 9.6329 | 9.9122 | – | – | 16.034 |
| Low / amend | 9.5982 | 9.8617 | 9.5984 | 9.8618 | 26.627 |
| Low / escalate | 9.1542 | 9.453 | 9.1699 | 9.4687 | 24.82 |
| High / compose | 9.3051 | 9.6657 | – | – | 15.798 |
| High / amend | 9.9907 | 10.263 | 9.9908 | 10.263 | 25.942 |
| High / escalate | 9.7658 | 10.052 | 9.7808 | 10.067 | 25.346 |
| Mock / compose | 0.0018148 | 0.2536 | – | – | 6.6768 |
| Mock / amend | 0.014132 | 0.27563 | 0.014271 | 0.27577 | 7.0289 |
| Mock / escalate | 0.013857 | 0.36419 | 0.027623 | 0.37796 | 7.9954 |

### Controller and provider breakdown

**Done** measures dispatch to the completed response. **Install** (`compile_and_install_s`) is ready minus done. **TTFT** is time to first token, and `adapt_s` runs from that token to readiness. Scripted responses have no streamed first token. These secondary intervals explain the request time.

| Batch / task | Done (s) | Install (s) | TTFT (s) | `adapt_s` | Change → dispatch (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low / compose | 9.6163 | 0.016655 | 9.4247 | 0.20818 | – |
| Low / amend | 9.5797 | 0.018473 | 9.4448 | 0.15339 | 0.00013692 |
| Low / escalate | 9.1388 | 0.015346 | 8.9292 | 0.225 | 0.015672 |
| High / compose | 9.2805 | 0.024592 | 9.0522 | 0.25288 | – |
| High / amend | 9.9684 | 0.022313 | 9.3946 | 0.59603 | 0.0001383 |
| High / escalate | 9.7335 | 0.032304 | 9.6189 | 0.14691 | 0.015012 |
| Mock / compose | 0.0013759 | 0.0004389 | – | – | – |
| Mock / amend | 0.00013107 | 0.014 | – | – | 0.00013901 |
| Mock / escalate | 0.00012078 | 0.013736 | – | – | 0.013766 |

The live scenario means for `compile_and_install_s` range from **15.346 to 32.304 ms**. The live composition runs spent **85.284 / 94.422 ms** on perception, **6.8215 / 7.8167 ms** on the distance field, **27.105 / 23.55 ms** on grasp synthesis and **13.761 / 14.427 ms** on placement synthesis (Low / High). Stage times accumulate across the episode, including repeated work after a change. ESDF time includes sensing overhead after subtracting perception. Plan time includes trajectory assembly after subtracting synthesis.

| Batch / task | Perceive (ms) | ESDF (ms) | Grasp (ms) | Plan (ms) | Place (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low / compose | 85.284 | 6.8215 | 27.105 | 126.68 | 13.761 |
| Low / amend | 170.38 | 14.914 | 44.164 | 217.32 | 11.362 |
| Low / escalate | 155.41 | 13.332 | 53.356 | 309.98 | 12.655 |
| Low · D / compose | 80.214 | – | – | 11.167 | – |
| High / compose | 94.422 | 7.8167 | 23.55 | 205.14 | 14.427 |
| High / amend | 182.11 | 14.668 | 45.353 | 219.06 | 13.57 |
| High / escalate | 188.22 | 15.763 | 51.593 | 200.6 | 16.926 |
| Mock / compose | 83.931 | 7.1978 | 20.659 | 130.96 | 16.314 |
| Mock / amend | 158.4 | 13.024 | 55.063 | 204.9 | 12.121 |
| Mock / escalate | 158.5 | 27.99 | 54.404 | 265.07 | 16.726 |
| Mock · D / compose | 81.368 | – | – | 11.376 | – |

<details>
<summary>G4 · physical diagnostics and camera estimates</summary>

Distances are in metres, force in N, penetration in mm and tilt in degrees. Each escalation detected the injected tilt. D denotes the separate open-loop control in that batch.

| Batch / task | Lift % | Place % | Release % | Stable % | XY error | Height error | Rise | Peak N | Pen. mm | Tilt estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low / compose | 100 | 100 | 100 | 100 | 0.0162 | 1.6664e-05 | 0.094333 | 112.64 | 3.1119 | – |
| Low / amend | 100 | 100 | 100 | 100 | 0.008505 | 1.6664e-05 | 0.2329 | 96.336 | 2.8024 | – |
| Low / escalate | 100 | 100 | 100 | 100 | 0.010437 | 1.6664e-05 | 0.1028 | 14.257 | 2.3195 | 9.9855 |
| Low · D / compose | 100 | 100 | 50 | 50 | 0.009655 | 1.6664e-05 | 0.096257 | 13.151 | 1.9325 | – |
| High / compose | 100 | 100 | 100 | 100 | 0.0087665 | 1.6664e-05 | 0.099303 | 15.212 | 1.8679 | – |
| High / amend | 100 | 100 | 100 | 100 | 0.0099816 | 1.6664e-05 | 0.23337 | 197.58 | 2.3688 | – |
| High / escalate | 100 | 100 | 100 | 100 | 0.0078573 | 1.6664e-05 | 0.12681 | 82.697 | 2.2215 | 9.9874 |
| Mock / compose | 100 | 100 | 100 | 100 | 0.0084989 | 1.6664e-05 | 0.10871 | 22.831 | 1.8495 | – |
| Mock / amend | 100 | 100 | 100 | 100 | 0.0089213 | 1.6664e-05 | 0.23231 | 46.51 | 2.2018 | – |
| Mock / escalate | 100 | 100 | 100 | 100 | 0.0086419 | 1.6664e-05 | 0.1169 | 38.229 | 2.8102 | 9.9964 |
| Mock · D / compose | 100 | 100 | 80 | 80 | 0.010231 | 1.6664e-05 | 0.09586 | 15.164 | 1.7632 | – |

</details>

### Multi-model evaluation & v0.2.1 compiler-guided self-healing

To test provider generality beyond a single reasoning CLI, we benchmarked five additional live models on the identical 500 Hz MuJoCo holdout harness (`compose`, `amend`, `escalate`; `timeout_s=120`).

| Model & Provider | Seeds | Version / Retries | Composition OK | 500 Hz Physical | `ProgramError` | Compose ready | Amend ready | Escalate ready | Mean ready |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Codex CLI `gpt-6.2-sol` (high) | 100–101 | v0.2.0 (`retries=0`) | **6/6 (100%)** | **6/6 (100%)** | 0 | 9.10 s | **7.47 s** | 8.26 s | **8.28 s** |
| Codex CLI `gpt-6.2-sol` (low) | 100–101 | v0.2.0 (`retries=0`) | **6/6 (100%)** | **6/6 (100%)** | 0 | 8.89 s | 8.02 s | 9.25 s | **8.72 s** |
| Codex CLI `gpt-6.3-astra` (low) | 100–101 | v0.2.0 (`retries=0`) | **6/6 (100%)** | **6/6 (100%)** | 0 | 9.63 s | 9.60 s | 9.15 s | 9.46 s |
| Codex CLI `gpt-6.3-astra` (high) | 100–101 | v0.2.0 (`retries=0`) | **6/6 (100%)** | **6/6 (100%)** | 0 | 9.31 s | 9.99 s | 9.77 s | 9.69 s |
| DashScope `deepseek-v4.1-flash-1017` | 100–101 | v0.2.0 (`retries=0`) | **6/6 (100%)** | **6/6 (100%)** | 0 | **6.27 s** | 11.65 s | 15.75 s | 11.22 s |
| DSH `deepseek-flash` | 100–101 | v0.2.0 (`retries=0`) | 5/6 (83.3%) | 5/6 (83.3%) | 1 | 22.19 s | 9.54 s | **5.73 s** | 12.49 s |
| DashScope `qwen3.8-flash` | 100–101 | v0.2.0 (`retries=0`) | 5/6 (83.3%) | **6/6 (100%)** | 0 | 17.00 s | 48.74 s | 63.92 s | 43.22 s |
| DashScope `qwen3.8-omni-flash` | 100–101 | v0.2.0 (`retries=0`) | 5/6 (83.3%) | 5/6 (83.3%) | 0 (1 timeout) | 17.23 s | 15.95 s | 86.23 s | 39.80 s |
| **DashScope `deepseek-v4.1-flash-1017`** | **100–104 (5 seeds)** | **v0.2.0 (`retries=0`)** | 10/15 (66.7%) | **9/15 (60.0%)** | **5** | 18.39 s | 6.57 s | 16.36 s | 13.77 s |
| **DashScope `deepseek-v4.1-flash-1017`** | **100–104 (5 seeds)** | **v0.2.1 (`retries=1`)** | **14/15 (93.3%)** | **14/15 (93.3%)** | **0** | 22.38 s | 39.52 s | 24.09 s | 28.66 s |
| **DSH `deepseek-flash`** | **100–104 (5 seeds)** | **v0.2.1 (`retries=1`)** | **14/15 (93.3%)** | **14/15 (93.3%)** | **0** | 15.43 s | 15.76 s | 30.63 s | 20.61 s |

**Root-cause breakdown of the v0.2.1 +33.3 pp lift (48 live requests across both 5-seed runs):**
1. **Zero-retry compiler fixes (`rua/program.py`)**: Allowing non-motion `sense()` before `tune(...)` eliminated 5 would-be `ProgramError` crashes (4 on DashScope, 1 on DSH) with zero retry latency, while explicit grammar lines in `GUIDE` prevented `return` and subscript-mutation errors across all 48 requests.
2. **Single-transaction 1-shot compiler repair (`rua/client.py`, `rua/pipeline.py`)**: On DashScope `amend 100`, `amend 102`, and `amend 104`, attempt 1 emitted only `def on_event(...)` with zero top-level skills. `validate_source()` returned `program emitted 0 skill steps; call at least one declared skill at top level` inside the same off-HAL worker while 500 Hz standby kept running; **3/3 (100%)** repaired on attempt 2 and passed full physical placement.
3. **Remaining 2 non-compile failures (disclosed honestly)**: DashScope `amend 101` intercepted the live amendment inside its own local `on_event` handler with a logic bug that placed the box back in `left` (`xy_error=0.228 m`); DSH `escalate 101` hit the 120 s `TimeoutError` on request 0 (14/14 passed on all other DSH episodes).

## G5 Articulated manipulation

[Runner](../benchmarks/gauntlet5_articulated.py) · 500 Hz MuJoCo · RealSense D435 depth noise · 350 control ticks + 20 settle ticks · paired `rua_screw_id` (online 1-DoF screw-axis identification + compliant manifold tracking) vs `blind_pull` (open-loop straight-line pull along handle normal) on identical seeded resets (`seeds 100–104`).

Physical pass criteria after settling: drawer slide `|qpos| >= 0.14 m`, hinged door `|qpos| >= 0.70 rad`, rotary valve `|qpos| >= 0.70 rad`. Zero execution errors across all 72 episodes.

### Panda & XArm7 (60 paired episodes, seeds 100–104)

| Robot | Mechanism | `rua_screw_id` | `blind_pull` | Joint-type ID | Mean axis err (°) | Mean peak force ON / OFF (N) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Panda | `articulated_drawer` | **5/5 (100%)** | 5/5 (100%) | 5/5 | 0.923 | **14.0** / 15.9 |
| Panda | `articulated_door` (L/R hinge) | **3/5 (60%)** | 0/5 (0%) | 5/5 | **0.060** | 62.8 / 41.2 |
| Panda | `articulated_valve` | **5/5 (100%)** | 3/5 (60%) | 5/5 | **0.065** | 47.4 / 41.8 |
| XArm7 | `articulated_drawer` | **5/5 (100%)** | 5/5 (100%) | 5/5 | **0.052** | **182.3** / 185.3 |
| XArm7 | `articulated_door` (L/R hinge) | **5/5 (100%)** | 1/5 (20%) | 5/5 | **0.030** | **207.2** / 340.7 |
| XArm7 | `articulated_valve` | **5/5 (100%)** | 5/5 (100%) | 5/5 | **0.023** | 356.6 / 356.6 |
| **Combined** | **All mechanisms** | **28/30 (93.3%)** | **19/30 (63.3%)** | **30/30 (100%)** | — | Hinged doors: **8/10 (80%)** vs **1/10 (10%)** (+70.0 pp) |

### Zero-shot 6-DoF `i2rt_yam` (12 paired episodes, seeds 100–102)

| Robot | Mechanism | `rua_screw_id` | `blind_pull` | Axis err (°) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `i2rt_yam` | `articulated_drawer` | **2/3 (67%)** | 2/3 (67%) | — | Seed 102 `approach_blocked` on tight 6-DoF reach |
| `i2rt_yam` | `articulated_door` | **1/3 (33%)** | 0/3 (0%) | **0.009** | Seeds 100–101 `unreachable_pose` on 6-DoF wrist arc |

## G6 Tight-clearance mating

[Runner](../benchmarks/gauntlet6_mating.py) · RealSense D435 depth noise · paired `rua_compliant_spiral` (guarded touchdown + Archimedean spiral search + compliant relaxation + 3 mm wedge backoff) vs `open_loop_direct` on identical seeded resets (`seeds 100–104`).

### MuJoCo 1.5 mm clearance (20 paired episodes, 500 Hz + 2 s settle)

Physical pass criteria after release and 40 settling ticks: radial error `<= 10 mm`, insertion depth `>= 20 mm`, tilt `<= 15°`, speed `< 0.025 m/s`.

| Robot | `rua_compliant_spiral` | `open_loop_direct` | Mean depth ON / OFF | Mean radial err ON / OFF | Mean tilt ON / OFF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panda | **2/5 (40%)** | 1/5 (20%) | **27.2** / 9.8 mm | 38.7 / 3.9 mm | 25.2° / 3.9° |
| XArm7 | **5/5 (100%)** | 0/5 (0%) | **45.0** / 0.6 mm | **0.8** / 5.0 mm | **0.0°** / 3.6° |
| **Combined** | **7/10 (70.0%)** | **1/10 (10.0%)** | **+60.0 pp** | — | Panda seeds 100–101 failed via `jaw_spread` |

### ManiSkill 3.0 GPU (`PegInsertionSide-v1` & `PlugCharger-v1`, 20 paired episodes)

| Task | Horizon | `rua_compliant_spiral` | `open_loop_direct` | Mean spiral points ON / OFF | Dominant stop |
| --- | ---: | ---: | ---: | ---: | --- |
| `PegInsertionSide-v1` | 100 ticks | 0/5 (0%) | 0/5 (0%) | 17.0 / 0.0 | `native time limit` vs `blocked_at_entry` |
| `PlugCharger-v1` | 200 ticks | 0/5 (0%) | 0/5 (0%) | 74.8 / 0.0 | `native time limit` vs `blocked_at_entry` |

Both tasks expose an honest horizon gap: noisy side-view localization offsets exceed the sub-millimetre chamfer, and while spiral search actively explores 17–75 points (vs immediate `blocked_at_entry` open-loop), the 100/200-tick native horizon expires before seating completes.

## G7 Non-prehensile manipulation

[Runner](../benchmarks/gauntlet7_nonprehensile.py) · RealSense D435 depth noise · `seeds 100–104` (50 episodes total, zero execution errors).

### MuJoCo 500 Hz (20 episodes)

| Scene | Method | Success | Notes |
| --- | --- | ---: | --- |
| `nonprehensile_push` (15 cm ungraspable slab) | `rua_closed_loop` | **5/5 (100%)** | Mean peak contact force `21.2 N` |
| `nonprehensile_push` (15 cm ungraspable slab) | `open_loop` | 0/5 (0%) | **+100.0 pp** gain from closed-loop re-sensing |
| `nonprehensile_upright` (fallen peg) | `rua_upright` | **4/5 (80%)** | All 4 passing seeds stood at `0.00°` tilt; seed 100 fell |
| `nonprehensile_tool` (yellow L-hook pull) | `rua_tool_pull` | 0/5 (0%) | `step_budget` (3) / `shaft_path_obstructed` (2) |

### ManiSkill 3.0 GPU (30 episodes)

| Task | Method | Horizon | Native success | Dominant failure on missed seeds |
| --- | --- | ---: | ---: | --- |
| `PullCube-v1` | `rua_pull` | 50 ticks | **4/5 (80%)** | `object_not_found` (1) |
| `PushCube-v1` | `rua_push` | 50 ticks | **3/5 (60%)** | `object_not_found` (2) |
| `PokeCube-v1` (virtual tool-tip frame) | `rua_tool_poke` | 50 ticks | **2/5 (40%)** | `grasp_stalled` / `time limit` / `shaft_path_obstructed` |
| `PullCubeTool-v1` | `rua_tool_pull` | 100 ticks | 0/5 (0%) | `hook_too_shallow` (3) / `shaft_path_obstructed` (2) |
| `LiftPegUpright-v1` | `rua_upright` | 50 ticks | 0/5 (0%) | `upright_unconfirmed` (small residual tilt vs strict native threshold) |
| `PushT-v1` | `rua_stick_push` | 100 ticks | 0/5 (0%) | `step_budget` (4) / `native time limit` (1) |

## G8 Chained 4-stage workshop agent

[Runner](../benchmarks/gauntlet8_workshop_agent.py) · 500 Hz MuJoCo `workshop` · Panda · RealSense D435 depth noise · `compile_retries=1` · `seeds 100–104` (15 episodes across 3 providers, zero execution errors).

Every episode must chain four physical stages in one bounded DSL program: **(S1)** pull drawer open `>= 140 mm`, **(S2)** sense & extract the exposed red peg `>= 45 mm` above the tray, **(S3)** spiral-mate the peg into the 1.5 mm dark socket (`>= 20 mm` depth, `<= 10 mm` radial error, `<= 15°` tilt), and **(S4)** close the drawer back to `<= 50 mm` and hold stable for 2.0 s.

| Provider & Model | Semantic Comp. | S1 Open | S2 Extract | S3 Mate | S4 Close | Full 4/4 Physical | Repairs / Errors | Mean Ready |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle Mock** (6-call reference) | 5/5 (100%) | **5/5 (100%)** | **5/5 (100%)** | **5/5 (100%)** | 2/5 (40%) | **2/5 (40%)** | 0 / 0 | 0.00 s |
| **Codex CLI `gpt-6.2-sol` (low)** | **5/5 (100%)** | **5/5 (100%)** | **4/5 (80%)** | **3/5 (60%)** | 2/5 (40%) | **2/5 (40%)** | **0 / 0** | **13.09 s** |
| **DSH `deepseek-flash`** | 1/5 (20%) | **5/5 (100%)** | **4/5 (80%)** | 1/5 (20%) | 2/5 (40%) | **1/5 (20%)** | **0 / 0** | 23.97 s |

- On the Oracle Mock reference, **5/5 (100%)** episodes opened the drawer, extracted the peg, and seated it into the 1.5 mm socket to **44.0 mm** full depth with **`0.2–1.1 mm`** radial error and **`0.0°`** tilt; the 3 non-full episodes (`100, 103, 104`) all stopped solely at Stage 4 inward drawer closing (`unreachable_pose`).
- Live **Codex CLI `gpt-6.2-sol`** generated the exact 6-call cross-mode program on **5/5 (100%)** seeds with zero compile repairs and matched the oracle's **2/5 (40%)** end-to-end physical pass rate (`seeds 101 & 102`: `44.0 mm` depth, `1.0–1.2 mm` radial error, `0 mm` closed drawer).
- Live **DSH `deepseek-flash`** achieved **0 `ProgramError`** and **1/5 (20%)** full 4-stage physical completion (`seed 102`: `44.0 mm` depth, `1.4 mm` radial error, `1 mm` closed drawer); on 4 seeds it inserted an extra `sense()` call (`7–8` steps instead of `6`), which fails the strict 6-step composition check while remaining physically executable.

## Limitations and failure analysis

**Upstream MJCF assets and integration.** Five of the ten G1 models had zero successes in every condition. The nominal traces below identify the failure stage. They leave the respective contributions of upstream assets, gripper integration, workspace selection and controller behaviour unresolved. Model-specific tuning would need a new split.

| Model | Observed on the two nominal trials |
| --- | --- |
| UR5e | No safe approach path on either seed |
| Kinova3 | No safe idle path once and a slip during lift once |
| IIWA | Two lifts, no successful placement, both ended without a safe idle path |
| `agilex_piper` | Zero reported opening at reset, one infeasible placement and one exhausted step budget |
| `unitree_z1` | Zero reported opening at reset, one infeasible placement and one unresolved object query |

**Clutter and object geometry.** The three Full failures in MuJoCo were a blocked carry path at the divider (101), no feasible inverse-kinematics solution for shelf placement (102) and a bin placement that failed stability after command completion (103).

| YCB model | Failed seeds | Observed outcome for RUA Full |
| --- | --- | --- |
| `031_spoon` | 108 | Empty grasp at closing, then time limit |
| `024_bowl` | 111, 114, 117 | Slipped during lift on all three draws, then time limit |
| `052_extra_large_clamp` | 113 | Time limit after a 0.099246 m lift |
| `021_bleach_cleanser` | 115 | No feasible placement inverse kinematics |

The bowl and `002_master_chef_can` each occur three times. The YCB result weights episodes, so 14/20 describes the sampled tasks. Repeated slips on the bowl motivate testing contact geometry on new shapes.

**Transfer to hardware.** G3 covers one robot, one tabletop and four scripted events. The G4 batches share seed labels but have different initial frame digests across batches. Their small samples do not establish an effort ranking. [P4](../ROADMAP.md) calls for physical measurements of sensor drift, timing, peak contact and release stability.

## Reproduce

The wheel contains the engine. Run the benchmark modules and [examples](../examples/quickstart_agent.py) from the repository root. The receipts record Python 3.12.3 and the following numerical and simulation packages. Use a GPU host with an OpenGL context for MuJoCo and a working ManiSkill GPU renderer. The ManiSkill runner disables CPU rendering fallback.

```sh
python3.12 -m venv .venv-bench
. .venv-bench/bin/activate
python -m pip install -e '.[mujoco,planning,maniskill,vision]' \
  'numpy==1.26.4' 'scipy==1.15.3' 'mujoco==3.16.0' \
  'mplib==0.1.1' 'mani_skill==3.0.1'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RUA_MJCF_DIR="$PWD/assets/mjcf"
export MS_ASSET_DIR="$PWD/assets/maniskill"
out="$(mktemp -d runs.XXXXXXXX)"
s2=100,101
s5=100,101,102,103,104
s10=100,101,102,103,104,105,106,107,108,109
s20="$s10,110,111,112,113,114,115,116,117,118,119"
```

### Assets

Set the two asset roots above to your installed locations. External robot descriptions, meshes and object models are required separately.

- Place each robot XML with its referenced meshes and gripper assets under `RUA_MJCF_DIR`. The [resolver](../benchmarks/baselines.py) accepts `Panda.xml` or `franka_emika_panda/panda.xml`, for example, and recognizes several Menagerie layouts. For Sawyer and Jaco supply `Sawyer.xml` and `Jaco.xml` or their recognized equivalents. Use an articulated hand and a 0.002 s model timestep for the 500 Hz protocol.
- For B, the runner discovers the Panda URDF and SRDF in the installed ManiSkill package. The MuJoCo receipt records `panda_v3.urdf`, `panda_v3.srdf` and `panda_link7`. Use `--urdf-path` and `--srdf-path` together to point at a matching pair. Keep NumPy 1.x with MPLib 0.1.1. Check `planner_calls[].backend` for `mplib`. A reported joint-RRT fallback is a different method.
- For ManiSkill install the YCB models under `$MS_ASSET_DIR/data/assets/mani_skill2_ycb/models`. The runner also accepts the corresponding `data` directory via `--assets-dir`.

### Run the eight schedules

Use the same shell for all blocks. A bare integer after `--seeds` is a **count from zero**. Comma-separated lists select actual seed IDs. A trailing comma makes `100,` a one-seed list. Each command creates a JSON receipt and a Markdown summary at a fresh destination.

```sh
python -m benchmarks.gauntlet1_embodiment \
  --robots Panda,XArm7,Sawyer,Jaco,i2rt_yam --seeds "$s5" \
  --output "$out/g1_5morph_holdout.json"

python -m benchmarks.gauntlet1_embodiment \
  --robots Panda,UR5e,IIWA,Kinova3,XArm7,Sawyer,Jaco,agilex_piper,i2rt_yam,unitree_z1 \
  --seeds "$s2" --output "$out/g1_10robots_holdout.json"

python -m benchmarks.gauntlet2_clutter --suite mujoco \
  --scenes tabletop,clutter,divider,shelf,bin --noise realsense_d435 \
  --max-steps 400 --seeds "$s5" --output "$out/g2_mj_holdout.json"

python -m benchmarks.gauntlet2_clutter --suite maniskill \
  --mani-tasks PickCube-v1 StackCube-v1 PickSingleYCB-v1 \
  --assets-dir "$MS_ASSET_DIR" --noise realsense_d435 \
  --seeds "$s10" --ycb-seeds "$s20" --output "$out/g2_ms_holdout.json"

python -m benchmarks.gauntlet3_recovery --open-loop \
  --disturbances nominal,midair_drop,lateral_knock,camera_bump,live_rewire \
  --seeds 200,201,202,203,204,205,206,207,208,209 \
  --output "$out/g3_holdout_200.json"

python -m benchmarks.gauntlet4_agent_dx --provider mock --open-loop \
  --seeds "$s5" --output "$out/g4_mock_holdout.json"
```

For the two live batches, configure `RUA_CODEX_COMMAND` with your authenticated stdio provider command and `RUA_MODEL` with a model available to you. Live requests use that provider. Only the Low Effort batch includes the open-loop comparison.

```sh
python -m benchmarks.gauntlet4_agent_dx --provider codex --effort low \
  --model "$RUA_MODEL" --seeds "$s2" --open-loop \
  --output "$out/g4_codex_low_holdout.json"

python -m benchmarks.gauntlet4_agent_dx --provider codex --effort high \
  --model "$RUA_MODEL" --seeds "$s2" \
  --output "$out/g4_codex_high_holdout.json"
```

### Run the v0.3.0 universal manipulation schedules (G5–G8)

```sh
python -m benchmarks.gauntlet5_articulated \
  --robots Panda,XArm7 --seeds "$s5" --output "$out/g5_holdout.json"

python -m benchmarks.gauntlet5_articulated \
  --robots i2rt_yam --scenes articulated_drawer,articulated_door \
  --seeds 100,101,102 --output "$out/g5_yam_zeroshot.json"

python -m benchmarks.gauntlet6_mating --suite mujoco \
  --robots Panda,XArm7 --seeds "$s5" --output "$out/g6_mj_holdout.json"

python -m benchmarks.gauntlet6_mating --suite maniskill \
  --seeds "$s5" --output "$out/g6_ms_holdout.json"

python -m benchmarks.gauntlet7_nonprehensile --suite mujoco \
  --seeds "$s5" --output "$out/g7_mj_holdout.json"

python -m benchmarks.gauntlet7_nonprehensile --suite maniskill \
  --seeds "$s5" --output "$out/g7_ms_holdout.json"

python -m benchmarks.gauntlet8_workshop_agent --provider mock \
  --seeds "$s5" --mjcf-path "$RUA_MJCF_DIR" --output "$out/g8_mock_holdout.json"

python -m benchmarks.render_showcase_v03 --demo all \
  --mjcf-dir "$RUA_MJCF_DIR" --output-dir "$out/showcase_v03"
```

### Run the `v1.0.0` frontier schedules (`G9–G11`), showcase & Studio export

```sh
python -m benchmarks.gauntlet9_bimanual \
  --robots Panda,XArm7 --seeds 300,301,302,303,304 \
  --output "$out/g9_bimanual_holdout.json"

python -m benchmarks.gauntlet10_agentic --provider mock \
  --mjcf-path "$RUA_MJCF_DIR/franka_emika_panda/panda.xml" \
  --seeds 300,301,302,303,304 --output "$out/g10_mock_holdout.json"

python -m benchmarks.gauntlet11_vfm_grounding --execute \
  --vfm-model openai/clip-vit-base-patch32 \
  --seeds 300,301,302 --output "$out/g11_vfm_holdout.json"

python -m benchmarks.render_showcase_v10 --demo all \
  --mjcf-dir "$RUA_MJCF_DIR" --output-dir "$out/showcase_v10"

rua studio "$out" --export "$out/rua_v10_studio.html"
```

### Render the showcase

[The renderer](../benchmarks/render_showcase.py) exports an MP4 at 20 fps, a PNG contact sheet and a JSON/Markdown receipt pair for each demo. The shelf view uses a dedicated presentation camera. The settling overlay reports retrospective episode peaks. The seed-100 recovery replay is separate from G3's 200–209 evaluation.

```sh
python -m pip install 'Pillow>=10.1' imageio imageio-ffmpeg
python -m benchmarks.render_showcase --demo all --seeds '100,' \
  --mjcf-dir "$RUA_MJCF_DIR" --output-dir "$out/showcase"
```

## Receipt ledger

The [auditor](../benchmarks/auditor.py) serializes the JSON `payload` as UTF-8, sorting keys, using compact separators, preserving Unicode and rejecting non-finite numbers. The stored SHA-256 covers those canonical bytes. The verifier compares that digest with the stored value. Files are created exclusively. Use a fresh output directory for each run.

```sh
for receipt in "$out"/g*.json; do
  python -m benchmarks.auditor "$receipt" || exit 1
done
```

The ledger identifies the original sealed payloads. Recomputed digests matched all eight summaries. Low and Mock include 2 and 5 additional open-loop rows respectively. The payloads record runtime versions and episode data but omit a source commit and complete asset revisions. The [milestones](../ROADMAP.md) describe repository history. These commands reproduce the evaluation schedules. New timings, model outputs and MPLib sampling can change results and will change receipt digests.

### `v1.3.0` Sealed Holdout Receipts (`seeds 600–604` / `600–602`, 754 episodes, commit `cb0bf60`)

| Receipt stem | Episodes | SHA-256 of canonical payload |
| --- | ---: | ---: |
| `g1_embodiment_holdout` | 150 | `205d977e0deeaa9262cb20c1ea0b6250e05849e52bd749b66189e4cb8e38809b` |
| `g2_mujoco_holdout` | 100 | `63bd388bc80ffab3e68f6d7af886ca4541383322b843c688c600163d04a405c2` |
| `g2_maniskill_holdout` | 40 | `2a8c6da72a22472a26ab5f9d82fdba9f9ef470a2bf2d0001406318d770e6be06` |
| `g3_recovery_holdout` | 40 | `6276590b523b8c6545ab28afe09e0e7100e973c320fb9b4fc91498a55fa8ad92` |
| `g4_mock_holdout` | 15 | `7769fa0b702d7c52e1405f18aaee2c8ead1278412b35db9386f2687fc3de687f` |
| `g4_codex_holdout` | 9 | `758f37a7b735c4ee8bde38e7102b6becb576d735337d5567fb98f4e95e91fcd4` |
| `g4_dsh_holdout` | 9 | `fae60e257d0dde8744ed5bde5cb547c212523d4e641ed27d254ecf05981cf2fa` |
| `g5_articulated_holdout` | 90 | `d7b7509751d8b6e28b953e4e6fd24df60c9c9c0b8a8e256b7405e2afa92bbcbd` |
| `g6_mujoco_holdout` | 20 | `e900e80a939b6e4be014a667eea399e8b0c73c2cc53b68249f53da2418aebf93` |
| `g6_maniskill_holdout` | 20 | `6993c567964b912b2aeb1c6b7884b43913b2eb091957e314d631122166c79913` |
| `g7_mujoco_holdout` | 20 | `51c33aa83b09d2525e9d9ba0d730c5edc62ebf509dd2988903b514523e3a6a51` |
| `g7_maniskill_holdout` | 30 | `2b62710c0dd46574074235e0a7bee7efa4e2bc2f7dc775d919aa905fb08820c6` |
| `g8_mock_holdout` | 5 | `d49073907aa9d56919fa0d1c226b7bd5208760ded252459240e54a4a50202f45` |
| `g8_codex_holdout` | 3 | `0c218291448b95aaf9f8bd8ea21ddf3570faa1ef50c584513161842ce233d326` |
| `g8_dsh_holdout` | 3 | `d140ccfbd0bd742cb69c1dfa84e48b7353c0109f359e6e1d00afb0912113388b` |
| `g9_bimanual_holdout` | 60 | `fdb4182acc281a60fea7fed59749557ac86e62bf78a848341da08b685004fd93` |
| `g10_mock_holdout` | 20 | `45f69eadce469c9d345f42eabc3377a24f0c619ae935db6ee27816fa324d6130` |
| `g10_codex_holdout` | 12 | `6701d9efcb7cebc3a4e46135248908ed3b13bc399bbe57bbc47bcc4b5c1ff003` |
| `g10_dsh_holdout` | 12 | `503f024cab4869b9501a79deafb81ada3273225f168f991a69a78f64bf1e5320` |
| `g11_vfm_holdout` | 96 | `77f676a1257c44f0dba89984ea485136a217b790b82f6c54e215ec15509e7555` |

### `v1.2.0` Sealed Holdout Receipts (`seeds 500–504` / `500–502`, 754 episodes, commit `4435af6`)

| Receipt stem | Episodes | SHA-256 of canonical payload |
| --- | ---: | ---: |
| `g1_embodiment_holdout` | 150 | `ff0fa156de83adbee1e639b464e19793470aa62a8413ce58d3ae93eb7c9fb91c` |
| `g2_mujoco_holdout` | 100 | `735ddf36f671f0c61349d1b6ca5f1f7b04a1e6498449b8bb460c00800cb0a2a5` |
| `g2_maniskill_holdout` | 40 | `412768cfcb4fb973adb4c910e82b6aef3c75073191c4f782d5ea8c92310462e2` |
| `g3_recovery_holdout` | 40 | `b701c9311679b35c26e406536bc261f9b46a1303c6dae210aaf18ba38697b43c` |
| `g4_mock_holdout` | 15 | `e16e9c0d88f3c122b67c089d74b3fb82eb4d5590fda375584f2950c423dea25e` |
| `g4_codex_holdout` | 9 | `76c812969011402174104f8e5a8fb8eec650dcea85dfa36848960784ccd8510a` |
| `g4_dsh_holdout` | 9 | `0ea249b65222f1bd1b0a9bd3db8d32e26bb57bfdc27b3498d1889c5d03256234` |
| `g5_articulated_holdout` | 90 | `66297c3d5c92e12a3324f5ca471095493e8588b20b87e752dc9031822d64356e` |
| `g6_mujoco_holdout` | 20 | `acd07b2aec05540794328f5538f9258769c35d709cc532bc6ec87351f7d6f215` |
| `g6_maniskill_holdout` | 20 | `67fb0e891be6a611cb24154f7653b701cb13270acfba70ace2716026a825d86d` |
| `g7_mujoco_holdout` | 20 | `5c914860cee8eb969532a61996a21492f262f7e48f01bd44ffad11b39e2d283e` |
| `g7_maniskill_holdout` | 30 | `d0238112dd2b8f4c9d1e373589aef9647de14f3b6ce6f9688f7b310f4e0d25dd` |
| `g8_mock_holdout` | 5 | `f331571f521ab91969e8a9fd54c5fe6f05cbc542b9042f9eb19637e97c9cac8f` |
| `g8_codex_holdout` | 3 | `dcbd35bc488a1f3eecccc96386a87b9069b5732a6a26dabc8a5118f75165add6` |
| `g8_dsh_holdout` | 3 | `d9003f32ad9bdd5121ec687a470302037e614c7c41b9e1121521266b54f4b178` |
| `g9_bimanual_holdout` | 60 | `a5f4e38165d105f24cb33196d807bced87d77ec4a96f5ad3e6d5c9bf81e07820` |
| `g10_mock_holdout` | 20 | `d7ae02ac13899f3ffb0be72e53460dc5f6710b93aa314c9f200d42e2401ddbc7` |
| `g10_codex_holdout` | 12 | `d3bb1622607966f17a16d524201610e212a7f0a95402a208021556a44e547e0e` |
| `g10_dsh_holdout` | 12 | `8974f044b1384563a25d2b6b4781c841f25a90670f86737b15e67b2fb5877135` |
| `g11_vfm_holdout` | 96 | `4e117ef3a0a8f5c57e024854ec6b3ac55d93d9aee17b9aee619597455f98bb66` |

### `v1.1.0` Sealed Holdout Receipts (`seeds 400–404` / `400–402`, 754 episodes)

| Receipt stem | Episodes | SHA-256 of canonical payload |
| --- | ---: | ---: |
| `g1_embodiment_holdout` | 150 | `67053cb47c8c2ca726c7137d47e75e867c9cdf00c54fd096f12d5b20f2f3db84` |
| `g2_mujoco_holdout` | 100 | `009ac404ea240a8b360dba17dfc9d1a73d3cef9a04bcfcfd12c64a6606d83d6c` |
| `g2_maniskill_holdout` | 40 | `12082c3447a1511f42cba7a8adeb49fd65cfe6732cb3399569dd1ef1a8d61ebd` |
| `g3_recovery_holdout` | 40 | `3b59e7c411ee8f834fa051b67f9c985f092a1432a0f94f1620f594c72680e50e` |
| `g4_mock_holdout` | 15 | `e530dc0636d925c5daa1035eed3f30354b97a4d0ed8de03a2f08c56e1caff5bc` |
| `g4_codex_holdout` | 9 | `8a26d573422d2ef30d5935fe6749f4fcbb24ff3e38137fe7f66763e46b81bd7b` |
| `g4_dsh_holdout` | 9 | `7ec78b7498af242eb39ee0a59bd79241f149aa8112e41a7a6abe356596946a21` |
| `g5_articulated_holdout` | 90 | `247b48381d5ed1f48fa8c09f9a975d3570b7036e693ac45a853883e6e52c5f32` |
| `g6_mujoco_holdout` | 20 | `d83d9b11272053e36e7de671e99fe813c2f911e97c884e94788b335317177c11` |
| `g6_maniskill_holdout` | 20 | `be0ef1df7e20a38ef155a1a6b3c5013a08cf55a77b26e59f81b4e50a2f7feec6` |
| `g7_mujoco_holdout` | 20 | `d1fe43ac1b6d51f73290ba2f89617bf15151513c16ff10e96c34af305a7a8037` |
| `g7_maniskill_holdout` | 30 | `58d8c8a63a4f24bf2f93565da0814d687484a25c81c19154342aba8204139fe0` |
| `g8_mock_holdout` | 5 | `d9807cab35b7eb49e9fa1c1d902a9a822ccba8fc1229f61fc999a5644bbfa2cb` |
| `g8_codex_holdout` | 3 | `a6d84388c1d43eb596854c40811c0450717bdfc4b3d871d48af9ca022d3b3d57` |
| `g8_dsh_holdout` | 3 | `ff28e39e991488b0a24f30b330cfb5a63be9f0c9b4f56948ed3af8a639331b12` |
| `g9_bimanual_holdout` | 60 | `e13056e75f9f934f309a003184f4421d96fcbaf42aaf36b0f10d40b711d7268f` |
| `g10_mock_holdout` | 20 | `cfe48ffad3055ba0dceb7a0a31f79880d0cc2a3dde9d983bac4a81128e6bc87a` |
| `g10_codex_holdout` | 12 | `18472b451038f70da4871478bc4f0a01a9f0d7bff24840237ba69249107c18fa` |
| `g10_dsh_holdout` | 12 | `90bc6660943f869825de35139e734d57334dae168b7a582f89edcee19fe9526a` |
| `g11_vfm_holdout` | 96 | `4f8f1ace7c0042963a86a0503e0dfcd87afc1d17a055554ae64203fc3a72177c` |

### `v1.0.0` Sealed Holdout Receipts (`seeds 300–304` / `300–302`)

| Receipt stem | Episodes | SHA-256 of canonical payload |
| --- | ---: | ---: |
| `g1_embodiment_holdout` | 150 | `f7ee02621177534ef7552e1bb19ef0c9fa2663b1eaf8805fe23197acf5740801` |
| `g2_mujoco_holdout` | 100 | `fd70f5684eb23e15bbb17fa822ecfdb72bb69893f7f533b29d8937593fd0f51d` |
| `g2_maniskill_holdout` | 40 | `cd024986684cbdc2df562bf5113f6f4c11f5d866f8641da30e35d0c7abb6efe9` |
| `g3_recovery_holdout` | 40 | `46d3504b0b31270541b6e9db41b909b2c24be9733a1df86028dd5d390ca08396` |
| `g4_mock_holdout` | 15 | `e9203f72249d3ec4ea0affa89379a677493beafb1c47ab6cf8bfd3b23f0082a4` |
| `g4_codex_holdout` | 9 | `951b7170cd9afa4b5f6bbb5af3dac41124cd5ca58c7bcff464c3c56a6e765cf6` |
| `g4_dsh_holdout` | 9 | `071d1acd1b96e8cee6f9a4b4f9e0b091dce92f934e5597164b7d6694eca56e1e` |
| `g5_articulated_holdout` | 90 | `540d888ca3f4dcf37388650dd160d01ecd920c1f759a0219789ecd40160234b4` |
| `g6_mujoco_holdout` | 20 | `cfdc002999658b7b04a9c3a49098522e221eb9073559a304aba80090f6390994` |
| `g6_maniskill_holdout` | 20 | `1ca846794ea8d741c902a86578ba144e2066fbbe0f38b4caec0ef8063518ea28` |
| `g7_mujoco_holdout` | 20 | `ccf51ddfc5b086d3fd2d56d4cc7314d53f6cff62d569fafccc787c2692a79384` |
| `g7_maniskill_holdout` | 30 | `a1217ade31e19f12346c09b83f25c8f199b0921a9e9b8a8cae312aef050bcfa1` |
| `g8_mock_holdout` | 5 | `1050f9a7be1805dd9e6aad316168720cfccbe9620edf8d87834d63f864282f5e` |
| `g8_codex_holdout` | 3 | `f10b280bc9eb4917866685a7caaa6013d8f0d8a343a565b271bb82cd48c0c31f` |
| `g8_dsh_holdout` | 3 | `d9eb12b023a75aa17007dd1f0018ffdb88f120e6e89b58ed06f660f27a5c3cb2` |
| `g9_bimanual_holdout` | 60 | `7b8855970a6aa0fc55e72466233efc5a308fd2b3df9a340b8299b5b9d6eba957` |
| `g10_mock_holdout` | 20 | `d0ab277d213d9ab5fe0779af12cd6218a2adeb1f2f0c0344d8ac045f32c7dd53` |
| `g10_codex_holdout` | 12 | `cb9fd0cf3633304479876ba6e21e8dd3b600775ffb354c0f91601ada3fc2d20f` |
| `g10_dsh_holdout` | 12 | `6e5d0b337a29255c9204ee021c9d8bda3caaecc8dd3335ef2f36c645ea808ef2` |
| `g11_vfm_holdout` | 96 | `d243a668f11507bd171f0590eaa1cf32ff8b21ba3337e2cfc5ad7586232d27b5` |

### `v0.2.0–v0.3.0` Historical Receipts (`seeds 100–119` / `200–209`)

| Receipt stem | Rows | SHA-256 of canonical payload |
| --- | ---: | ---: |
| `g1_5morph_holdout` | 125 | `8b8b80f0e7430e095e19b4ebb530c62941b768ceb07f5734fcb3d6ab3446fc29` |
| `g1_10robots_holdout` | 100 | `2c36480efcf78ee3e838470e538b96b5d0755e87adc351a22150ca7eb6634fd7` |
| `g2_mj_holdout` | 100 | `196cdfe5312398e89df2e146efa2e2dd4861773924e161353182c52855bd809a` |
| `g2_ms_holdout` | 160 | `e04cea80ee5e1e6cabd4ae45500a4d75915018aedbbdba0017b8c3ce22829a9f` |
| `g3_holdout_200` | 150 | `bb04eb745b9db3fd904539417473b80e5248b04b596946846c7ffe7c9a2a9f43` |
| `g4_codex_low_holdout` | 8 | `066347006f9ed99f5efb564bcf00337513eec6a2aa546b87b60b4b4c5e95a33e` |
| `g4_codex_high_holdout` | 6 | `7a875b06a960567872c22ee94d2e86f99620196023d36e1eaa7bc341b2d0ec7e` |
| `g4_mock_holdout` | 20 | `2349b0e0ef0a4a40091ecca498cce07714040b6f75ad29e65276c72c94fb59bd` |
| `g4_codex_62sol_high` | 6 | `d6faf5af2c0845c423c7b611a9b2ab5a671e1c4d8e4c171b5abe0d618dfe2181` |
| `g4_codex_62sol_low` | 6 | `57f7a668b52bb60a2c30712961e30cc9b659627c733a43ce0ef1084cf300207e` |
| `g4_deepseek_v4_1_flash` | 6 | `688976d0d9cc88d208f55a4a688a364342864d7951bbf59ea16b02b5824a3b9f` |
| `g4_qwen3_8_flash` | 6 | `a4d933bcfd1e34247d9536a00f8c423ecf15b4efa623265c371926d536af6b81` |
| `g4_qwen3_8_omni_flash` | 6 | `1eb4affb9d1d8a0d72e4c91a6501b373769592b69ab27975b1b6fe9d545542ff` |
| `g4_dsh_deepseek_flash` | 6 | `0bc683702bc145ab15f2cacbc7a508ffdc4d2bc874907cffcddce9f89a7bbc31` |
| `g4_deepseek_v4_1_flash_5seed` | 15 | `90cbeb8d0bc8557cf340469a6c8b43512f80ecc8da4dbdef7788b9fb61a9b4fb` |
| `g4_deepseek_v4_1_flash_5seed_repair` | 15 | `fb36a6f04ebcad4569f8ae8244a0eb870241ec4a5d528dcde65c18ca2840a7a1` |
| `g4_dsh_deepseek_flash_5seed_repair` | 15 | `3cb8737b0d7da93f073acf563ee45c5e0aefc7416480693ba34ef4ad5d1d9ba3` |
| `g5_holdout` | 60 | `41f2398b7f05e51494ee6084219fc73cdaf0bfc148bc7a671fb9199863ea4db2` |
| `g5_yam_zeroshot` | 12 | `7698a829e20f863c5120d72fdd341eba6f4d4db96875fdd3a9e4e369a6349d81` |
| `g6_mj_holdout` | 20 | `4d2bfb7da328fe3c426f06f7859dea1165e6f63dededc672c72755ba45fc2b52` |
| `g6_ms_holdout` | 20 | `5ddcf6524b84d4d7e9e2ea38b1a0408a57fd0d8c41354f4b29d700488ef55958` |
| `g7_mj_holdout` | 20 | `f9295f2dc1fbf9328ebec5c18f51a4d164d7b522c8c6158c8e8f3b728a124404` |
| `g7_ms_holdout` | 30 | `aaa57178c83d37d0335f79b4fb4f8ba66ca0f4be2a08db828812b1aff01c0d2f` |
| `g8_mock_holdout` | 5 | `689b0a89756a6164e25c0be9fc972b15a0ef6871820421ddbe4ff5353d5f14da` |
| `g8_codex_62sol_holdout` | 5 | `31db463d0328ba11ba45428647e80027fe9d2c8460b6f67ad07d1e0b445720e0` |
| `g8_dsh_deepseek_flash_holdout` | 5 | `90c19c2e061b920ec029423cdc4b2e834b1a4b596f43bb7c669bef6ae839fb9b` |
