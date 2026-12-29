[English](README.md) | 简体中文

# RUA · 跨物种物理交互引擎（`v2.0.0`）

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v2.0.0](https://img.shields.io/badge/Release-v2.0.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v2.0.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Zone%201%20AST%20Firewall-087f6c.svg)](docs/ARCHITECTURE.md)

**Code-as-S0-Atomic-Skills + 双层异步物理 Harness，面向 500 Hz 跨物种具身物理智能。** 一套纯 NumPy、零 `eval`/`exec`、零仿真特权的统一运行时，横跨 **5 大物理物种**——**24-DoF 灵巧手（`Shadow`/`Allegro`）**、**双臂高速动态杂技（空中抛接 + 无绑定倒立杆蛇形绕桩）**、**零 URDF 盲本体操作臂（`Franka Panda`）**、**SE(3) 暴风四旋翼无人机（`Skydio X2`）** 与 **12-DoF 力矩控四足机器人（`Unitree Go2`）**——完整兼容 **`v1.x` 全栈单双臂操作引擎（`M1–M5`）**，并内置 **离线零遗忘进化 `Forge`**、**统一 `Describe/Read/Write` 跨本体 RAP 协议**、**具身数据飞轮 `rua flywheel`** 与 **离线 HTML5 `rua studio`**。

- **前沿模型 9.3× 跃升与 8.9× 工厂经济学优势（`G12–G16`，`1,034` 留出回合，`67/67` SHA-256 验真）** — 在全新封存留出集（`seeds 800–804`）上，裸跑前沿 **`GPT-6.3 Astra` 从零写代码（Scratch-Coding）** 仅得 **`7.5%` 宏平均**（`G12/G13/G14/G16` 全 `0%`，耗时 `104.0 s`，`48–85 LOC`）。接入 RUA 的 **28 个紧凑（`840–1,680 B`）500 Hz S0 原子技能** 与异步双层 Harness 后，**`GPT-6.3 Astra` 飙升 +62.1 pp（`9.3×`）至 `69.6%`（仅 `1.0 LOC`，`p95 = 278 us`）**，拿下 **`Skydio X2` 暴风穿越 `100.0%`（`G15`）**、**动态抛接/立杆 `83.3%`（`G13`）**，并在 **`G16` `Unitree Go2`** 上成为 **全场唯一攻克冰面滑移+断腿叠加故障的控制器（`58.3%` vs 从零写代码 `0.0%`）**。更具颠覆性的是：廉价快速的 **`Qwen 3.8 Flash` + RUA v2.0（`66.7%` 宏平均、`3.7 s`、`2.7 LOC`、`Shadow Hand 100%`）** 全面碾压裸跑 **`GPT-6.3 Astra`（`8.9×` 成功率、`28×` 更低延迟）**，并在 `10 s` 真机速率冷启动暴风飞行中实现 **空中 `2.7 s` 热接入并成功着陆（`50%` vs Astra 超时 `0%`）**。
- **在线 500 Hz 离线进化 `Offline Forge`（`N_forgotten == 0`）根治盲改退化** — 在接触敏感的零 URDF 盲本体任务（`G14`）上，未经门控的零样本 Tier 2 微补丁曾令 `GPT-6.3 Astra` 从 `50.0%` 跌至 `12.5%`。将真实 **`GPT-6.3 Astra`** 接入 **`rua.harness.Forge`**（仅消耗 `530` 输出 token，仅看 dev 种子 `0–1`）后，Forge **当场拦截 `4` 个退化补丁（避免 `10` 例遗忘）**、晋升 `3` 个零遗忘补丁至内容寻址 `SkillCache`（`LibraryRef v4`），将未触碰留出集（`seeds 800–804`，`40` 回合）拉升至 **`30.0%`（较无门控 Tier 2 +17.5 pp；其中 `turn_valve` 从 `25.0% -> 45.0%` 且留出零遗忘）**，同时保护 `Qwen 3.8 Flash`（`0/8` AST 合法）零损伤。
- **Harness 生命周期分层（`渐进式技能移除消融`）与具身数据飞轮** — 从 `SkillRegistry` 中真实删除中层领域技能（`G15` 删除 `wind_observer_ff`、`G16` 删除 `body_balance_posture`），实证揭示：底层 500 Hz 运动学/故障核是长期基建（缺失则前沿模型全部 `0%`），而中层任务启发式已可由大模型通过 Tier 2 AST 微补丁自主补偿（`G15` 暴风门 `33–67%`、`G16` 锁腿 `67%`）。所有验真收据可通过 **`rua flywheel`** 一键导出 **`663` 条掩码 SFT/RL 轨迹与严格配对 DPO 偏好对**（`rua_v20_flywheel.jsonl`），且旧版 `G9` 双臂零退化验证 **`9/9 = 100%`**。

[五分钟上手](#五分钟上手) · [v2.0.0 五物种留出集结果](#v200-五物种封存留出集结果g12g16) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 67 份 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

## 五物种 500 Hz 真物理回放（`v2.0.0`）

所有视频均在 Menagerie 真物理模型上运行 500 Hz MuJoCo 3.16 仿真与零特权噪声传感器（仅使用开发种子，绝不触碰 `800–804` 留出种子）。完整 H.264 MP4 视频、离线可交互 **`rua_v20_studio.html`**（`67/67` SHA-256 验真、`0` 外链）及 **`rua_v20_flywheel.jsonl`** 数据集（`579` 条 SFT/RL + `84` 对 DPO）已随 [`v2.0.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v2.0.0) 发布。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/rua_v20_quad_nuclear.png" alt="四物种 2x2 核弹级展示：Shadow Hand 双断指旋转、双臂空中抛接与无绑定立杆蛇形绕桩、零 URDF 盲本体双故障拧阀、Skydio X2 暴风穿越三维门框" width="100%"><br>
      <strong>G12–G15 · 四物种 500 Hz 联展合集。</strong> 顺时针：<strong>24-DoF Shadow Hand</strong> 遭遇两根肌腱断裂（<code>40 ms</code> 因果检出、0 掉落）；<strong>双臂空中抛接</strong>（<code>&gt;=150 ms</code> 真零接触滞空）与 <strong>无绑定倒立杆蛇形绕桩</strong>（0 焊接）；<strong>Skydio X2</strong> 抗 <code>4.1 m/s²</code> 暴风穿越三连门（Astra <code>100%</code>）；<strong>零 URDF 盲 Panda</strong> 自主探针辨识雅可比并在锁夹爪+锁关节双故障下拧阀。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/g16_go2_limp_v20.png" alt="Unitree Go2 四足机器人行走中左后腿电机 0 Nm 断电分屏对比：左侧 Static S0 倾斜卡死于 0.33 m，右侧 RUA v2.0 切换三足跛行步态越过 1.34 m 终点线" width="100%"><br>
      <strong>G16 · 第五物种：12-DoF <code>Unitree Go2</code> <code>0 Nm</code> 断腿存活分屏对比。</strong> 行走中左后腿 <code>RL</code> 电机瞬时断电：<strong>左侧（<code>Static S0</code>）</strong> 倾斜 <code>25.5°</code> 瘫痪于 <code>0.33 m</code>；<strong>右侧（<code>RUA v2.0</code>）</strong> 因果检出断腿，即时切换三足三角支撑跛行步态，<code>6.98 s</code> 稳健冲过绿线终点（<code>1.34 m</code>，终态倾角仅 <code>2.9°</code>，<code>0</code> 摔倒）。
    </td>
  </tr>
</table>

<details>
<summary>展开查看 G12–G15 高清分项关键帧与 <code>v1.3.0</code> 通用操作回放</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/g12_shadow_severed_v20.png" alt="G12 24-DoF Shadow Hand 双断指在手旋转" width="100%"><br>
      <strong>G12 · 24-DoF Shadow Hand（双断指）。</strong> <code>Qwen 3.8 Flash</code> 达成 <strong>100.0% (16/16)</strong>，<code>GPT-6.2/6 Sol</code> <strong>87.5%</strong> vs <code>Static S0 10.0%</code>。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/g13_dynamic_acrobatics_v20.png" alt="G13 双臂空中抛接与无绑定立杆蛇形绕桩" width="100%"><br>
      <strong>G13 · 双臂抛接与无绑定立杆绕桩。</strong> <code>GPT-6.3 Astra RUA v2.0</code> 达 <strong>83.3% (5/6)</strong>，三款从零写代码模型全部 <strong>0.0%</strong>。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/g14_blind_stacked_fault_v20.png" alt="G14 零 URDF 盲本体双故障操作" width="100%"><br>
      <strong>G14 · 零 URDF 盲本体 + 叠加双故障。</strong> <code>Astra T1</code> 与 <code>Sol 6.2 v2.0</code> 均达 <strong>50.0%</strong>（5× Static S0）；真实 <code>Offline Forge</code> 将无门控 Tier 2 从 <code>12.5%</code> 恢复至 <code>30.0%</code>（<code>turn_valve 45.0%</code>，留出零遗忘）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/g15_skydio_storm_v20.png" alt="G15 Skydio X2 暴风穿越三维门框" width="100%"><br>
      <strong>G15 · Skydio X2 500 Hz 暴风飞行。</strong> <code>GPT-6.3 Astra</code> <strong>100.0% (12/12)</strong>，<code>Qwen 3.8 Flash</code> <strong>91.7%</strong>（冷启动真机速率下 <code>2.7 s</code> 空中接入并达 <strong>50%</strong>）。
    </td>
  </tr>
</table>

</details>

## `v2.0.0` 五物种封存留出集结果（`G12–G16`）

全部 `v2.0.0` 指标来自冻结代码（`cd4d862` / `a34a810` / `6bc54fc`）在**全新未触碰留出种子（`800–804` / `800–802`，`67/67` SHA-256 验真收据、共 `1,034` 回合）**上的独立评测，均须同时通过外部 500 Hz 物理审计与实时性红线（`step_us_p95 < 2,000 us`、超期率 `< 5%`）。完整分条件数据、`v1.3.0`（`G1–G11`，`754` 回合）历史归档与全部 67 份 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### 1. 五物种 × 五模型 × 三范式总表与工厂经济学（`G12–G16`）

| 模型 / 范式 | G12 灵巧手 (Shadow/Allegro) | G13 动态杂技 (抛接/立杆) | G14 零URDF盲本体 | G15 暴风无人机 (Skydio X2) | G16 四足断腿 (Unitree Go2) | **五物种宏均** | 平均就绪 | 平均 ΔLOC | 平均输出Tok | `p95` 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Static S0**（0 LLM） | 10.0% | 30.0% | 10.0% | 50.0% | 30.0% | **26.0%** | 0.0 s | 0.0 | 0 | 209 us |
| **GPT-6.3 Astra** · 从零写代码 | 0.0% | 0.0% | 0.0% | 37.5% | 0.0% | **7.5%** | 104.0 s | 48.1 | 451 | 53 us |
| **Qwen 3.8 Flash** · 从零写代码 | 62.5% | 0.0% | 0.0% | 0.0% | 0.0% | **12.5%** | 30.6 s | 114.4 | 3,033 | 58 us |
| **GPT-6.2 Sol** · 从零写代码 | — | 0.0% | — | 75.0% | 0.0% | **25.0%** | 61.3 s | 98.8 | 1,116 | 111 us |
| **GPT-6.3 Astra · RUA Tier 1** | 81.2% | 75.0% | **50.0%** | **100.0%** | 41.7% | **69.6%** | 20.5 s | **1.0** | **103** | 278 us |
| **Qwen 3.8 Flash · RUA Tier 1** | **100.0%** | 50.0% | 37.5% | 75.0% | 41.7% | **60.8%** | **3.7 s** | **0.9** | 260 | 281 us |
| **Qwen 3.8 Flash · RUA v2.0** | **100.0%** | 66.7% | 25.0% | **91.7%** | 50.0% | **66.7%** | **3.7 s** | **2.7** | 803 | 270 us |
| **GPT-6.3 Astra · RUA v2.0**（无门控T2） | 68.8% | **83.3%** | 12.5%\* | **100.0%** | **58.3%** | **64.6%** | 20.4 s | 7.2 | 177 | 313 us |
| **GPT-6.2 Sol · RUA v2.0** | **87.5%** | 50.0% | **50.0%** | 75.0% | 33.3% | **59.2%** | 14.0 s | 5.1 | 202 | 300 us |
| **GPT-6 Sol · RUA v2.0**（`G12–G15`） | **87.5%** | 50.0% | 43.8% | 83.3% | — | **66.1%** | 15.9 s | 4.5 | 135 | 275 us |
| **Qwen 3.8 Omni · RUA v2.0**（`G12–G15`） | 81.2% | 66.7% | 18.8% | 83.3% | — | **62.5%** | 5.3 s | 7.9 | 898 | 228 us |
| **RUA v2.0 Mock**（参考上界） | 77.5% | 90.0% | 42.5% | 100.0% | 60.0% | **74.0%** | 0.0 s | 3.7 | 0 | 308 us |

*\*无门控零样本 Tier 2 在敏感盲接触任务 `G14` 上出现退化（`50.0% -> 12.5%`），直接印证下方 `Offline Forge (N_forgotten == 0)` 的必要性。*

### 2. 在线 `Offline Forge`（`N_forgotten == 0`）与 `渐进式技能移除` 消融实证

| 专项验证 | 测试模型 | 未触碰封存留出集实测结论（`seeds 800–804` / `800–802`） |
| --- | --- | --- |
| **Offline Forge（`G14`，40 回合）** | **真实 `GPT-6.3 Astra`** | 评估 `8` 个候选（仅 `530` 输出 token），**拦截 `4` 个退化补丁（避免 `10` 例遗忘）**，晋升 `3` 个（`LibraryRef v4`，`ref=524344db2e2f1e90`）→ 留出集由 **`12.5%`（无门控 T2）/ `22.5%`（基线）升至 `30.0%`**，**`turn_valve` `25.0% → 45.0%`（`+20.0 pp`，留出零遗忘）** |
| **Offline Forge（`G14`，40 回合）** | **参考 Mock / `Qwen 3.8 Flash`** | Mock 拦截 `2` 个退化（`4` 例）、晋升 `2` 个 → **`22.5% → 42.5%`（`turn_valve 25% → 65%`，零遗忘）**；`Qwen 3.8 Flash`（`0/8` AST 合法）安全停留在 `v1`（**零破坏、零遗忘**） |
| **技能移除消融（`G15` 暴风门）** | `Astra 6.3` / `Sol 6.2` / `Qwen 3.8 Flash` | **L0（完整 S0）**：`100%` / `75%` / `91.7%` → **L1（删除 `wind_observer_ff`）**：**`33%` / `67%` / `33%`**（Qwen 现写 26 行 AST 补丁过门！）→ **L2（从零写代码）**：`37.5%` / `75%` / **`0%`** |
| **技能移除消融（`G16` 锁腿）** | `Astra 6.3` / `Sol 6.2` / `Qwen 3.8 Flash` | **L0（完整 S0）**：`67%` / `67%` / `67%` → **L1（删除 `body_balance_posture`）**：**`67%` / `67%` / `67%`** → **L2（从零写代码）**：**`0%` / `0%` / `0%`** |
| **1× 真机速率冷启动（0 暂停）** | `Qwen 3.8 Flash` vs `GPT-6.3 Astra` | `G15` 暴风（`10 s` 航程）：**`Qwen 3.8 Flash` 达 `50.0%`（`2.7 s` 空中 100% 热接入）** vs `GPT-6.3 Astra` `0.0%`（`~20 s` 思考超时） |
| **旧版零退化回归（`G9`）** | `Dual-Panda`（`seeds 0–2`） | **`9/9 (100%)`**（交接 `3/3`、共抬 `3/3 @ 0.00°`、扶正插孔 `3/3`）vs 单臂 `0/9`（**`N_forgotten == 0`**） |

## 五分钟上手

### 1. 检视 28 项 S0 原子技能、构型诊断、数据飞轮与离线 Studio（纯 NumPy 核心）

```sh
pip install -e .
rua skills                                     # 列出横跨 5 大物种的 28 项 500 Hz S0 原子技能
rua inspect path/to/robot.urdf                 # 单/双臂构型与夹爪一键诊断
rua studio path/to/receipts/ --export report.html
rua flywheel path/to/receipts/ --out flywheel.jsonl   # 导出掩码 SFT/RL 轨迹与配对 DPO 偏好数据
```

### 2. 运行 500 Hz 双层异步物理 Harness（`Tier 1 编排 + Tier 2 AST 微补丁`）

```python
from rua.hal.rap import BUILTIN_SPECIES_DESCRIPTORS
from rua.harness import Dispatcher
from rua.providers import OpenAICompatibleProvider  # 亦支持 CodexCLIProvider / MockProvider
from rua.skills import Observation, default_skill_registry

registry = default_skill_registry()  # 5 大物理物种共 28 项纯 NumPy 500 Hz S0 技能
caps = BUILTIN_SPECIES_DESCRIPTORS["unitree_go2"].to_capabilities()
fallback_graph = registry.bind(
    ["pipe", ["call", "estimate_base_attitude", {}], ["call", "trot_gait_phase", {}], ["call", "quadruped_leg_ik", {}]],
    caps,
)

# 非阻塞后台 LLM 调度器（三轴因果围栏 + 无 eval/exec 纯 AST 微补丁沙箱）：
dispatcher = Dispatcher(registry, provider=OpenAICompatibleProvider(), max_retries=1)
dispatcher.request_tier1("Survive mid-episode leg lock or motor sever on Unitree Go2", caps)
# 在 500 Hz 控制循环内（永不阻塞物理步进）：
#   active_graph = dispatcher.commit(active_graph, tick)
#   action = active_graph.step(Observation(tick=tick, time_ns=t_ns, values=sensor_dict))
```

### 3. 通用单双臂操作引擎（`M1–M5`，`v1.3.0`）与真机接入

```sh
pip install -e '.[mujoco]'          # 若需启用 CLIP/SigLIP 开放词汇定位，安装 '.[mujoco,vfm]'
python examples/quickstart_mujoco.py
```

真机接口（`LeRobotHAL`、`ROS2HAL`、`SafetyWatchdog`）与跨物种 `RobotAccessProtocol`（`Describe / Read / Write`，每物种仅 `65–95 LOC` 适配层）详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 架构一览

```mermaid
flowchart LR
    R["统一跨物种 RAP 协议<br/>(Describe / Read / Write · 5 物种)"] --> S0["500 Hz BoundGraph<br/>(28 项纯 NumPy S0 原子技能)"]
    S0 --> PS["Tier-2 AST 微补丁槽<br/>(<=40 LOC · 零 eval/exec · 双重限幅)"]
    D["后台异步 Dispatcher<br/>(三轴因果上下文围栏)"] -->|Tier 1 编排 + Tier 2 微补丁| S0
    F["离线 Forge & SkillCache<br/>(严格 N_forgotten == 0)"] --> D
    PS --> A["规范 SHA-256 账本<br/>-> rua studio + rua flywheel (SFT/DPO)"]
```

- **严格 Zone-1 AST 权限防火墙** — 全部 89 个 `rua/` 模块通过 [`tests/unit/test_hygiene.py`](tests/unit/test_hygiene.py) 静态检查：Zone 1（`rua/skills/`、`rua/harness/`、`rua/hal/rap.py`、`rua/studio.py`）仅依赖 Python 标准库与 NumPy，**零 `eval`/`exec`**、**零仿真器导入**、**零故障真值泄露**。
- **双时钟 + 三轴因果围栏** — 500 Hz 确定性控制环（`p95 = 209–412 us`）在 LLM 思考期间永不中断；后台方案仅在 `library_ref_id`、`capability_version`、`phase_fence` 与 `human_takeover` 全部匹配时于节拍边界原子切换。

[系统架构](docs/ARCHITECTURE.md) · [完整评测与 67 份 SHA-256 账本](docs/BENCHMARKS.md) · [版本路线图](ROADMAP.md) · [Apache-2.0 许可证](LICENSE)
