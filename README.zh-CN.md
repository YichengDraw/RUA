[English](README.md) | 简体中文

# RUA · 通用单臂机器人操作引擎

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**面向任意单臂机器人的即插即用、免标定通用操作引擎——全面突破抓取放置局限。** 只需传入 URDF/MJCF 模型、真实噪声 RGB-D 图像与关节编码器（零仿真特权），即可统一执行 **6-DoF 抓取放置（M1）**、**在线螺旋轴辨识关节操作（M2）**、**窄间隙柔顺装配插拔（M3）** 与 **非抓持推扶与工具末端组合（M4）**，或交由任意 LLM 智能体在 500 Hz 物理运行中跨模式编排与自修复。

- **M1 · 免标定抓放与 500 Hz 实时恢复（G1–G3）** — 在线接线与无标记相机标定将扰动恢复率从 `0%` 拉升至 **92% / 80%**；3D ESDF 规划在 MuJoCo 达 **88.0%**（比 MPLib 快 **23.7×**，接触力比垂直抓低 **3.9×**）、ManiSkill 3.0 达 **85.0%**；4 类扰动 **40/40 (100%)** 在 **50–200 ms** 检出恢复（`0` 误报）。
- **M2 · 在线螺旋轴辨识关节操作（G5）** — 无需关节先验，通过探索与在线辨识实现 **30/30 (100%)** 关节类型识别（门/阀轴线误差仅 **`0.02°–0.06°`**），跨 Panda 与 XArm7 达 **28/30 (93.3%)**（XArm7 **15/15 = 100%**；铰链门 **8/10 = 80%** vs 盲拉 **1/10 = 10%**，**+70 pp**）。
- **M3 · 窄间隙柔顺装配插拔（G6）** — 触碰保护 + 阿基米德螺旋搜索 + 柔顺侧向卸载 + 卡滞回退，在 D435 噪声下完成 1.5 mm 间隙插轴达 **7/10 (70.0%)** vs 开环直插 **1/10 (10.0%)**（**+60 pp**）；XArm7 达 **5/5 (100%)**（插深 `45.0 mm`、径向误差 `0.8 mm`、`0.0°` 倾角，开环 `0/5`）。
- **M4 · 非抓持操作与跨模式长程智能体（G7–G8）** — 闭环推扶 15 cm 不可抓滑块达 **5/5 (100%)** vs 开环 **0/5**；扶正倒地长棒达 **4/5 (80%，`0.00°` 倾角)**；ManiSkill 3.0 达 `PullCube 80% / PushCube 60% / PokeCube 40%`；在线 **Codex `gpt-6.2-sol`** 一次编排 4 阶段跨模式工坊任务 **5/5 (100%)**（`0` 报错），端到端物理完成率追平标准答案程序（**2/5 = 40%**，前三阶段最高 **5/5**）。

[五分钟上手](#五分钟上手) · [留出集结果](#留出集结果) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

## 真物理回放（`v0.3.0`）

所有画面均采自 500 Hz MuJoCo 实时仿真与 D435 噪声深度图，并全部通过独立静置物理审计（完整 20 fps MP4 视频已上传至 [`v0.3.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v0.3.0)）。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/articulated_screw.png" alt="在线螺旋轴辨识依次打开抽屉、铰链门与旋转阀门" width="100%"><br>
      <strong>M2 · 在线螺旋轴关节操作。</strong> Panda 拉开抽屉（<code>177 mm</code>）与铰链门（<code>68.5°</code>，轴误差 <code>0.08°</code>），XArm7 旋转阀门（<code>103.1°</code>，轴误差 <code>0.03°</code>）——3/3 全通过。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/tight_mating.png" alt="Panda 与 XArm7 在 1.5 mm 间隙下完成螺旋搜索装配" width="100%"><br>
      <strong>M3 · 1.5 mm 窄间隙柔顺插拔。</strong> D435 噪声下经触碰探测与阿基米德螺旋搜索，Panda 与 XArm7 均完整插深至 <code>45 mm</code>、倾角 <code>0.0°</code>（2/2 全通过）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/nonprehensile_modes.png" alt="闭环推扶 15 cm 不可抓滑块与倒地长棒扶正" width="100%"><br>
      <strong>M4 · 非抓持推扶与扶正。</strong> 闭环视觉伺服将 15 cm 宽大滑块稳推到位，并将倒地长棒竖直扶正至 <code>0.00°</code> 倾角（峰值接触力仅 <code>12.3 N</code>，2/2 全通过）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/chained_workshop_agent.png" alt="四阶段跨模式工坊任务：拉抽屉、抓红轴、螺旋插孔、关抽屉" width="100%"><br>
      <strong>G8 · 四阶段跨模式长程工坊。</strong> 单段受限 DSL 串联开抽屉（<code>176 mm</code>）→ 感知抓取红轴 → 螺旋插孔（<code>44 mm</code> 深、<code>1.4 mm</code> 径偏、<code>0.0°</code> 倾角）→ 关抽屉归零（<code>0 mm</code>）。
    </td>
  </tr>
</table>

<details>
<summary>核心抓取放置与 500 Hz 实时恢复回放（<code>v0.2</code>）</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/cross_embodiment.png" alt="四台机械臂在桌面搬运任务的不同阶段" width="100%"><br>
      <strong>四种末端，同一套引擎。</strong> Panda、XArm7、Sawyer 与三指 Jaco 全部通过放置审计（4/4）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/shelf_6dof.png" alt="Panda 侧向夹住圆柱并送入中层货架" width="100%"><br>
      <strong>带顶板货架 6-DoF 侧抓。</strong> Panda 侧抓绿色圆柱送入中层隔板（峰值接触力 <code>18.95 N</code>）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/clutter_esdf.png" alt="Panda 把红色方块送到隔板另一侧" width="100%"><br>
      <strong>3D ESDF 跨越 22 cm 隔板。</strong> 仅凭噪声深度场同时避障机械臂与被抓物体，稳定落位。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/live_recovery.png" alt="从掉落到报警相隔 50 毫秒，末帧显示恢复成功" width="100%"><br>
      <strong>50 ms 空中掉落重抓。</strong> 2.30 s 掉落、2.35 s 检出，自动重抓并放稳（峰值接触力 <code>15.44 N</code>）。
    </td>
  </tr>
</table>

</details>

## 留出集结果

全部数据来自未参与调参的封存留出种子（`100–119` / `200–209`），由外部 500 Hz MuJoCo 审计器或 ManiSkill 3.0 原生指标评定；完整明细、失败归因与 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### 通用操作模式（`G5–G8`，`v0.3.0`，种子 `100–104`）

| 评测项 | RUA（`v0.3.0`） | 消融 / 对照基线 | 关键物理精度与诚实边界 |
| --- | --- | --- | --- |
| **G5 · 关节操作**（60 回合，Panda & XArm7） | **28/30 (93.3%)** · XArm7 **15/15 (100%)** · Panda **13/15 (86.7%)** | 盲拉 **19/30 (63.3%)** · 铰链门 **1/10 (10%)** vs RUA **8/10 (80%)** | 关节类型辨识 **30/30 (100%)**；门/阀轴误差 **`0.02°–0.06°`**；XArm7 门接触力 `340.7 -> 207.2 N` |
| **G5 · 零样本 6-DoF YAM**（12 回合） | 抽屉 **2/3** · 铰链门 **1/3**（轴误差 `0.009°`） | 盲拉 抽屉 2/3 · 铰链门 **0/3** | 零调参直接迁移至 6 自由度机械臂 |
| **G6 · 窄间隙装配 · MuJoCo**（20 回合，1.5 mm） | **7/10 (70.0%)** · XArm7 **5/5 (100%)** · Panda **2/5 (40%)** | 开环直插 **1/10 (10.0%)**（XArm7 **0/5**） | XArm7 平均插深 **`45.0 mm`**、径偏 **`0.8 mm`**、倾角 **`0.0°`** |
| **G6 · 窄间隙装配 · ManiSkill 3.0**（20 回合） | `PegInsertionSide` **0/5** · `PlugCharger` **0/5**（主动搜索 17 / 75 点） | 开环 **0/5** · **0/5**（`blocked_at_entry`） | 如实记录：100/200 步原生时限对 0.5 mm 侧向搜索仍偏短 |
| **G7 · 非抓持操作 · MuJoCo**（20 回合） | 推扶 **5/5 (100%)** · 扶正 **4/5 (80%)** · L 型钩 **0/5** | 开环推扶 **0/5 (0%)** | 15 cm 滑块 **+100 pp**；成功扶正回合倾角均为 `0.00°` |
| **G7 · 非抓持操作 · ManiSkill 3.0**（30 回合） | `PullCube` **4/5 (80%)** · `PushCube` **3/5 (60%)** · `PokeCube` **2/5 (40%)** | `PullCubeTool` / `LiftPegUpright` / `PushT` **0/5** | 零特权虚拟工具末端（`PokeCube`）与闭环推拉 |
| **G8 · 四阶段长程工坊**（15 回合） | Mock：前三阶段 **5/5 (100%)**，全四阶段 **2/5 (40%)**<br>**Codex `gpt-6.2-sol`**：编排 **5/5 (100%)**，全四阶段 **2/5 (40%)**（`13.09 s`）<br>**DSH `deepseek-flash`**：`0 ProgramError`，全四阶段 **1/5 (20%)**（`23.97 s`） | 15 回合 **0 执行崩溃** | 插孔阶段达 **`44.0 mm`** 满深、**`0.2–1.4 mm`** 径偏、**`0.0°`** 倾角；第 4 阶段关抽屉臂展为主要瓶颈 |

### 核心抓放与编译自修复智能体（`G1–G4`）

| 评测项 | RUA | 基线 / 消融对照 | 速度与柔顺优势 |
| --- | --- | --- | --- |
| **G1 · 5 种构型**（125 回合） | 正常 **92%** · 接线标定 **92%** · 相机标定 **80%** | 关闭标定 **0%** / **0%** | 接线扰动峰值力 `8869 N -> 21.5 N` |
| **G1 · 10 台机器人**（100 回合） | 正常 / 接线 / 相机均 **45%** (9/20) | 关闭标定 **0%** / **0%** | 如实暴露 5 套上游 MJCF 资产局限 |
| **G2 · MuJoCo**（100 回合） | **88.0%** (22/25) | MPLib 0.1.1 **84.0%** · 垂直抓取 A **44.0%** | 规划快 **23.7×**（`58.2` vs `1379.7 ms`），接触力低 **3.9×**（`46.7` vs `181.0 N`） |
| **G2 · ManiSkill 3.0**（160 回合） | **85.0%** (34/40：PickCube 10/10、Stack 10/10、YCB 14/20) | MPLib **85.0%** · A **72.5%** | 规划快 **6.1×**（`4.6` vs `28.0 ms`），覆盖 16 种未见 YCB 物体 |
| **G3 · 实时恢复**（150 回合） | 开启恢复 **40/40 (100%)** · **50–200 ms** 检出 | 关闭恢复 **0/40** · 开环 **0/40** | 30 次正常回合 **0 误报**，峰值力 `204.4 N -> 19.2 N` |
| **G4 · 编译自修复智能体** | Codex `gpt-6.2-sol` **6/6 (100%)**（`8.28 s`）· DeepSeek/DSH **14/15 (93.3%)** | 关闭自修复 **9/15 (60.0%)**（`5 ProgramError`） | **+33.3 pp** · **0/30 `ProgramError`** · 3/3 (100%) 一次修通 |

## 五分钟上手

### 1. 离线智能体示例（仅需 NumPy，零密钥）

```sh
pip install -e .
python examples/quickstart_agent.py
```

### 2. 在 MuJoCo 中运行通用操作（`M1–M4`）

```sh
pip install -e '.[mujoco]'
python examples/quickstart_mujoco.py
```

```python
from contextlib import closing
from rua import UniversalManipulationEngine
from rua.morphology import MorphologyAnalyzer
from rua.sim import MuJoCoHAL

arm = MorphologyAnalyzer.from_mjcf("path/to/panda.xml")[0]
with closing(MuJoCoHAL(
    "path/to/panda.xml", scene_type="articulated_door", noise="realsense_d435", seed=0
)) as hal:
    hal.reset()
    engine = UniversalManipulationEngine(hal, arm)

    # M1: pick_and_place("red box", target_xy=[0.38, 0.22])
    # M2: 在线螺旋轴辨识与柔顺追踪
    trace = engine.articulate("handle", target_displacement=0.18, mode="auto")
    # M3: engine.mate("red", "socket", target_depth_m=0.032)
    # M4: engine.push_object("blue", target_xy=[0.55, 0.12]) / engine.upright_object("green")
print(trace.success, trace.joint_type, trace.axis_estimate)
```

### 3. 跨模式长程智能体编排（`compile_retries=1`）

```python
plan = """
sense()
articulate("handle", target_mm=180)
sense()
grasp("red", squeeze_mm=3)
mate("socket", search_radius_mm=15, depth_mm=32)
articulate("handle", target_mm=-180)
"""
# engine.registry() 注册全部 11 个操作微策略与 EventPolicy 事件钩子；
# compile_retries=1 在后台工作线程将带行号的编译报错回传模型自动修复，不阻塞 500 Hz 控制环。
```

| Provider 接口 | 配置方式 |
| --- | --- |
| `OpenAICompatibleProvider()` | 配置 `RUA_BASE_URL`（含版本号的 API 根地址）、`RUA_MODEL` 及 `RUA_API_KEY` / `OPENAI_API_KEY`。 |
| `CodexCLIProvider(effort="low")` | 配置 `RUA_CODEX_COMMAND`（stdio 命令行）与 `RUA_MODEL`。 |
| `MockProvider([plan, ...])` | 离线预置脚本，用于确定性测试与演示。 |

### 4. 接入真机驱动（LeRobot / ROS 2）

```python
from rua import register_hal
from rua.hardware import LeRobotHAL, ROS2HAL, SafetyWatchdog

@register_hal("bench_arm")
def connect(*, joint_names, limits, robot=None, topics=None) -> SafetyWatchdog:
    opts = dict(joint_names=joint_names, safety_limits=limits)
    return LeRobotHAL(robot=robot, **opts) if robot is not None else ROS2HAL(topics=topics, **opts)
```

内置 `SafetyWatchdog`，支持 `[project.entry-points."rua.adapters"]` 自动插件发现。真机台架实测列入 [ROADMAP.md](ROADMAP.md)。

## 架构一览

```mermaid
flowchart LR
    H["RobotHAL<br/>(噪声 RGB-D + 编码器)"] --> M["构型分析与<br/>在线标定"]
    M --> V["三维感知与 ESDF<br/>+ 500 Hz 实时恢复"]
    V --> E["UniversalManipulationEngine<br/>M1 抓放 · M2 关节螺旋轴<br/>M3 柔顺插拔 · M4 推扶/工具"]
    E --> A["受限 11 原语 DSL<br/>+ 编译自修复 LLM 智能体"]
```

- **零特权隔离** — 真实物体位姿、分割掩码、关节轴参数与接触审计绝不进入任何控制器；[AST 权限防火墙](tests/unit/test_hygiene.py)严格执行两区依赖隔离（核心包仅依赖标准库与 NumPy）。
- **双时钟解耦** — 500 Hz 物理控制与本地异常恢复在 HAL 线程持续运行，LLM 规划与编译自修复在后台工作线程异步完成。

[系统架构](docs/ARCHITECTURE.md) · [评测与复现](docs/BENCHMARKS.md) · [版本路线图](ROADMAP.md) · [Apache-2.0 许可证](LICENSE)
