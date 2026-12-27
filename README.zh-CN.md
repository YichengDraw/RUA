[English](README.md) | 简体中文

# RUA · 通用单双臂机器人操作引擎

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.0.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**面向任意单臂与双臂机器人的即插即用、免标定通用操作引擎。** 只需传入 URDF/MJCF 模型、真实噪声 RGB-D 图像与关节编码器（零仿真特权），即可统一执行 **6-DoF 抓取放置（M1）**、**在线螺旋轴辨识关节操作（M2）**、**窄间隙柔顺装配插拔（M3）**、**非抓持推扶与工具末端组合（M4）** 及 **双臂协同交接/共抬/扶正装配（M5）**，并内置 **闭环多轮 LLM 重规划（AgenticSession）**、**开放词汇视觉基础模型定位（VFM）** 与 **离线 HTML5 Studio 审计器**。

- **M5 · 双臂协同操作引擎（G9）** — 胶囊对级双臂避障（`DualArmCollisionChecker`）+ `BimanualCoordinator` 在 500 Hz `Dual-Panda` 与 `Dual-XArm7` 留出集达 **15/30 (50.0%)** vs 单臂基线 **1/30 (3.3%)**（**+46.7 pp**，`0` 次双臂碰撞）：跨工作空间交接 **9/10 (90%，Dual-XArm7 5/5 = 100%)** vs `0/10`，双臂刚体共抬越障 **5/10 (50%，Dual-Panda 4/5 = 80% 且倾角 `0.0°`)** vs `0/10`，扶正装配将松动底座漂移从 `20.5 mm` 压降至 **`7.3 mm`**（**-13.3 mm**）。
- **闭环多轮 Agentic 重规划与四阶段工坊（G8、G10）** — `AgenticSession` 基于零特权场景状态差分执行 `观察 -> 规划 -> 执行 -> 校验 -> 重规划`：Mock **10/10 (100%)** vs 单次规划 **0/10 (0%)**（**+100 pp**）；在线 **Codex `gpt-6.2-sol`** 达 **5/6 (83.3%)**（双区突袭搬运 **3/3 = 100%** vs `1/3`），并在 G8 四阶段工坊留出集实现 **3/3 (100%)** 全程物理通过（插深 `44.0 mm`、径偏 `0.88 mm`、倾角 `0.0°`、关抽屉归零 `0.00 mm`）。
- **开放词汇 VFM 定位与离线 Studio（G11、`rua studio`）** — 多视角 CLIP/SigLIP 语义重排融合三维点云聚类，将 ManiSkill YCB 杂乱桌面 Top-1 准确率从 `60.0%` 提升至 **`83.3%`（+23.3 pp）**，质心误差减半（`161.6 -> 77.3 mm`，**-52.2%**），闭环抓取成功率从 `33.3%` 提升至 **`50.0%`（+16.7 pp）**，且纯几何关系查询零回退（`88.9%`）；`rua studio` 一键导出零外链 SHA-256 验真 HTML5 报告。
- **M1–M4 核心能力全面跃升（G1–G7 全新留出种子 `300–304`）** — 5 构型免标定 **44/45 (97.8%)**（正常 `100%`、接线 `100%`、相机 `93.3%`），MuJoCo 复杂避障 **23/25 (92.0%)**，500 Hz 实时恢复 **20/20 (100%)**，XArm7 关节操作 **15/15 (100%)**（轴误差 `0.012°–0.063°`），1.5 mm 插拔 **8/10 (80.0%)** vs `1/10`，MuJoCo 非抓持 **12/15 (80.0%)**（推扶 `5/5`、扶正 `5/5` 零倾角、L 钩工具 `2/5`）。

[五分钟上手](#五分钟上手) · [留出集结果](#留出集结果v100) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

## 真物理回放（`v1.0.0`）

所有画面均采自 500 Hz MuJoCo 实时仿真与 D435 噪声深度图，并全部通过独立静置物理审计（完整 20 fps H.264 MP4 视频与可交互离线 `rua_v10_studio.html` 审计报告已随 [`v1.0.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.0.0) 发布）。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/bimanual_mastery_v10.png" alt="Dual-Panda 跨空间交接、双臂刚体越障共抬与扶正 1.5 mm 插拔" width="100%"><br>
      <strong>M5 · 双臂协同全场景。</strong> Dual-Panda 依次完成跨工作空间交接（<code>38.3 mm</code>，202 步双持）、越过 12 cm 隔板刚体共抬（<code>14.8 mm</code>，<code>0.0°</code> 倾角）及扶正 1.5 mm 窄间隙装配（插深 <code>54 mm</code>、径偏 <code>1.7 mm</code>）——3/3 全通过，零双臂碰撞。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/agentic_surprise_v10.png" alt="Panda 通过场景差分发现目标区被意外占据并经两轮重规划清理落位" width="100%"><br>
      <strong>G10 · 闭环多轮 Agentic 重规划。</strong> Panda 基于零特权场景差分自动发现主目标区突发障碍物，跨 2 轮自主重规划清障并将红色目标稳放至目标垫（误差 <code>8.3 mm</code>，峰值力 <code>26.0 N</code>）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/chained_workshop_v10.png" alt="四阶段跨模式工坊任务：拉抽屉、抓红轴、螺旋插孔、关抽屉" width="100%"><br>
      <strong>G8 · 四阶段跨模式长程工坊。</strong> 单段受限 DSL 串联开抽屉 → 抓取红轴 → 1.5 mm 螺旋插孔（<code>44 mm</code> 深）→ 关抽屉归零，在线 <code>gpt-6.2-sol</code> 留出集达 <strong>3/3 (100%)</strong> 全程物理通过。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/nonprehensile_tool_v10.png" alt="L 型钩拉取、15 cm 滑块闭环推扶与倒地长棒扶正" width="100%"><br>
      <strong>M4 · 非抓持推扶、扶正与 L 型钩工具。</strong> L 钩拉取（<code>0.0 mm</code> 误差）、15 cm 不可抓滑块推扶（<code>0.0 mm</code> 误差）与倒地长棒扶正（<code>0.00°</code> 倾角）——D435 噪声下 3/3 全通过。
    </td>
  </tr>
</table>

<details>
<summary>关节螺旋轴、窄间隙装配、核心抓放与 500 Hz 实时恢复回放（<code>v0.2–v0.3</code>）</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/articulated_screw.png" alt="在线螺旋轴辨识依次打开抽屉、铰链门与旋转阀门" width="100%"><br>
      <strong>M2 · 在线螺旋轴关节操作。</strong> Panda 拉开抽屉（<code>177 mm</code>）与铰链门（<code>68.5°</code>），XArm7 旋转阀门（<code>103.1°</code>）——3/3 全通过。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/tight_mating.png" alt="Panda 与 XArm7 在 1.5 mm 间隙下完成螺旋搜索装配" width="100%"><br>
      <strong>M3 · 1.5 mm 窄间隙柔顺插拔。</strong> 触碰保护与阿基米德螺旋搜索使 Panda 与 XArm7 均满深插至 <code>45 mm</code>、倾角 <code>0.0°</code>（2/2 全通过）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/cross_embodiment.png" alt="四台机械臂在桌面搬运任务的不同阶段" width="100%"><br>
      <strong>四种末端，同一套引擎。</strong> Panda、XArm7、Sawyer 与三指 Jaco 全部通过放置审计（4/4）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/live_recovery.png" alt="从掉落到报警相隔 50 毫秒，末帧显示恢复成功" width="100%"><br>
      <strong>50 ms 空中掉落重抓。</strong> 2.30 s 掉落、2.35 s 检出，自动重抓并放稳（峰值接触力 <code>15.44 N</code>）。
    </td>
  </tr>
</table>

</details>

## 留出集结果（`v1.0.0`）

全部 `v1.0.0` 数据来自**全新未参与调参的封存留出种子（`300–304` / `300–302`）**，由外部 500 Hz MuJoCo 审计器或 ManiSkill 3.0 原生指标评定；完整明细、历史 `v0.2–v0.3` 账本、失败归因与全部 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### `v1.0.0` 前沿评测（`G9–G11`，种子 `300–304` / `300–302`）

| 评测项 | RUA（`v1.0.0`） | 配对基线 / 消融对照 | 关键物理与语义指标 |
| --- | --- | --- | --- |
| **G9 · 双臂协同操作**（60 回合，`Dual-Panda` & `Dual-XArm7`，500 Hz） | **15/30 (50.0%)** · 交接 **9/10 (90%)**（`XArm7 5/5`, `Panda 4/5`）· 共抬 **5/10 (50%)**（`Panda 4/5`）· 扶正装配 **1/10 (10%)** | 单臂对照 **1/30 (3.3%)**（交接 `0/10`、共抬 `0/10`、无扶正 `1/10`） | 总计 **+46.7 pp**，**`0` 次双臂碰撞**（交接最小间隙 `50.7 mm`）；Panda 共抬 **`0.0°` 倾角** vs `12.6°`；扶正使松动底座漂移从 `20.5 mm` 降至 **`7.3 mm`**（`-13.3 mm`） |
| **G10 · 闭环突发工坊**（Mock + 在线 LLM，500 Hz） | Mock **10/10 (100%)**<br>**DSH `deepseek-flash`** **6/6 (100%)**（误差 `6.4 mm`）<br>**Codex `gpt-6.2-sol`** **5/6 (83.3%)**（双区突袭 **3/3**） | 单次开环规划：Mock **0/10 (0%)** · `deepseek-flash` **5/6 (83.3%)** · `gpt-6.2-sol` **4/6 (66.7%)**（双区突袭 `1/3`） | Mock **+100 pp**、在线双区突袭 **+66.7 pp**；落位误差 `6.4–9.6 mm` vs `67.4–69.9 mm` |
| **G11 · 开放词汇 VFM 定位**（96 配对查询，CLIP ViT-B/32） | YCB 杂乱桌面：Top-1 **25/30 (83.3%)**、闭环抓取 **15/30 (50.0%)**、误差 **`77.3 mm`**<br>MuJoCo 几何关系：**16/18 (88.9%)**、误差 `30.9 mm` | 纯几何基线：YCB Top-1 **18/30 (60.0%)**、抓取 **10/30 (33.3%)**、误差 `161.6 mm`<br>MuJoCo 几何关系：**16/18 (88.9%)**、误差 `30.9 mm` | Top-1 **+23.3 pp**、质心误差 **-52.2%**、闭环抓取 **+16.7 pp**，几何关系查询 `0` 回退 |

### 升级版单臂与智能体全栈评测（`G1–G8`，全新种子 `300–304` / `300–302`）

| 评测项 | RUA（`v1.0.0`） | 配对基线 / 消融对照 | 精度、速度与诚实边界 |
| --- | --- | --- | --- |
| **G1 · 跨构型免标定**（150 回合，10 机 × 种子 `300–302`） | 5 核心构型 **44/45 (97.8%)**（正常 `15/15`、接线 `15/15`、相机 `14/15`）<br>全 10 机：`15/30 / 15/30 / 14/30` | 关闭标定：接线 `0/15`、相机 `5/15`（5 机）；全 10 机接线 `0/30` | 较 `v0.3.0` 提升 **+9.8 pp**；`Panda/XArm7/Sawyer/Jaco` 均 **9/9 (100%)**；如实报告 5 套上游 MJCF 局限 |
| **G2 · 复杂避障与原生任务**（140 回合，种子 `300–304`） | MuJoCo **23/25 (92.0%)**（桌面/杂乱/货架/料箱均 `5/5`，隔板 `3/5`）<br>ManiSkill：`PickCube 5/5 (100%)`、`StackCube 2/5 (40%)` | MuJoCo 垂直抓取 A **11/25 (44.0%)**（货架/料箱 `0/5`）· Joint-RRT B **22/25 (88.0%)** | 较垂直抓 **+48.0 pp** 且接触力低 **2.9×**（`52.1 vs 149.2 N`）；完整 160 回合 MPLib 对比见 [BENCHMARKS.md](docs/BENCHMARKS.md) |
| **G3 · 500 Hz 实时恢复**（40 回合，4 类扰动，种子 `300–304`） | 开启恢复 **20/20 (100.0%)**（掉落/碰撞/撞相机/实时改线均 `5/5`） | 关闭恢复 **0/20 (0.0%)** | 落位误差 **`9.8 mm`**，峰值力低 **10.7×**（`22.0 vs 234.0 N`），掉落/撞相机 `50 ms` 检出 |
| **G4 · 编译自修复智能体**（种子 `300–304` / `300–302`） | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | 全 33 回合 `0` 执行报错、`0` `ProgramError` | 在线均值就绪 **`8.29–10.86 s`**（`gpt-6.2-sol`）/ **`9.64–23.51 s`**（`deepseek-flash`），误差 `8.9–10.6 mm` |
| **G5 · 螺旋轴关节操作**（90 回合，Panda、XArm7 与 YAM） | `Panda + XArm7` **26/30 (86.7%)**（`XArm7` **15/15 = 100%**，`Panda` **11/15 = 73.3%**）· 6-DoF `i2rt_yam` 铰链门 **2/5** | 盲拉：`Panda + XArm7` **20/30 (66.7%)** · 铰链门 **1/10 (10%)** vs RUA **7/10 (70%)** · YAM 门 `0/5` | 铰链门 **+60.0 pp**；门/阀螺旋轴误差 **`0.011°–0.063°`**；XArm7 门接触力 `335.7 -> 206.6 N` |
| **G6 · 窄间隙柔顺插拔**（40 回合，1.5 mm & ManiSkill） | MuJoCo **8/10 (80.0%)**（`XArm7 5/5`, `Panda 3/5`）· ManiSkill `0/10` | MuJoCo 开环直插 **1/10 (10.0%)**（`XArm7 0/5`）· ManiSkill `0/10` | MuJoCo **+70.0 pp**（XArm7 `45.0 mm` 深、`0.77 mm` 径偏、`0.0°` 倾角）；ManiSkill 极短步限如实保留为开放前沿 |
| **G7 · 非抓持与工具使用**（50 回合，MuJoCo & ManiSkill） | MuJoCo **12/15 (80.0%)**（推扶 `5/5`、扶正 `5/5`、L 钩 `2/5`）<br>ManiSkill **12/30 (40.0%)**（`PushCube 4/5`, `PullCube 4/5`, `PokeCube 2/5`, `LiftPegUpright 2/5`） | MuJoCo 开环推扶 **0/5 (0%)**（`PullCubeTool/PushT 0/5` 开放前沿） | 较 `v0.3.0` MuJoCo **+20 pp**、ManiSkill **+10 pp**；扶正 **`0.00°`** 倾角（`12.45 N`）；L 钩 `0% -> 40%` |
| **G8 · 四阶段长程工坊**（500 Hz MuJoCo，Panda） | Mock **3/5 (60.0%)**（编排 `5/5`）<br>**Codex `gpt-6.2-sol`** **3/3 (100.0%)** 全四阶段物理完成<br>**DSH `deepseek-flash`** **0/3 (0%)**（编排 `1/3`） | 全 11 回合 `0` 执行报错（`gpt-6.2-sol` 均值就绪 **`10.21 s`**） | 在线 `gpt-6.2-sol`：**`44.0 mm`** 插深、**`0.88 mm`** 径偏、**`0.0°`** 倾角、**`0.00 mm`** 抽屉归零 |

## 五分钟上手

### 1. 离线智能体示例（仅需 NumPy，零密钥）

```sh
pip install -e .
python examples/quickstart_agent.py
```

### 2. 单臂通用操作（`M1–M4`）与开放词汇 VFM 定位

```sh
pip install -e '.[mujoco]'          # 若需启用 CLIP/SigLIP 语义定位，可安装 '.[mujoco,vfm]'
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
    # M2: 在线螺旋轴辨识与柔顺追踪
    trace = engine.articulate("handle", target_displacement=0.18, mode="auto")
    # M3: engine.mate("red", "socket", target_depth_m=0.032)
    # M4: engine.push_object("blue", target_xy=[0.55, 0.12]) / engine.upright_object("green")
print(trace.success, trace.joint_type, trace.axis_estimate)
```

### 3. 双臂协同操作（`M5`）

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
    # 支持 coord.handoff(...)、coord.dual_carry(...) 与 coord.stabilize_and_insert(...)
    result = coord.dual_carry("red bar", target_xy=[0.46, 0.0])
print(result.success, result.min_inter_arm_clearance_m)
```

### 4. 闭环多轮 Agentic 重规划与离线 Studio 审计器

```python
from rua import AgenticSession, Session
from rua.providers import CodexCLIProvider, MockProvider, OpenAICompatibleProvider

# 单轮 / 事件驱动受限 DSL（默认 compile_retries=1）：
#   Session(provider=CodexCLIProvider(), hal=hal, compile_retries=1)
# 多轮 观察 -> 规划 -> 执行 -> 校验 -> 重规划（仅基于零特权场景差分）：
#   AgenticSession(engine=engine, provider=provider, max_turns=4).run("Place the red box on zone A")
```

离线导出任意封存 JSON 收据目录的 HTML5 交互式报告（内置客户端 SHA-256 验真、三维轨迹与多轮智能体差分视图）：

```sh
rua studio path/to/receipts/ --export rua_studio_report.html
```

| Provider 接口 | 配置方式 |
| --- | --- |
| `OpenAICompatibleProvider()` | 配置 `RUA_BASE_URL`（含版本号的 API 根地址）、`RUA_MODEL` 及 `RUA_API_KEY` / `OPENAI_API_KEY`。 |
| `CodexCLIProvider(effort="low")` | 配置 `RUA_CODEX_COMMAND`（stdio 命令行）与 `RUA_MODEL`。 |
| `MockProvider([plan, ...])` | 离线预置脚本，用于确定性测试与演示。 |

### 5. 接入真机驱动（LeRobot / ROS 2）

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
    H["单臂 / 双臂 RobotHAL<br/>(噪声 RGB-D + 编码器)"] --> M["构型分析与<br/>在线标定"]
    M --> V["三维感知 + 开放词汇 VFM<br/>与 3D ESDF + 500 Hz 恢复"]
    V --> E["UniversalManipulationEngine (M1–M4)<br/>+ BimanualCoordinator (M5)"]
    E --> A["受限 11 原语 DSL<br/>+ AgenticSession 多轮重规划"]
    A --> S["规范 SHA-256 审计账本<br/>+ 离线 rua studio HTML5"]
```

- **零特权隔离** — 真实物体位姿、分割掩码、关节轴参数与接触审计绝不进入任何控制器；[AST 权限防火墙](tests/unit/test_hygiene.py)跨全部 74 个 Python 模块严格执行两区依赖隔离（核心包仅依赖标准库与 NumPy）。
- **双时钟解耦** — 500 Hz 物理控制与本地异常恢复在 HAL 线程持续运行，LLM 规划、编译自修复与多轮重规划在后台工作线程异步完成。

[系统架构](docs/ARCHITECTURE.md) · [评测与复现](docs/BENCHMARKS.md) · [版本路线图](ROADMAP.md) · [Apache-2.0 许可证](LICENSE)
