[English](README.md) | 简体中文

# RUA · 通用单双臂机器人操作引擎

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.3.0](https://img.shields.io/badge/Release-v1.3.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.3.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**面向任意单臂与双臂机器人的即插即用、免标定通用操作引擎。** 只需传入 URDF/MJCF 模型、真实噪声 RGB-D 图像与关节编码器（零仿真特权），即可统一执行 **6-DoF 抓取放置（M1）**、**在线螺旋轴辨识关节操作（M2）**、**窄间隙柔顺装配插拔（M3）**、**非抓持推扶与工具末端组合（M4）** 及 **双臂协同交接/共抬/扶正装配（M5）**，并内置 **闭环多轮 LLM 重规划（AgenticSession）**、**开放词汇视觉基础模型定位（VFM）**、**`rua inspect` 构型诊断 CLI** 与 **离线 HTML5 Studio 审计器**。

- **弹性腱驱物理律零样本解锁 8/10 构型（G1，`v1.3.0`）** — 仅对比例夹持项限幅（完整保留临界阻尼）并叠加被动弹簧前馈，零样本解锁 Robotiq 2F-85 构型 **`UR5e`（`0% -> 77.8%`，相机标定 `100%`）** 与 **`Kinova3`（`11.1% -> 44.4%`）**，且全 6 台既有臂 **零退化**（`Panda / IIWA / XArm7 / Sawyer / i2rt_yam` 全 **`9/9 = 100%`**，`Jaco 8/9`）。全 10 机已标定总成功率直涨 **+15.5 pp**（`55.6% -> 71.1%`，`0` 报错；8 台物理可抓构型达 **88.9%**；如实披露 `agilex_piper` 与 `unitree_z1` 硬件物理边界，并修复分体指垫合并）。
- **零特权 `PegInsertionSide-v1` 历史首次解锁（G6，`v1.3.0`）** — 未遮挡正面 RGB-D 孔腔定位（`refine_socket_entry_from_face_cameras`）、重心平衡满力平抓（彻底消除 `24°–42°` 悬臂下垂）与孔内全行程二次换手推入，在全新未触碰留出集 `seeds 600–604` 上首次打通 ManiSkill 3.0 **`PegInsertionSide-v1` `0% -> 40.0% (2/5)`**，同时 **`G6-MJ Panda` 达成 `5/5 (100%)`**（`G6-MJ` 总计 `7/10 = 70%` vs 开环 `0/10`）。
- **M5 双臂创新高 90.0%、M4 ManiSkill 创新高 60.0% 与多项 100% 满贯（G3–G5、G7、G9–G11，`v1.3.0`）** — `G9` 双臂协同飙升至历史新高 **27/30 (90.0%，较 `v1.2.0` +10.0 pp)** vs 单臂 `3/30`（**+80.0 pp**，`0` 次碰撞：**交接 `10/10 = 100%`**、**共抬 `10/10 = 100%` 且 `0.00°` 倾角**、**扶正装配 `7/10 = 70%`**、漂移 `-69.1%`）；`G7-MS` 达新高 **18/30 (60.0%，+10.0 pp)**（`PushCube/PullCube 5/5`、`PokeCube 4/5`、`PullCubeTool 2/5`）；**`G3` 恢复 20/20 (100%)**、**`G4` 在线编译 33/33 (100%)**、**`G10` 多轮重规划 22/22 (100%)**（Mock、Codex `gpt-6.2-sol`、DSH `deepseek-flash` 全满贯 vs 单轮 `4/22 = 18.2%`，**+81.8 pp**）；**`G5` 36/45 (80.0%，铰链门 +66.7 pp)**；`G11` CLIP VFM 将 YCB Top-1 提升 **+10.0 pp**、闭环抓取 **+13.3 pp**；新增 **`rua inspect <robot.xml|.urdf> [--json]`** CLI。

[五分钟上手](#五分钟上手) · [留出集结果](#留出集结果v130) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

## 真物理回放（`v1.3.0` & `v1.2.0`）

所有画面均采自开发种子（绝不触碰留出种子）的 500 Hz MuJoCo 或原生 ManiSkill 3.0 实时仿真与 D435 噪声深度图，并全部通过独立物理审计。完整 H.264 MP4 视频与可交互离线 `rua_v13_studio.html` 报告（20/20 SHA-256 验真、0 外链）已随 [`v1.3.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.3.0) 发布。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/ur5e_kinova3_2f85_v13.png" alt="零样本解锁的 UR5e 6-DoF 与 Kinova3 7-DoF 机械臂（Robotiq 2F-85 夹爪）完成桌面抓取放置" width="100%"><br>
      <strong><code>v1.3.0</code> · 零样本解锁 <code>UR5e</code> &amp; <code>Kinova3</code>（Robotiq 2F-85）。</strong> 比例夹持限幅叠加临界阻尼与被动弹簧前馈，零样本打通两套四连杆弹性腱驱臂（<strong>8/10 构型可用</strong>，全 10 机已标定 <strong>+15.5 pp</strong>，<code>UR5e 7/9</code>、<code>Kinova3 4/9</code>）——2/2 全通过。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/peg_insertion_side_regrip_v13.png" alt="Panda 通过正面孔腔定位与孔内二次换手零特权完成 ManiSkill 3.0 PegInsertionSide-v1" width="100%"><br>
      <strong><code>v1.3.0</code> · 零特权 <code>PegInsertionSide-v1</code> 与孔内二次换手。</strong> 正面 RGB-D 孔腔定位、重心平衡满力抓取（0° 下垂）与孔内二次换手退夹尾部，在第 98 步一次推入终点（<code>head_x=-12.2 mm</code>）——全新留出集解锁 <strong>40.0% (2/5)</strong>。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/dual_xarm7_breakthrough_v12.png" alt="Dual-XArm7 高位悬停越障刚体共抬与台阶沉孔二次螺旋重启扶正装配" width="100%"><br>
      <strong>M5 · 双臂协同（<code>v1.3.0</code> 留出集达 90.0%）。</strong> 高位悬停 ESDF 绕障与沉孔二次螺旋重启达成 <strong>27/30 (90.0%)</strong> vs 单臂 <code>3/30</code>（<strong>交接 10/10</strong>、<strong>共抬 10/10 且 0.00° 倾角</strong>、<strong>扶正装配 7/10</strong>，<code>0</code> 碰撞）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/workshop_mating_v12.png" alt="四阶段跨模式工坊任务：拉抽屉、抓红轴、渐进轻探螺旋插孔、关抽屉" width="100%"><br>
      <strong>G8 · 四阶段跨模式长程工坊。</strong> 单次受限 DSL 会话完整串联拉抽屉 → 抓红轴 → 1.5 mm 螺旋满插 → 关抽屉——<code>v1.3.0</code> 留出集 Codex <code>gpt-6.2-sol</code> 保持 <strong>2/3 (66.7%，编排 100%)</strong>，Mock 翻倍至 <strong>2/5 (40.0%)</strong>。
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

## 留出集结果（`v1.3.0`）

全部 `v1.3.0` 数据来自冻结核心提交（`cb0bf60`）在**全新未参与调参的封存留出种子（`600–604` / `600–602`，20 份 SHA-256 验真收据、共 754 回合）**上的独立测试，由外部 500 Hz MuJoCo 审计器或 ManiSkill 3.0 原生指标评定；可交互离线 `rua_v13_studio.html` 报告与演示视频已随 [`v1.3.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.3.0) 发布，完整 `v1.2.0`（`500–504`）、`v1.1.0`（`400–404`）、`v1.0.0`（`300–304`）、历史 `v0.2–v0.3` 账本、失败归因与全部 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### `v1.3.0` 前沿评测（`G9–G11`，种子 `600–604` / `600–602`）

| 评测项 | RUA（`v1.3.0`） | 配对基线 / 消融对照 | 关键物理与语义指标 |
| --- | --- | --- | --- |
| **G9 · 双臂协同操作**（60 回合，`Dual-Panda` & `Dual-XArm7`，500 Hz） | **27/30 (90.0%，较 `v1.2` +10.0 pp、较 `v1.0` +40.0 pp)** · 交接 **10/10 (100%)** · 共抬 **10/10 (100%)** · 扶正装配 **7/10 (70%：`Panda 4/5`、`XArm7 3/5`)** | 单臂对照 **3/30 (10.0%)**（交接 `0/10`、共抬 `0/10`、无扶正 `3/10`） | 总计 **+80.0 pp**，**`0` 次双臂碰撞**；双机共抬均 **`0.00°` 倾角**（误差 `7–16 mm`）；扶正装配底座漂移 **-69.1%**（`19.85 -> 6.13 mm`）、XArm7 倾角 **`0.00°`** |
| **G10 · 闭环突发工坊**（44 回合，Mock + 在线 LLM，500 Hz） | **Mock 10/10 (100%)**（误差 `6.0 mm`）<br>**Codex `gpt-6.2-sol` 6/6 (100%)**（误差 `5.2 mm`，`9.64 s` 就绪）<br>**DSH `deepseek-flash` 6/6 (100%)**（误差 `7.6 mm`，`18.01 s` 就绪） | 单次开环规划：Mock **0/10 (0%)** · `gpt-6.2-sol` **2/6 (33.3%)** · `deepseek-flash` **2/6 (33.3%，1 例 402 额度耗尽)** | 三类模型全满贯 **22/22 (100.0%)** vs 单次规划 **4/22 (18.2%)**（**+81.8 pp**）；全部 22 次多轮执行 **`0` 报错** |
| **G11 · 开放词汇 VFM 定位**（96 配对查询，CLIP ViT-B/32） | YCB 杂乱桌面：Top-1 **21/30 (70.0%)**、闭环抓取 **14/30 (46.7%)**、误差 **`130.5 mm`**<br>MuJoCo 几何关系：**14/18 (77.8%)**、误差 `57.8 mm` | 纯几何基线：YCB Top-1 **18/30 (60.0%)**、抓取 **10/30 (33.3%)**、误差 `153.7 mm`<br>MuJoCo 几何关系：**14/18 (77.8%)**、误差 `44.1 mm` | YCB Top-1 **+10.0 pp**、质心误差 **-15.1%**、闭环抓取 **+13.3 pp**（`0` 报错） |

### 核心与通用单臂评测（`G1–G8`，全新种子 `600–604` / `600–602`）

| 评测项 | RUA（`v1.3.0`） | 配对基线 / 消融对照 | 精度、速度与诚实边界 |
| --- | --- | --- | --- |
| **G1 · 跨构型免标定**（150 回合，10 机 × 种子 `600–602`） | **8 台可用构型 64/72 (88.9%)**（**`UR5e` 解锁 `7/9 = 77.8%`**、**`Kinova3` 解锁 `4/9 = 44.4%`**，`Panda/IIWA/XArm7/Sawyer/i2rt_yam 9/9 = 100%`，`Jaco 8/9`）<br>全 10 机：**`21/30 (70%) / 21/30 (70%) / 22/30 (73.3%)`**（**`64/90 = 71.1%`，较 `v1.2` +15.5 pp**） | 关闭标定：接线 `0/30 (0%)`、相机 `5/30 (16.7%)` | 全 150 回合 `0` 报错；相机误差 `0.19° / 1.94 mm`；如实披露 `agilex_piper`（`1.12 N < 1.37 N`）与 `unitree_z1`（`46°` 剪刀楔）硬件物理上限 |
| **G2 · 复杂避障与原生任务**（140 回合，种子 `600–604`） | MuJoCo **23/25 (92.0%)**（桌面/杂乱/隔板 `5/5`，货架/料箱 `4/5`）<br>ManiSkill **9/10 (90.0%)**：`PickCube 5/5 (100%)`、`StackCube 4/5 (80%)` | MuJoCo 垂直抓取 A **14/25 (56.0%)**（`148.7 N`）· Joint-RRT B **22/24 (91.7%)** · Oracle C `12/25` · ManiSkill A `9/10`、Oracle C `10/10` | 较垂直抓 **+36.0 pp** 且接触力低 **2.5×**（`60.2 vs 148.7 N`）；RUA 组 `0` 报错 |
| **G3 · 500 Hz 实时恢复**（40 回合，4 类扰动，种子 `600–604`） | 开启恢复 **20/20 (100.0%)**（掉落/碰撞/撞相机/实时改线全 **`5/5`**） | 关闭恢复 **0/20 (0.0%)** | 落位误差 **`9.3 vs 779.3 mm`**，峰值力低 **9.0×**（`21.9 vs 197.6 N`），掉落/撞相机 `50 ms` 检出，`0` 报错 |
| **G4 · 编译自修复智能体**（种子 `600–604` / `600–602`） | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | 全 33 回合 `0` 执行报错 | 在线均值就绪 **`10.61 s`**（`gpt-6.2-sol`）/ **`23.49 s`**（`deepseek-flash`），误差 `8–10 mm` |
| **G5 · 螺旋轴关节操作**（90 回合，Panda、XArm7 与 YAM） | **全 3 机 36/45 (80.0%，较 `v1.2` +4.4 pp)** · **`XArm7 15/15 (100%)`**、**`Panda 14/15 (93.3%)`**、6-DoF `i2rt_yam` 抽屉 **5/5 (100%)**、门 `2/5` | 盲拉：**26/45 (57.8%)** · 铰链门 **1/15 (6.7%)** vs RUA **11/15 (73.3%)** | 总计 **+22.2 pp**、铰链门 **+66.7 pp**；全 90 回合 `0` 报错 |
| **G6 · 窄间隙柔顺插拔**（40 回合，1.5 mm & ManiSkill） | MuJoCo **7/10 (70.0%)**（**`Panda 5/5 = 100%`**，`XArm7 2/5`）<br>**ManiSkill `PegInsertionSide-v1` 首次解锁 `2/5 (40.0%)`**（`PlugCharger 0/5`） | MuJoCo 开环直插 **0/10 (0.0%)** · ManiSkill 开环 `PegInsertionSide 1/5`、`PlugCharger 0/5` | MuJoCo **+70.0 pp**（Panda **+100 pp**）；**零特权 `PegInsertionSide-v1` 历史首次留出集打通**（`PlugCharger` 开发集 `2/5`、留出集 `0/5`） |
| **G7 · 非抓持与工具使用**（50 回合，MuJoCo & ManiSkill） | MuJoCo **12/15 (80.0%)**（推扶 `5/5`、扶正 `5/5`、L 钩 `2/5`）<br>**ManiSkill 18/30 (60.0%，较 `v1.2` +10.0 pp，新高)**（`PushCube 5/5`, `PullCube 5/5`, **`PokeCube 4/5`**, **`PullCubeTool 2/5`**, `LiftPegUpright 2/5`） | MuJoCo 开环推扶 **0/5 (0%)**（`224 vs 28 mm`）；`PushT-v1 0/5` 开放前沿 | ManiSkill 达 **60.0%**（`PokeCube` 翻倍至 `80%`，`PullCubeTool` 翻倍至 `40%`） |
| **G8 · 四阶段长程工坊**（500 Hz MuJoCo，Panda） | **Codex `gpt-6.2-sol`** **2/3 (66.7%，编排 `3/3`，`11.21 s` 就绪)** · **Mock 2/5 (40.0%，较 `v1.2` 翻倍，编排 `5/5`)** · DSH `0/3`（上游 API 402 余额耗尽） | Mock & Codex `0` 代码报错（`gpt-6.2-sol` 均值峰值力 `40.1 N`）；Menagerie 重测期间 DeepSeek 上游余额耗尽（HTTP 402），如实披露 | Mock 物理通过率翻倍（`20% -> 40%`）；在线 Codex 保持 **66.7%**（一次编排 `100%`） |

## 五分钟上手

### 1. 离线智能体示例与一键构型诊断 CLI（仅需 NumPy 核心）

```sh
pip install -e .
python examples/quickstart_agent.py
rua inspect path/to/robot.urdf            # 或 robot.xml（单/双臂 MJCF）；加 --json 输出结构化数据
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
