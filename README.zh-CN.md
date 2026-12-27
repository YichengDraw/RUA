[English](README.md) | 简体中文

# RUA · 通用单双臂机器人操作引擎

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.2.0](https://img.shields.io/badge/Release-v1.2.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.2.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**面向任意单臂与双臂机器人的即插即用、免标定通用操作引擎。** 只需传入 URDF/MJCF 模型、真实噪声 RGB-D 图像与关节编码器（零仿真特权），即可统一执行 **6-DoF 抓取放置（M1）**、**在线螺旋轴辨识关节操作（M2）**、**窄间隙柔顺装配插拔（M3）**、**非抓持推扶与工具末端组合（M4）** 及 **双臂协同交接/共抬/扶正装配（M5）**，并内置 **闭环多轮 LLM 重规划（AgenticSession）**、**开放词汇视觉基础模型定位（VFM）** 与 **离线 HTML5 Studio 审计器**。

- **M5 · 双臂协同操作跃升至 80.0%（G9，`v1.2.0`）** — 高位悬停 ESDF 绕障转移、最小倾角分段共抬、台阶沉孔二次螺旋重启与致密轴点云分位数航向估计，在全新 `seeds 500–504`（60 回合）将双臂总成功率推升至 **24/30 (80.0%，较 `v1.1.0` +16.7 pp、较 `v1.0.0` +30.0 pp)** vs 单臂基线 **4/30 (13.3%)**（**+66.7 pp**，`0` 次双臂碰撞）：**`dual_carry` 在 `Dual-Panda` 与 `Dual-XArm7` 上双双达成 10/10 (100.0%)**（`0.00°` 倾角），**交接达 9/10 (90.0%，`Dual-XArm7 5/5`)**，**`Dual-XArm7` 扶正装配升至 `3/5 (60%)`** 并将底座漂移直降 **-75%**（`25.2 -> 6.4 mm`）。
- **M4 · 非抓持推扶与工具使用全面突破（G7，`v1.2.0`）** — 高间隙快速 `flat_pull` 稳定过渡、遮挡尾段次轴 L 钩拟合、悬臂下垂自遮罩与低分辨率稀疏场景回退，将 **G7 MuJoCo 推升至 14/15 (93.3%，较 `v1.1.0` +20.0 pp)**（推扶 `5/5`、扶正 `5/5`、**L 钩翻倍 `40% -> 80%`**），并将 **G7 ManiSkill 推升至 15/30 (50.0%，较 `v1.1.0` +16.7 pp)**（`PushCube-v1 5/5`、`PullCube-v1 5/5`、`LiftPegUpright-v1 2/5`，并斩获 **`PullCubeTool-v1` 封存留出集历史首胜**）。
- **M3 · 腱驱窄间隙插拔与四阶段在线工坊翻倍提升（G6、G8，`v1.2.0`）** — 空载螺旋换点抬升、柔顺口沿阈值调优与锚定夹爪坍塌守卫将 **`G6-MJ Panda` 翻倍提升 `40% -> 80% (4/5)`**（`G6-MJ` 总计 **8/10 = 80.0%**，插深 `45.0 mm`、径偏 `0.91 mm`），同时将 **`G8` 在线 Codex `gpt-6.2-sol` 翻倍提升 `33.3% -> 66.7% (2/3)`**，与 **DSH `deepseek-flash` `2/3 (66.7%)`** 共同达成在线 LLM **4/6 (66.7%)**（满插 `44.0 mm` 且抽屉归零 `0.00 mm`）。
- **全栈能力、零样本 `IIWA` 与离线 Studio（G1–G5、G10–G11）** — `G1` **`IIWA` 升至 8/9 (88.9%)**（`Panda/XArm7/Sawyer/i2rt_yam` 全 `9/9 = 100%`，6 可用机 `49/54 = 90.7%`）；`G2` MuJoCo 复杂避障 **24/25 (96.0%)**、ManiSkill **9/10 (90.0%)**；`G3` 500 Hz 恢复 **19/20 (95.0%)** vs `0/20`；`G4` 在线编译自修复 **33/33 (100%)**；`G5` 螺旋轴关节操作 **34/45 (75.6%，`XArm7 15/15`)** vs 盲拉 `21/45`；`G10` 闭环重规划 **20/22 (90.9%，`Codex 6/6 = 100%`)**；`G11` CLIP VFM 将 YCB Top-1 提升 **+16.7 pp**（`53.3% -> 70.0%`）、闭环抓取 **+10.0 pp**；`rua studio` 一键导出零外链 SHA-256 验真 HTML5 报告。

[五分钟上手](#五分钟上手) · [留出集结果](#留出集结果v120) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

## 真物理回放（`v1.2.0` & `v1.0.0`）

所有画面均采自开发种子（绝不触碰留出种子）的 500 Hz MuJoCo 实时仿真与 D435 噪声深度图，并全部通过独立静置物理审计。完整 20 fps H.264 MP4 视频与可交互离线 `rua_v12_studio.html` 报告（20/20 SHA-256 验真）已随 [`v1.2.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.2.0) 发布。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/dual_xarm7_breakthrough_v12.png" alt="Dual-XArm7 高位悬停越障刚体共抬与台阶沉孔二次螺旋重启扶正装配" width="100%"><br>
      <strong><code>v1.2.0</code> · Dual-XArm7 越障共抬与沉孔装配。</strong> 高位悬停 ESDF 绕障将长杆平稳越过 12 cm 隔板（误差 <code>3.5 mm</code>、倾角 <code>0.0°</code>），台阶沉孔二次螺旋重启自动跨越偏心台阶并满深落座（插深 <code>54 mm</code>、径偏 <code>1.2 mm</code>）——2/2 全通过。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/workshop_mating_v12.png" alt="四阶段跨模式工坊任务：拉抽屉、抓红轴、渐进轻探螺旋插孔、关抽屉" width="100%"><br>
      <strong><code>v1.2.0</code> · 四阶段跨模式长程工坊。</strong> 渐进轻探螺旋装配与锚定夹爪守卫完整串联拉开抽屉（<code>176 mm</code>）→ 抓取红轴 → 1.5 mm 窄孔满插（<code>44 mm</code> 深）→ 关抽屉归零（峰值力 <code>63.6 N</code>）——在线 LLM 留出集达 <strong>4/6 (66.7%)</strong>。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/agentic_surprise_v10.png" alt="Panda 通过场景差分发现目标区被意外占据并经两轮重规划清理落位" width="100%"><br>
      <strong>G10 · 闭环多轮 Agentic 重规划。</strong> Panda 基于零特权场景差分自动发现主目标区突发障碍物，跨 2 轮自主重规划清障并将红色目标稳放至目标垫（误差 <code>8.3 mm</code>，峰值力 <code>26.0 N</code>）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/nonprehensile_tool_v10.png" alt="L 型钩拉取、15 cm 滑块闭环推扶与倒地长棒扶正" width="100%"><br>
      <strong>M4 · 非抓持推扶、扶正与 L 型钩工具。</strong> L 钩拉取、15 cm 不可抓滑块推扶与倒地长棒扶正在 <code>v1.2.0</code> 封存留出集达 MuJoCo <strong>14/15 (93.3%)</strong> 与 ManiSkill <strong>15/30 (50.0%)</strong>。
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

## 留出集结果（`v1.2.0`）

全部 `v1.2.0` 数据来自冻结核心提交（`4435af6`）在**全新未参与调参的封存留出种子（`500–504` / `500–502`，20 份 SHA-256 验真收据、共 754 回合）**上的独立测试，由外部 500 Hz MuJoCo 审计器或 ManiSkill 3.0 原生指标评定；可交互离线 `rua_v12_studio.html` 报告与演示视频已随 [`v1.2.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.2.0) 发布，完整 `v1.1.0`（`400–404`）、`v1.0.0`（`300–304`）、历史 `v0.2–v0.3` 账本、失败归因与全部 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### `v1.2.0` 前沿评测（`G9–G11`，种子 `500–504` / `500–502`）

| 评测项 | RUA（`v1.2.0`） | 配对基线 / 消融对照 | 关键物理与语义指标 |
| --- | --- | --- | --- |
| **G9 · 双臂协同操作**（60 回合，`Dual-Panda` & `Dual-XArm7`，500 Hz） | **24/30 (80.0%，较 `v1.1` +16.7 pp)** · 交接 **9/10 (90%，`XArm7 5/5`)** · 共抬 **10/10 (100%，双机满贯)** · 扶正装配 **5/10 (50%，`XArm7 3/5`)** | 单臂对照 **4/30 (13.3%)**（交接 `0/10`、共抬 `0/10`、无扶正 `4/10`） | 总计 **+66.7 pp**，**`0` 次双臂碰撞**；双机共抬均 **`0.00°` 倾角**（误差 `3.8–13.0 mm`）；扶正装配底座漂移 **-74.6%**（`25.2 -> 6.4 mm`）、XArm7 倾角 **`0.02°`** |
| **G10 · 闭环突发工坊**（44 回合，Mock + 在线 LLM，500 Hz） | **Codex `gpt-6.2-sol`** **6/6 (100%)**（误差 `5.3 mm`）<br>Mock **9/10 (90.0%)**（`two_zone 5/5`）<br>**DSH `deepseek-flash`** **5/6 (83.3%)**（`two_zone 3/3`） | 单次开环规划：Mock **0/10 (0%)** · `gpt-6.2-sol` **6/6 (100%)** · `deepseek-flash` **4/6 (66.7%)** | 三类模型总计 **20/22 (90.9%)** vs 单次规划 **10/22 (45.5%)**（**+45.5 pp**）；如实记录 `DSH s500` 1 例 `BudgetExceeded` |
| **G11 · 开放词汇 VFM 定位**（96 配对查询，CLIP ViT-B/32） | YCB 杂乱桌面：Top-1 **21/30 (70.0%)**、闭环抓取 **10/30 (33.3%)**、误差 **`137.6 mm`**<br>MuJoCo 几何关系：**15/18 (83.3%)**、误差 `41.6 mm` | 纯几何基线：YCB Top-1 **16/30 (53.3%)**、抓取 **7/30 (23.3%)**、误差 `180.1 mm`<br>MuJoCo 几何关系：**14/18 (77.8%)**、误差 `43.2 mm` | YCB Top-1 **+16.7 pp**、质心误差 **-23.6%**、闭环抓取 **+10.0 pp**，几何关系查询 **+5.6 pp** |

### 核心与通用单臂评测（`G1–G8`，全新种子 `500–504` / `500–502`）

| 评测项 | RUA（`v1.2.0`） | 配对基线 / 消融对照 | 精度、速度与诚实边界 |
| --- | --- | --- | --- |
| **G1 · 跨构型免标定**（150 回合，10 机 × 种子 `500–502`） | **6 台可用构型 49/54 (90.7%)**（**`IIWA 8/9 = 88.9%`**，`Panda/XArm7/Sawyer/i2rt_yam 9/9 = 100%`，`Jaco 5/9`）<br>全 10 机：`17/30 / 17/30 / 16/30`（`Kinova3` 接线+ `1/3`） | 关闭标定：接线 `0/30 (0%)`（`UR5e` 1 例 QACC 漂移）、相机 `5/30 (16.7%)` | 90 回合标称与已标定组 `0` 报错；相机误差 `0.30° / 5.84 mm`；如实披露 4 套上游 MJCF 局限 |
| **G2 · 复杂避障与原生任务**（140 回合，种子 `500–504`） | MuJoCo **24/25 (96.0%，较 `v1.1` +8.0 pp)**（桌面/杂乱/隔板/货架均 `5/5`，料箱 `4/5`）<br>ManiSkill **9/10 (90.0%)**：`PickCube 5/5 (100%)`、`StackCube 4/5 (80%)` | MuJoCo 垂直抓取 A **12/25 (48.0%)**（`164.7 N`）· Joint-RRT B **22/25 (88.0%)** · ManiSkill A `7/10`、Oracle C `9/10` | 较垂直抓 **+48.0 pp** 且接触力低 **2.8×**（`58.0 vs 164.7 N`）；ManiSkill 误差 **`8.0 vs 80.2 mm`**（精度高 **10×**） |
| **G3 · 500 Hz 实时恢复**（40 回合，4 类扰动，种子 `500–504`） | 开启恢复 **19/20 (95.0%)**（掉落/碰撞/撞相机均 **`5/5`**，实时改线 `4/5`） | 关闭恢复 **0/20 (0.0%)** | 落位误差 **`26.4 vs 473.5 mm`**，峰值力低 **4.3×**（`46.3 vs 200.5 N`），`0` 报错 |
| **G4 · 编译自修复智能体**（种子 `500–504` / `500–502`） | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | 全 33 回合 `0` 执行报错、`0` `ProgramError` | 在线均值就绪 **`11.59 s`**（`gpt-6.2-sol`）/ **`21.07 s`**（`deepseek-flash`） |
| **G5 · 螺旋轴关节操作**（90 回合，Panda、XArm7 与 YAM） | **全 3 机 34/45 (75.6%)** · **`XArm7 15/15 (100%)`**、`Panda 12/15`、6-DoF `i2rt_yam` 抽屉 **5/5 (100%)**、门 `2/5` | 盲拉：**21/45 (46.7%)** · 铰链门 **1/15 (6.7%)** vs RUA **9/15 (60.0%)** | 总计 **+28.9 pp**、铰链门 **+53.3 pp**；全 90 回合 `0` 报错 |
| **G6 · 窄间隙柔顺插拔**（40 回合，1.5 mm & ManiSkill） | MuJoCo **8/10 (80.0%，较 `v1.1` +10.0 pp)**（**`Panda` 翻倍 `2/5 -> 4/5 = 80%`**，`XArm7 4/5 = 80%`）· ManiSkill `0/10` | MuJoCo 开环直插 **3/10 (30.0%)**（`Panda 0/5`, `XArm7 3/5`）· ManiSkill `0/10` | MuJoCo **+50.0 pp**（Panda **+80 pp**，插深 `45.0 mm`、径偏 `0.91 mm`、零夹爪张开）；`PlugCharger` 开发集 `2/5`、留出集 `0/5` |
| **G7 · 非抓持与工具使用**（50 回合，MuJoCo & ManiSkill） | MuJoCo **14/15 (93.3%，较 `v1.1` +20.0 pp)**（推扶 `5/5`、扶正 `5/5`、**L 钩翻倍 `4/5`**）<br>ManiSkill **15/30 (50.0%，较 `v1.1` +16.7 pp)**（`PushCube 5/5`, `PullCube 5/5`, `PokeCube 2/5`, `LiftPegUpright 2/5`, **`PullCubeTool 1/5`**） | MuJoCo 开环推扶 **0/5 (0%)**（`215.4 vs 22.6 mm`）；`PushT-v1 0/5` 开放前沿 | MuJoCo L 钩翻倍（`40% -> 80%`）；ManiSkill `PushCube`/`PullCube` **100%** + **`PullCubeTool-v1` 留出集历史首胜** |
| **G8 · 四阶段长程工坊**（500 Hz MuJoCo，Panda） | **Codex `gpt-6.2-sol`** **2/3 (66.7%，较 `v1.1` 翻倍)**（编排 `3/3`）· **DSH `deepseek-flash`** **2/3 (66.7%)** · Mock **1/5 (20.0%)**（编排 `5/5`） | 全 11 回合 `0` 执行报错（`gpt-6.2-sol` 均值就绪 **`10.51 s`**，`deepseek-flash` `23.79 s`） | **在线 LLM 合计 4/6 (66.7%，+16.7 pp)**；成功回合均满插 **`44.0 mm`**（径偏 `1.0–1.6 mm`）且抽屉归零 **`0.00 mm`** |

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
