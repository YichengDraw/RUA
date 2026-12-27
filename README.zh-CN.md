[English](README.md) | 简体中文

# RUA · 通用单双臂机器人操作引擎

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-1f6feb.svg)](https://github.com/YichengDraw/RUA/releases/tag/v1.1.0)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**面向任意单臂与双臂机器人的即插即用、免标定通用操作引擎。** 只需传入 URDF/MJCF 模型、真实噪声 RGB-D 图像与关节编码器（零仿真特权），即可统一执行 **6-DoF 抓取放置（M1）**、**在线螺旋轴辨识关节操作（M2）**、**窄间隙柔顺装配插拔（M3）**、**非抓持推扶与工具末端组合（M4）** 及 **双臂协同交接/共抬/扶正装配（M5）**，并内置 **闭环多轮 LLM 重规划（AgenticSession）**、**开放词汇视觉基础模型定位（VFM）** 与 **离线 HTML5 Studio 审计器**。

- **6 构型零样本免标定，全新解锁 KUKA `IIWA`（G1，`v1.1.0`）** — 自适应重型机械臂力矩基线与四连杆死区夹爪闭环控制，在全新 `seeds 400–402` 零样本解锁 KUKA `IIWA`（`0% -> 66.7%`，**接线标定 `3/3 = 100%`**）：6 台可用构型（`Panda, XArm7, Sawyer, Jaco, i2rt_yam, IIWA`）接线标定达 **`18/18 (100%)`**、综合 **`50/54 (92.6%)`**（全 10 机接线标定 `50% -> 60%`，**+10.0 pp**；150 回合零报错）。
- **M5 · 双臂协同操作引擎全面跃升（G9，`v1.1.0`）** — 连续分支 IK 回退与鲁棒分位数孔口拟合将全新 `seeds 400–404`（60 回合）双臂总成功率提升至 **19/30 (63.3%，较 `v1.0.0` +13.3 pp)** vs 单臂基线 **4/30 (13.3%)**（**+50.0 pp**，`0` 次双臂碰撞）：**扶正装配从 `10%` 暴涨至 `50%`（5 倍）**，底座漂移直降 **-53%**（`15.7 -> 7.4 mm`）、倾角降 **5.5 倍**（`9.1° -> 1.7°`）；**双臂共抬从 `50%` 升至 `70%`**（`Dual-Panda 5/5 = 100%` 且 `0.00°` 倾角），交接 `70%` vs `0%`。
- **三模型闭环重规划 100% 全胜 & 螺旋轴辨识精度提升 9 倍（G5、G10，`v1.1.0`）** — `AgenticSession` 在全新 `seeds 400–404` / `400–402` 跨越全部三类模型达成 **22/22 (100.0%)**（Mock `10/10`、**Codex `gpt-6.2-sol`** `6/6`、**DSH `deepseek-flash`** `6/6`）vs 单次规划 `9/22 (40.9%)`（**+59.1 pp**）；`G5` 浅垂抑制守卫将 `Panda + XArm7` 推升至 **`29/30 (96.7%)`**（铰链门 **9/10 = 90%** vs 盲拉 `0/10`），6-DoF `i2rt_yam` 抽屉从 **`40%` 跃升至 `100% (5/5)`**（均值轴误差 **`0.86°`**，精度提升 **9 倍**）。
- **全栈单臂、VFM 与离线 Studio（G2–G4、G6–G8、G11）** — MuJoCo 复杂避障 **22/25 (88.0%)**（力低 `3.8×`），ManiSkill `PickCube/StackCube` **9/10 (90.0%，`StackCube 5/5`)**，500 Hz 实时恢复 **20/20 (100%)**，在线 G4 **33/33 (100%)**，1.5 mm 插拔 **`XArm7 5/5 (100%)`**，G8 `DSH deepseek-flash` 从 **`0%` 升至 `66.7% (2/3)`**，CLIP VFM 将 YCB 杂乱桌面 Top-1 提升 **+20.0 pp**（`53.3% -> 73.3%`）、闭环抓取 **+16.7 pp**（`23.3% -> 40.0%`）；`rua studio` 一键导出零外链 SHA-256 验真 HTML5 报告。

[五分钟上手](#五分钟上手) · [留出集结果](#留出集结果v110) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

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

## 留出集结果（`v1.1.0`）

全部 `v1.1.0` 数据来自**全新未参与调参的封存留出种子（`400–404` / `400–402`，20 份 SHA-256 验真收据、共 754 回合、零执行报错）**，由外部 500 Hz MuJoCo 审计器或 ManiSkill 3.0 原生指标评定；可交互离线 `rua_v11_studio.html` 报告已随 [`v1.1.0` Release](https://github.com/YichengDraw/RUA/releases/tag/v1.1.0) 发布，完整 `v1.0.0`（`300–304`）、历史 `v0.2–v0.3` 账本、失败归因与全部 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### `v1.1.0` 前沿评测（`G9–G11`，种子 `400–404` / `400–402`）

| 评测项 | RUA（`v1.1.0`） | 配对基线 / 消融对照 | 关键物理与语义指标 |
| --- | --- | --- | --- |
| **G9 · 双臂协同操作**（60 回合，`Dual-Panda` & `Dual-XArm7`，500 Hz） | **19/30 (63.3%，较 `v1.0` +13.3 pp)** · 交接 **7/10 (70%)** · 共抬 **7/10 (70%，`Panda 5/5 = 100%`)** · 扶正装配 **5/10 (50%，+40 pp)** | 单臂对照 **4/30 (13.3%)**（交接 `0/10`、共抬 `0/10`、无扶正 `4/10`） | 总计 **+50.0 pp**，**`0` 次双臂碰撞**；Panda 共抬 **`0.00°` 倾角** vs `12.8°`；扶正装配底座漂移 **-53%**（`15.7 -> 7.4 mm`）、倾角降 **5.5×**（`9.1° -> 1.7°`） |
| **G10 · 闭环突发工坊**（44 回合，Mock + 在线 LLM，500 Hz） | Mock **10/10 (100%)**<br>**Codex `gpt-6.2-sol`** **6/6 (100%)**（误差 `5.5 mm`）<br>**DSH `deepseek-flash`** **6/6 (100%)**（误差 `7.1 mm`） | 单次开环规划：Mock **0/10 (0%)** · `gpt-6.2-sol` **5/6 (83.3%)** · `deepseek-flash` **4/6 (66.7%)** | 三类模型全部 **22/22 (100.0%)** vs 单次规划 **9/22 (40.9%)**（**+59.1 pp**）；落位误差 `4.8–7.1 mm` vs `37.0–289.3 mm` |
| **G11 · 开放词汇 VFM 定位**（96 配对查询，CLIP ViT-B/32） | YCB 杂乱桌面：Top-1 **22/30 (73.3%)**、闭环抓取 **12/30 (40.0%)**、误差 **`107.2 mm`**<br>MuJoCo 几何关系：**15/18 (83.3%)**、误差 `42.6 mm` | 纯几何基线：YCB Top-1 **16/30 (53.3%)**、抓取 **7/30 (23.3%)**、误差 `189.6 mm`<br>MuJoCo 几何关系：**15/18 (83.3%)**、误差 `49.3 mm` | Top-1 **+20.0 pp**、质心误差 **-43.5%**、闭环抓取 **+16.7 pp**，几何关系查询 `0` 回退 |

### 核心与通用单臂评测（`G1–G8`，全新种子 `400–404` / `400–402`）

| 评测项 | RUA（`v1.1.0`） | 配对基线 / 消融对照 | 精度、速度与诚实边界 |
| --- | --- | --- | --- |
| **G1 · 跨构型免标定**（150 回合，10 机 × 种子 `400–402`） | **6 台可用构型 50/54 (92.6%)**（接线 **`18/18 = 100%`**，含新解锁 KUKA **`IIWA 6/9`** 及 `Panda/XArm7/Sawyer/i2rt_yam 9/9`）<br>全 10 机：`16/30 / 18/30 / 16/30` | 关闭标定：接线 `0/30 (0%)`、相机 `3/30 (10%)`（150 回合 `0` 报错） | **`IIWA` 接线标定 `0% -> 100%`**（全 10 机 +10 pp）；相机误差 `0.20° / 1.91 mm`；如实披露 4 套上游 MJCF 局限 |
| **G2 · 复杂避障与原生任务**（140 回合，种子 `400–404`） | MuJoCo **22/25 (88.0%)**（桌面/杂乱 `5/5`，隔板/货架/料箱 `4/5`）<br>ManiSkill **9/10 (90.0%)**：`StackCube 5/5 (100%)`、`PickCube 4/5 (80%)` | MuJoCo 垂直抓取 A **11/25 (44.0%)**（`191.9 N`）· Joint-RRT B **21/25 (84.0%)** · ManiSkill A `8/10`、Oracle C `7/10` | 较垂直抓 **+44.0 pp** 且接触力低 **3.8×**（`50.9 vs 191.9 N`）；ManiSkill 较 `v1.0.0` **+20.0 pp**（`8.9 vs 57.6 mm`） |
| **G3 · 500 Hz 实时恢复**（40 回合，4 类扰动，种子 `400–404`） | 开启恢复 **20/20 (100.0%)**（掉落/碰撞/撞相机/实时改线均 `5/5`） | 关闭恢复 **0/20 (0.0%)** | 落位误差 **`9.7 mm`**，峰值力低 **10.1×**（`21.9 vs 220.6 N`），掉落/撞相机 `50 ms` 检出 |
| **G4 · 编译自修复智能体**（种子 `400–404` / `400–402`） | Mock **15/15 (100%)** · **Codex `gpt-6.2-sol`** **9/9 (100%)** · **DSH `deepseek-flash`** **9/9 (100%)** | 全 33 回合 `0` 执行报错、`0` `ProgramError` | 在线均值就绪 **`9.45–14.33 s`**（`gpt-6.2-sol`）/ **`15.27–33.23 s`**（`deepseek-flash`），误差 `7.5–10.8 mm` |
| **G5 · 螺旋轴关节操作**（90 回合，Panda、XArm7 与 YAM） | **全 3 机 36/45 (80.0%)** · `Panda + XArm7` **29/30 (96.7%)**（`XArm7 15/15`, `Panda 14/15`）· 6-DoF `i2rt_yam` 抽屉 **5/5 (100%)**、门 **2/5** | 盲拉：**25/45 (55.6%)** · 铰链门 **0/15 (0%)** vs RUA **11/15 (73.3%)**（`Panda+XArm7 9/10 = 90%`） | 总计 **+24.4 pp**、双主力机铰链门 **+90.0 pp**；均值轴误差 **`0.86°`**（精度提 **9×**）；YAM 抽屉 **`40% -> 100%`** |
| **G6 · 窄间隙柔顺插拔**（40 回合，1.5 mm & ManiSkill） | MuJoCo **7/10 (70.0%)**（`XArm7 5/5 = 100%`, `Panda 2/5`）· ManiSkill `0/10` | MuJoCo 开环直插 **0/10 (0.0%)** · ManiSkill `0/10` | MuJoCo **+70.0 pp**（XArm7 `45.0 mm` 深、`0.85 mm` 径偏、`0.0°` 倾角）；Panda 螺旋稳态与 ManiSkill 步限为开放前沿 |
| **G7 · 非抓持与工具使用**（50 回合，MuJoCo & ManiSkill） | MuJoCo **11/15 (73.3%)**（推扶 `5/5`、扶正 `4/5`、L 钩 `2/5`）<br>ManiSkill **10/30 (33.3%)**（`PushCube 4/5`, `PullCube 4/5`, `PokeCube 2/5`） | MuJoCo 开环推扶 **0/5 (0%)**（`LiftPegUpright/PullCubeTool/PushT 0/5` 开放前沿） | 闭环推扶 **`14.5 mm`** 误差 vs `203.1 mm` 开环（**+100 pp**）；L 钩 `40%`（静置稳定 `100%`） |
| **G8 · 四阶段长程工坊**（500 Hz MuJoCo，Panda） | **DSH `deepseek-flash`** **2/3 (66.7%，较 `v1.0` 0% 跃升)** · **Codex `gpt-6.2-sol`** **1/3 (33.3%)**（编排 `3/3`）· Mock **1/5 (20.0%)**（编排 `5/5`） | 全 11 回合 `0` 执行报错（`gpt-6.2-sol` 均值就绪 **`11.60 s`**） | 成功回合均满插 **`44.0 mm`** 且抽屉归零 **`0.0–3.2 mm`**；抽屉内受限红轴抓取列入 `v1.2` 首要攻关项 |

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
