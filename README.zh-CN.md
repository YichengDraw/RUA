[English](README.md) | 简体中文

# RUA · 通用抓取与放置引擎

[![CI](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml/badge.svg)](https://github.com/YichengDraw/RUA/actions/workflows/ci.yml)
[![License Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-25538a.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Zero-Privilege](https://img.shields.io/badge/Zero--Privilege-Sensor%20HAL-087f6c.svg)](docs/ARCHITECTURE.md)

**面向任意单臂机器人的即插即用、免手工标定抓取与放置引擎。** 只需传入 URDF/MJCF 模型描述、真实噪声 RGB-D 图像与关节编码器（零仿真特权），即可独立执行抓取放置，或接入任意 LLM 智能体在 500 Hz 物理运行中实时编排、热改任务与异常恢复。

- **跨构型免标定** — 在线估计电机接线置换/反转与无标记相机外参，跨 Panda / XArm7 / Sawyer / Jaco / YAM 将扰动下的放置成功率从 `0%` 恢复至 **92%（接线）** 与 **80%（相机）**。
- **23.7× 更快的 3D ESDF 规划与 6-DoF 抓取** — 仅靠 D435 噪声深度图，在 MuJoCo 达 **88.0%**（规划 `58.2 ms` vs MPLib `1379.7 ms`，接触力比垂直抓取低 **3.9×**）；在 ManiSkill 3.0 达 **85.0%**（`4.6 ms` vs `28.0 ms`）。
- **100% 实时 500 Hz 异常恢复** — 空中掉落、侧向撞击、相机碰撞、运行中改线均在 **50–200 ms** 内检出并恢复 **40/40 (100%)**（关恢复 `0/40`，30 次正常回合 **0 误报**，峰值接触力 `204.4 N -> 19.2 N`）。
- **编译器引导自修复 LLM 智能体（`v0.2.1`）** — 受限微策略 DSL + 本地 `EventPolicy` + 单事务编译报错自修复闭环，将轻量模型在 5-seed 留出集上的物理成功率从 **60.0% 拉升至 93.3%（+33.3 pp）** 且 **`ProgramError` 归零（0/30）**；前沿模型达 **100% (6/6)**，平均就绪耗时 **8.3–9.7 s**。

[五分钟上手](#五分钟上手) · [留出集结果](#留出集结果) · [系统架构](docs/ARCHITECTURE.md) · [完整评测与 SHA-256 账本](docs/BENCHMARKS.md) · [路线图](ROADMAP.md)

## 四组真物理回放

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/cross_embodiment.png" alt="四台机械臂在桌面搬运任务的不同阶段" width="100%"><br>
      <strong>四种末端，同一套引擎。</strong> Panda、腱驱动 XArm7、窄夹爪 Sawyer 与三指 Jaco 全部通过放置审计（4/4）。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/shelf_6dof.png" alt="Panda 侧向夹住圆柱并送入中层货架" width="100%"><br>
      <strong>带顶板货架 6-DoF 侧抓。</strong> Panda 侧抓绿色圆柱送入中层隔板（峰值接触力 18.95 N，最大穿透 1.06 mm）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/clutter_esdf.png" alt="Panda 把红色方块送到隔板另一侧" width="100%"><br>
      <strong>3D ESDF 跨越 22 cm 隔板。</strong> 仅凭噪声深度场同时避障机械臂与被抓物体，稳定落位。
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/live_recovery.png" alt="从掉落到报警相隔 50 毫秒，末帧显示恢复成功" width="100%"><br>
      <strong>50 ms 空中掉落重抓。</strong> 2.30 s 掉落、2.35 s 检出，自动重抓并放稳（整回合峰值接触力 15.44 N）。
    </td>
  </tr>
</table>

## 留出集结果

所有数据均来自留出种子上的独立物理审计（MuJoCo 500 Hz 物理子步 / ManiSkill 3.0 原生评测），完整表格与 SHA-256 摘要见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### 核心控制引擎（G1–G3）

| 评测项 | RUA | 基线 / 消融对照 | 速度与柔顺优势 |
| --- | --- | --- | --- |
| **G1 · 5 种构型**（125 回合） | 正常 **92%** · 接线标定 **92%** · 相机标定 **80%** | 关闭标定 **0%** / **0%** | 接线扰动峰值力 `8869 N -> 21.5 N` |
| **G1 · 10 台机器人**（100 回合） | 正常 / 接线 / 相机均 **45%** (9/20) | 关闭标定 **0%** / **0%** | 如实暴露 5 套上游 MJCF 资产局限 |
| **G2 · MuJoCo**（100 回合） | **88.0%** (22/25) | MPLib 0.1.1 **84.0%** · 垂直抓取 A **44.0%** | 规划快 **23.7×**（`58.2` vs `1379.7 ms`），接触力低 **3.9×**（`46.7` vs `181.0 N`） |
| **G2 · ManiSkill 3.0**（160 回合） | **85.0%** (34/40：PickCube 10/10、Stack 10/10、YCB 14/20) | MPLib **85.0%** · A **72.5%** | 规划快 **6.1×**（`4.6` vs `28.0 ms`），覆盖 16 种未见 YCB 物体 |
| **G3 · 实时恢复**（150 回合） | 开启恢复 **40/40 (100%)** · **50–200 ms** 检出 | 关闭恢复 **0/40** · 开环 **0/40** | 30 次正常回合 **0 误报**，峰值力 `204.4 N -> 19.2 N` |

### 在线多模型 LLM 智能体与编译自修复（G4）

在 500 Hz MuJoCo 物理仿真下实测在线编排（`compose`）、运动中改目标（`amend`）与异常升级重规划（`escalate`）。就绪耗时 `request_to_ready_s` 完整计入推理与自修复时间。

| 模型与渠道 | 种子集 | 语义编排 | 500 Hz 物理 | `ProgramError` | 平均就绪耗时 | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Codex CLI `gpt-6.2-sol` (high)** | 2 seeds | **6/6 (100%)** | **6/6 (100%)** | 0 | **8.28 s** | 最快满分在线模型 |
| **Codex CLI `gpt-6.2-sol` (low)** | 2 seeds | **6/6 (100%)** | **6/6 (100%)** | 0 | **8.72 s** | 三场景全过 |
| **Codex CLI `gpt-6.3-astra` (low / high)** | 各 2 seeds | **12/12 (100%)** | **12/12 (100%)** | 0 | **9.46 / 9.69 s** | 基准对照 |
| **DeepSeek `deepseek-v4.1-flash-1017` (v0.2.0)** | 5 seeds | 10/15 (66.7%) | 9/15 (60.0%) | 5 | 13.77 s | 无自修复单次生成 |
| **DeepSeek `deepseek-v4.1-flash-1017` (v0.2.1)** | 5 seeds | **14/15 (93.3%)** | **14/15 (93.3%)** | **0** | 28.66 s | **+33.3 pp** · 3/3 (100%) 一次修通 |
| **DSH `deepseek-flash` (v0.2.1)** | 5 seeds | **14/15 (93.3%)** | **14/15 (93.3%)** | **0** | 20.61 s | `compose 5/5`、`amend 5/5`，1 次超时 |
| **Qwen `qwen3.8-flash` / `omni-flash`** | 各 2 seeds | 5/6 · 5/6 | 6/6 · 5/6 | 0 · 0 | 43.2 / 39.8 s | 思考链较长；`omni-flash` 1 次超时 |

## 五分钟上手

### 1. 离线智能体示例（仅需 NumPy，零密钥）

```sh
pip install -e .
python examples/quickstart_agent.py
```

在运动中由编码器触发 `EventPolicy` 热改夹爪目标，并校验输出回执的 SHA-256。

### 2. 在 MuJoCo 中抓取放置

```sh
pip install -e '.[mujoco]'
python examples/quickstart_mujoco.py
```

```python
from contextlib import closing
from examples.quickstart_mujoco import demo_xml
from rua import UniversalGraspPlaceEngine
from rua.morphology import MorphologyAnalyzer
from rua.sim import MuJoCoHAL

source = demo_xml()  # 替换为你的 MJCF / URDF 路径即可接入自定义机械臂
arm = MorphologyAnalyzer.from_mjcf(source)[0]
with closing(MuJoCoHAL(
    source, scene_type="tabletop", noise="realsense_d435",
    table_center_xy=(0.52, 0), table_top_z=0, seed=0)) as hal:
    hal.reset()
    trace = UniversalGraspPlaceEngine(hal, arm).pick_and_place("red box", target_xy=[0.38, 0.22])
print(trace.success, trace.timings_ms)
```

### 3. 在线智能体编排与编译自修复

```python
from rua import Session
from rua.providers import CodexCLIProvider, MockProvider, OpenAICompatibleProvider

plan = """
move_joint(index=0, delta=0.25, ticks=5)
def on_event(event, state, params):
    if event["kind"] == "amend":
        grip(width_m=event["value"], ticks=5)
"""
pending = [{"kind": "amend", "value": 0.020}]

def monitor(obs):
    if pending and obs.q[0] > 0.06:
        return pending.pop()

# compile_retries=1 在后台工作线程将带行号的编译/绑定错误回传模型自动修复，不阻塞实时控制环
with Session(hal="dummy", provider=MockProvider([plan]), compile_retries=1) as session:
    run = session.run(
        "Move joint 0 by 0.25 rad over 5 ticks. On amend, grip at event['value'] for 5 ticks.",
        reset=True, monitor=monitor,
        verify=lambda obs: abs(obs.gripper_width_m[0] - 0.020) < 0.003,
    )
assert run["success"] and run["events"][0]["local"]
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

内置 `SafetyWatchdog`，支持通过 `[project.entry-points."rua.adapters"]` 自动发现插件。真机台架实测列入 [ROADMAP.md](ROADMAP.md)。

## 架构一览

```mermaid
flowchart LR
    H["RobotHAL<br/>(传感器 + 控制指令)"] --> M["构型分析与<br/>在线标定"]
    M --> V["噪声 RGB-D 感知<br/>与 6-DoF 抓取/放置"]
    V --> P["3D ESDF 避障规划<br/>与 500 Hz 实时恢复"]
    P --> A["受限微策略 DSL<br/>+ 编译自修复智能体"]
```

- **零特权隔离** — 真实物体位姿、分割掩码与接触审计绝不进入控制器；[AST 权限防火墙](tests/unit/test_hygiene.py)严格执行依赖分区（核心包仅依赖标准库与 NumPy）。
- **双时钟解耦** — 高频控制与本地异常恢复在 HAL 线程持续推进，LLM 规划与编译自修复在单个后台工作事务内异步完成。

[系统架构](docs/ARCHITECTURE.md) · [评测与复现](docs/BENCHMARKS.md) · [版本路线图](ROADMAP.md) · [Apache-2.0 许可证](LICENSE)
