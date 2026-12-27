"""Two-zone AST hygiene & privilege firewall for RUA.

Zone 1 (Core): rua/*.py, rua/hal/*, rua/providers/*, rua/primitives/base.py, rua/primitives/joints.py
  - Must remain stdlib + numpy ONLY (zero simulator, CV, ML, or SciPy hard deps).
Zone 2 (Optional Engines & Bridges): rua/{morphology,calibration,perception,grasp,planning,recovery,primitives/manipulation,sim,hardware}/*
  - May lazy-import optional scientific/robotics deps inside functions/methods only
    so `import rua` never requires simulators, OpenCV, SciPy, Torch, or ROS2.
  - Simulator imports (`mujoco`, `mani_skill`, `gymnasium`) are forbidden inside
    perception, grasp, planning, recovery, and calibration.
ALL zones strictly forbid:
  - Hardcoded local user paths, private lab endpoints, or hardcoded CLI agent binaries
  - `unittest.mock` / `mock.patch` in production code
  - Privileged simulator shortcuts (`obs['extra']`, `'segm'`, `get_mesh_data`, `getsource`, `peaks`, `Snapshot`, `Twin`, `Preview`)
  - API key stripping (`os.environ.pop('*API_KEY')`)
  - `exec` / `eval`
  - Versioned adapter fork sprawl (`_v2..vN`, `*_pose.py`, `_fine/_gentle/_storm.py`)
"""

import ast
from pathlib import Path
import re
import sys
import tomllib

import pytest

from rua.paths import data_dir

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ROOT / "rua"
FILES = sorted(ACTIVE.rglob("*.py"))

PRIVATE = re.compile(
    r"codex\s+app-server|/Users/|/home/|unittest\.mock|mock\.patch",
    re.I,
)
FORBIDDEN_METHODS = {
    "get_mesh_data",
    "getsource",
    "peaks",
    "Snapshot",
    "Twin",
    "Preview",
}
SIM_MODULES = {"mujoco", "mani_skill", "gymnasium", "pybullet", "robosuite", "pyrep"}
OPTIONAL_TOP_PACKAGES = {
    "morphology",
    "calibration",
    "perception",
    "grasp",
    "planning",
    "recovery",
    "articulation",
    "mating",
    "nonprehensile",
    "bimanual",
    "sim",
    "hardware",
}
ALLOWED_OPTIONAL_IMPORTS = {
    "morphology": {"scipy", "mujoco", "trimesh"},
    "calibration": {"scipy", "cv2"},
    "perception": {"scipy", "cv2", "torch", "transformers", "PIL"},
    "grasp": {"scipy", "cv2", "shapely"},
    "planning": {"scipy", "mplib"},
    "recovery": {"scipy"},
    "articulation": {"scipy"},
    "mating": {"scipy"},
    "nonprehensile": {"scipy"},
    "bimanual": {"scipy"},
    "primitives": {"scipy"},
    "sim": {"scipy", "mujoco", "mani_skill", "gymnasium", "torch", "cv2"},
    "hardware": {"scipy", "rclpy", "sensor_msgs", "trajectory_msgs", "lerobot", "pyrealsense2"},
}


def _zone(rel_path: str) -> str:
    if rel_path == "bimanual/dual_hal.py":
        return "sim"
    parts = rel_path.split("/")
    if len(parts) >= 2 and parts[0] in OPTIONAL_TOP_PACKAGES:
        return parts[0]
    if rel_path == "primitives/manipulation.py":
        return "primitives"
    return "core"


def _top_level_import_roots(tree: ast.AST) -> list[str]:
    roots = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            roots.append(node.module.split(".")[0])
    return roots


def violations(source: str, rel_path: str = "core.py"):
    zone = _zone(rel_path)
    if PRIVATE.search(source):
        yield "private path, host, provider, or mock"
    tree = ast.parse(source)
    allowed_core = sys.stdlib_module_names | {"rua", "numpy"}
    allowed_zone = allowed_core | ALLOWED_OPTIONAL_IMPORTS.get(zone, set())

    # Optional heavy deps must NEVER be imported at module top level so `import rua.*` stays fast & dep-free.
    for root in _top_level_import_roots(tree):
        if root not in allowed_core and root != "scipy":
            yield f"eager non-core top-level import {root}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            imports = [node.module]
        else:
            imports = []
        for name in imports:
            root = name.split(".")[0]
            if root == "unittest" or root not in allowed_zone:
                yield f"disallowed dependency {name} in zone {zone}"
            if zone in (
                "perception",
                "grasp",
                "planning",
                "recovery",
                "calibration",
                "articulation",
                "mating",
                "nonprehensile",
                "bimanual",
                "core",
            ) and root in SIM_MODULES:
                yield f"simulator privilege import {name} in zone {zone}"

        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in FORBIDDEN_METHODS | {
                "exec",
                "eval",
                "RUNTIMES",
                "PAUSABLE_SUITE",
                "CHANGE_BACKENDS",
            }:
                yield f"disallowed API {name}"
        if isinstance(node, ast.Constant) and node.value in ("extra", "segm"):
            yield f"privileged input {node.value}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in ("pop", "unsetenv")
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                if str(node.args[0].value).endswith("API_KEY"):
                    yield "removed provider key"
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Del):
            if isinstance(node.slice, ast.Constant) and str(node.slice.value).endswith(
                "API_KEY"
            ):
                yield "removed provider key"


def test_active_tree():
    files = sorted(ACTIVE.rglob("*.py"))
    assert 0 < len(files) < 120
    problems = {}
    for path in files:
        name = path.relative_to(ACTIVE).as_posix()
        found = list(violations(path.read_text(encoding="utf-8"), name))
        if re.search(
            r"(_pose|_v\d+|_gentle|_storm|_fine)\.py$|(^|/)(a3|skills_a3)", name
        ):
            found.append("adapter fork or private course file")
        if found:
            problems[name] = found
    assert not problems


@pytest.mark.parametrize(
    "source,rel_path",
    [
        ("from unittest import mock as m\nm.patch('x')", "core.py"),
        ("from unittest.mock import patch as replace", "sim/mujoco_hal.py"),
        ("import mujoco as m", "core.py"),
        ("import mujoco as m", "perception/scene.py"),
        ("import mujoco as m", "articulation/screw_id.py"),
        ("import mujoco as m", "mating/controller.py"),
        ("import mujoco as m", "nonprehensile/pushing.py"),
        ("import mujoco as m", "bimanual/coordinator.py"),
        ("import mujoco as m", "bimanual/collision.py"),
        ("import mujoco as m", "bimanual/dual_hal.py"),  # eager top-level sim import forbidden
        ("import scipy", "agentic.py"),
        ("import scipy", "studio.py"),
        ("import mujoco as m", "sim/mujoco_hal.py"),  # eager top-level sim import forbidden
        ("from archive.legacy import rua", "core.py"),
        ("x = '/Users/alice/private_data'", "core.py"),
        ("os.environ.pop('OPENAI_API_KEY')", "providers/codex.py"),
        ("x = obs['extra']", "sim/maniskill_hal.py"),
        ("x = obs['segm']", "perception/scene.py"),
        ("get_mesh_data()", "grasp/grasp_synth.py"),
        ("exec(s)", "program.py"),
    ],
)
def test_guard_detects_regressions(source, rel_path):
    assert list(violations(source, rel_path))


def test_packaging_scope():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    packages = cfg["tool"]["setuptools"]["packages"]["find"]
    assert packages["include"] == ["rua", "rua.*"]
    assert {"archive", "archive.*"} <= set(packages["exclude"])
    assert "prune archive" in (ROOT / "MANIFEST.in").read_text()
    assert cfg["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests/unit"]


def test_configurable_data_root(monkeypatch, tmp_path):
    monkeypatch.delenv("RUA_DATA_DIR", raising=False)
    assert data_dir() == Path.home() / ".cache" / "rua"
    monkeypatch.setenv("RUA_DATA_DIR", str(tmp_path / "example"))
    assert data_dir() == tmp_path / "example"
    assert not data_dir().exists()
