"""Both transports run from request through a live HAL; no remote service is used."""

from dataclasses import replace
import json
from threading import get_ident
import time

import pytest

from rua import Session
from rua.cli import main, exit_code
from rua.hal import DummyTableHAL
from rua.providers import MockProvider
from rua.receipts import read
from rua.score import summarize, score_files


def test_two_clocks_and_first_accepted_command(tmp_path):
    class Delayed(MockProvider):
        def generate(self, *args, **kwargs):
            self.thread = get_ident()
            time.sleep(0.030)
            r = super().generate(*args, **kwargs)
            return replace(r, ttft_s=0.024, stream_s=0.006, request_to_done_s=0.030)

    class LoggedHAL(DummyTableHAL):
        def __init__(self):
            self.commands = []
            super().__init__(control_hz=250)

        def step(self, action, **kw):
            self.commands.append((get_ident(), time.monotonic_ns(), action.copy()))
            return super().step(action, **kw)

    driver = LoggedHAL()
    provider = Delayed(["grip(width_m=.03,ticks=2)"])
    file = tmp_path / "first.json"
    with Session(hal=driver, provider=provider) as session:
        r = session.run(
            "grip", receipt=file, verify=lambda obs: abs(obs.q[-1] - 0.03) < 0.004
        )
        with pytest.raises(FileExistsError):
            session.run("cannot overwrite", receipt=file)
    assert read(file) == r
    assert r["success"] and r["verified"] and r["live_physics"]
    assert (
        r["request_to_action_s"]
        >= r["request_to_ready_s"]
        >= r["request_to_done_s"]
        >= 0.03
    )
    assert r["adapt_s"] + r["ttft_s"] == pytest.approx(r["request_to_ready_s"])
    assert r["standby_steps"] >= 2
    assert r["steps"] == 2 and len(driver.commands) == r["standby_steps"] + 2
    assert all(w[0] == get_ident() != provider.thread for w in driver.commands)
    assert all(w[2][-1] == 0.08 for w in driver.commands[:-2])
    assert driver.commands[-2][2][-1] < 0.08
    assert (r["last_observation_ns"] - r["initial_observation_ns"]) * 1e-9 >= 0.03


def test_no_stream_does_not_fabricate_ttft():
    with Session(provider=MockProvider(["hold()"])) as session:
        r = session.run("Hold")
    assert r["success"] and r["verified"] is None
    assert r["adapt_s"] is None and r["ttft_s"] is None
    assert r["request_to_action_s"] >= r["request_to_ready_s"] > 0


def test_local_event_keeps_live_observation_and_skips_second_call():
    script = """def on_event(event,state,params):
    if event['kind']=='slip':
        grip(width_m=params['width_m']*.5,ticks=1)
grip(width_m=.04,ticks=3)
move_joint(index=0, delta=.5)"""
    fired = False

    def monitor(obs):
        nonlocal fired
        if not fired and obs.q[-1] < 0.075:
            fired = True
            return dict(kind="slip", extra=42)

    with Session(
        hal=DummyTableHAL(control_hz=200), provider=MockProvider([script])
    ) as s:
        r = s.run(
            "Close",
            monitor=monitor,
            verify=lambda o: o.q[0] == 0 and abs(o.q[-1] - 0.02) < 0.006,
        )
    assert r["success"] and len(r["requests"]) == 1 and r["steps"] == 2
    (event,) = r["events"]
    assert event["local"] and "extra" not in event["event"]
    assert event["detected_to_action_s"] >= event["detected_to_ready_s"] >= 0


def test_decline_replans_with_fresh_sensor_and_does_not_reset():
    class Driver(DummyTableHAL):
        resets = 0

        def reset(self, **kw):
            self.resets += 1
            return super().reset(**kw)

    hal = Driver(control_hz=160)
    first = "move_joint(index=1,delta=.2,ticks=3)"

    class Planner(MockProvider):
        def generate(self, text, **kw):
            self.last = text
            return super().generate(text, **kw)

    planner = Planner([first, "hold()"])
    amended = False

    def amend(obs):
        nonlocal amended
        if not amended and obs.q[1] > 0.02:
            amended = True
            return {"kind": "change", "instruction": "Hold the new position"}

    with Session(hal=hal, provider=planner) as session:
        r = session.run("Move", monitor=amend, verify=lambda obs: 0.0 < obs.q[1] < 0.12)
    assert hal.resets == 1
    assert r["success"] and len(r["requests"]) == 2 and not r["events"][0]["local"]
    assert all(
        q["request_to_action_s"] >= q["request_to_ready_s"] for q in r["requests"]
    )
    assert "Hold the new position" in planner.last


def test_failure_records_and_tamper_detection(tmp_path):
    path = tmp_path / "bad.json"
    with Session(provider=MockProvider(["import os"])) as s:
        r = s.run("invalid", receipt=path)
    assert not r["success"] and r["request_to_ready_s"] is None
    assert r["error"] == "ProgramError" and not r["steps"]
    assert read(path) == r
    raw = json.loads(path.read_text())
    raw["result"]["success"] = True
    path.chmod(0o600)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="integrity"):
        read(path)
    summary = score_files([path, tmp_path / "missing.json"])
    assert summary["n"] == summary["invalid"] == len(summary["read_errors"]) == 2


def test_budget_is_report_only_and_includes_failures():
    slow = dict(
        success=True,
        completed=True,
        verified=True,
        request_to_ready_s=19.0,
        request_to_action_s=20.0,
        adapt_s=0.01,
    )
    failed = dict(
        success=False, completed=False, verified=False, request_to_ready_s=None
    )
    quick = dict(slow, request_to_ready_s=14.0, request_to_action_s=15.01)
    summary = summarize([slow, quick, failed], budget_s=15)
    assert summary["success_rate"] == pytest.approx(2 / 3)
    assert summary["successful_ready_in_budget"] == 1
    assert summary["successful_action_in_budget"] == 0
    assert summary["request_to_ready_s"] == dict(n=2, median=16.5, maximum=19.0)
    assert exit_code(slow) == 0 and exit_code(failed) != 0


def test_hal_errors_and_timeouts_are_failures(tmp_path):
    hal = DummyTableHAL()
    hal.capabilities = replace(hal.capabilities, live_physics=False)
    with pytest.raises(ValueError, match="live HAL"):
        Session(provider=MockProvider(["hold()"]), hal=hal)
    with Session(provider=MockProvider(["hold(ticks=999)"])) as s:
        r = s.run("Hold", max_steps=1, receipt=tmp_path / "timeout.json")
    assert not r["success"] and r["error"] == "TimeoutError" and r["ticks"] == 1
    with Session(provider=MockProvider(["hold()"])) as s:
        bad = s.run("Hold", verify=lambda _: False)
    assert bad["completed"] and not bad["success"] and not bad["verified"]


def test_scripted_cli_and_integrity(tmp_path, capsys):
    src = tmp_path / "cmd.rua"
    src.write_text("hold()")
    receipt = tmp_path / "result.json"
    assert (
        main(
            [
                "--provider",
                "mock",
                "--model",
                "offline",
                "--program",
                str(src),
                "--receipt",
                str(receipt),
            ]
        )
        == 0
    )
    r = json.loads(capsys.readouterr().out)
    assert r == read(receipt)
    assert r["requests"][0]["model"] == "offline"
    assert main(["--describe"]) == 0
    assert "grip" in json.loads(capsys.readouterr().out)["primitives"]
    src.write_text("unknown()")
    assert main(["--program", str(src)]) != 0
    assert not json.loads(capsys.readouterr().out)["success"]


def test_cross_thread_amendment_arriving_before_first_action(tmp_path):
    class Amend(MockProvider):
        def generate(self, text, **kw):
            session.emit({"kind": "change", "instruction": "Hold instead"})
            return super().generate(text, **kw)

    code = """def on_event(e,s,p):
    if e['instruction_changed'] and 'Hold' in instruction:
        hold()
move_joint(index=0, delta=.2)"""
    with Session(provider=Amend([code]), hal=DummyTableHAL(control_hz=200)) as session:
        path = tmp_path / "amended.json"
        r = session.run("Move", seed=40, verify=lambda o: o.q[0] == 0.0, receipt=path)
        with pytest.raises(RuntimeError, match="active run"):
            session.emit({"kind": "stale"})
    assert r["success"] and r["steps"] == 1 and r["events"][0]["local"]
    assert r["seed"] == 40 and read(path) == r
    assert r["events"][0]["program"]["steps"] == [["hold"]]
    assert r["requests"][0]["program"]["steps"][0][0] == "move_joint"


def test_delayed_planner_timeout_has_no_task_action(tmp_path):
    class Slow(MockProvider):
        def generate(self, *args, **kw):
            time.sleep(0.06)
            return super().generate(*args, **kw)

    path = tmp_path / "failed.json"
    with Session(provider=Slow(["hold()"]), hal=DummyTableHAL(control_hz=200)) as s:
        r = s.run("Hold", timeout_s=0.025, receipt=path)
    assert r["error"] == "TimeoutError" and not r["completed"]
    assert r["steps"] == 0 and r["request_to_action_s"] is None
    assert r["request_to_ready_s"] is None and read(path) == r


def test_criterion_counts_and_failed_observation_checks():
    with Session(
        provider=MockProvider(["hold()"] * 3), hal=DummyTableHAL(control_hz=200)
    ) as s:
        with pytest.raises(ValueError, match="images"):
            s.run("hold", images="url")
        bare = s.run("Hold")
        checked = s.run("Hold", verify=lambda obs: False)
        invalid = s.run("Hold", verify=lambda obs: "false")
    assert invalid["error"] == "ValueError" and not invalid["success"]
    result = summarize([bare, checked, invalid])
    assert result["by_criterion"] == {
        "observation_check": {"n": 2, "successful": 0},
        "program_completion": {"n": 1, "successful": 1},
    }


def test_driver_rejection_never_counts_as_first_command():
    class Reject(DummyTableHAL):
        def step(self, action, **kwargs):
            raise ValueError("device rejected command")

    with Session(provider=MockProvider(["hold()"]), hal=Reject()) as session:
        r = session.run("Hold")
    assert r["request_to_ready_s"] is not None and r["request_to_action_s"] is None
    assert r["error"] == "ValueError" and r["steps"] == 0


def test_steps_continue_across_remote_then_local_replacement():
    class Notify(DummyTableHAL):
        sent = 0

        def step(self, action, **kw):
            self.sent += 1
            if self.sent == 1:
                session.emit(
                    {"kind": "change", "instruction": "Use the second program"}
                )
            elif self.sent == 2:
                session.emit({"kind": "keep"})
            return super().step(action, **kw)

    program = """def on_event(e,s,p):
    if e['kind']=='keep' and s['step']==2 and e['step']==2:
        hold()
hold(ticks=3)"""
    with Session(
        hal=Notify(control_hz=100), provider=MockProvider(["hold(ticks=2)", program])
    ) as session:
        r = session.run("Use the first program")
    assert r["success"] and r["steps"] == 3 and len(r["requests"]) == 2
    assert [event["local"] for event in r["events"]] == [False, True]
    assert r["events"][1]["event"]["step"] == 2


def test_compile_repair_recovers_in_single_request_with_honest_clock():
    prompts = []

    class RepairingPlanner(MockProvider):
        def generate(self, text, **kw):
            prompts.append(text)
            time.sleep(0.015)
            r = super().generate(text, **kw)
            return replace(
                r,
                ttft_s=0.010,
                stream_s=0.005,
                request_to_done_s=0.015,
                tokens={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            )

    bad = "def on_event(e, s, p):\n    return []\nmove_joint(index=0, delta=.1, ticks=2)"
    good = "move_joint(index=0, delta=.1, ticks=2)"
    with Session(
        hal=DummyTableHAL(control_hz=200),
        provider=RepairingPlanner([bad, good]),
        compile_retries=1,
    ) as session:
        r = session.run(
            "Nudge joint 0",
            verify=lambda obs: abs(obs.q[0] - 0.1) < 0.008,
        )
    assert r["success"] and r["verified"] and len(r["requests"]) == 1
    assert len(prompts) == 2
    assert "PREVIOUS PROGRAM REJECTED BY RUA COMPILER" in prompts[1]
    assert "'return' is not supported" in prompts[1]
    req = r["requests"][0]
    assert req["compile_attempts"] == 2
    assert len(req["compile_repairs"]) == 1
    assert "'return' is not supported" in req["compile_repairs"][0]["error"]
    assert req["tokens"] == {
        "prompt_tokens": 200,
        "completion_tokens": 40,
        "total_tokens": 240,
    }
    assert r["request_to_action_s"] >= r["request_to_ready_s"] >= r["request_to_done_s"] >= 0.03
    assert r["adapt_s"] + r["ttft_s"] == pytest.approx(r["request_to_ready_s"])
    assert r["standby_steps"] >= 2


def test_compile_repair_catches_binding_errors_and_respects_zero_retries():
    with Session(
        hal=DummyTableHAL(control_hz=200),
        provider=MockProvider(["move_joint(index=99, ticks=2)", "hold(ticks=2)"]),
        compile_retries=1,
    ) as session:
        ok = session.run("Move safely")
    assert ok["success"] and ok["requests"][0]["compile_attempts"] == 2
    assert "not an arm joint" in ok["requests"][0]["compile_repairs"][0]["error"]

    with Session(
        hal=DummyTableHAL(control_hz=200),
        provider=MockProvider(["move_joint(index=99, ticks=2)", "hold(ticks=2)"]),
        compile_retries=0,
    ) as session:
        off = session.run("Move safely")
    assert not off["success"] and off["error"] == "ProgramError"
    assert off["requests"][0]["compile_attempts"] == 1
    assert "compile_repairs" not in off["requests"][0]


def test_cli_inspect_urdf_human_and_json(tmp_path, capsys):
    urdf = tmp_path / "mini_arm.urdf"
    urdf.write_text(
        """<robot name="mini_arm">
  <link name="base_link"/>
  <link name="link1"><collision><geometry><cylinder radius="0.03" length="0.25"/></geometry></collision></link>
  <link name="link2"><collision><geometry><cylinder radius="0.025" length="0.25"/></geometry></collision></link>
  <link name="hand"><collision><geometry><box size="0.04 0.06 0.04"/></geometry></collision></link>
  <link name="left_finger"><collision><origin xyz="0 0.02 0.05"/><geometry><box size="0.02 0.01 0.05"/></geometry></collision></link>
  <link name="right_finger"><collision><origin xyz="0 -0.02 0.05"/><geometry><box size="0.02 0.01 0.05"/></geometry></collision></link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="2.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.25"/><axis xyz="0 1 0"/>
    <limit lower="-1.8" upper="1.8" effort="50" velocity="2.0"/>
  </joint>
  <joint name="wrist_fixed" type="fixed">
    <parent link="link2"/><child link="hand"/><origin xyz="0 0 0.25"/>
  </joint>
  <joint name="finger_left" type="prismatic">
    <parent link="hand"/><child link="left_finger"/>
    <origin xyz="0 0 0.02"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="0.04" effort="20" velocity="0.2"/>
  </joint>
  <joint name="finger_right" type="prismatic">
    <parent link="hand"/><child link="right_finger"/>
    <origin xyz="0 0 0.02"/><axis xyz="0 -1 0"/>
    <limit lower="0.0" upper="0.04" effort="20" velocity="0.2"/>
  </joint>
</robot>
"""
    )
    assert main(["inspect", str(urdf), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "mini_arm"
    assert payload["dof"] == 2
    assert payload["hand"]["kind"] == "parallel_jaw"
    assert payload["hand"]["max_aperture_m"] > 0.03

    assert main(["inspect", str(urdf)]) == 0
    text = capsys.readouterr().out
    assert "Robot: mini_arm (2-DoF arm" in text
    assert "parallel_jaw" in text

    assert main(["inspect", str(tmp_path / "missing.urdf")]) == 2
    assert "file not found" in capsys.readouterr().err
