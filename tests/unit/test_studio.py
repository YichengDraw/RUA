"""Offline Studio tests. No renderer, robot runtime or browser is needed."""

import base64
from contextlib import closing
import hashlib
from html.parser import HTMLParser
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread
from unittest import SkipTest

from rua import receipts, studio


def _write(path, title, rows, **overrides):
    payload = dict(schema=1, title=title, runtime={"python": "3.11"}, metadata={},
                   episodes=rows, summary=[], aggregate=[])
    payload.update(overrides)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False,
                     separators=(",", ":")).encode("utf-8")
    record = {"payload": payload, "sha256": hashlib.sha256(raw).hexdigest()}
    path.write_text(json.dumps(record, indent=3), encoding="utf-8")
    return path


class _Document(HTMLParser):
    """Extract the actual script elements, including HTML raw-text boundaries."""

    def __init__(self, page):
        super().__init__()
        self.ids = set()
        self.scripts = []
        self.script = None
        self.policy = ""
        self.feed(page)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        assert "src" not in attrs and "href" not in attrs
        assert not any(k.startswith("on") for k in attrs)
        if tag == "script":
            self.script = attrs.get("type", "text/javascript")
            self.scripts.append([self.script, ""])
        if tag == "meta" and attrs.get("http-equiv") == "Content-Security-Policy":
            self.policy = attrs["content"]

    def handle_data(self, data):
        if self.script:
            self.scripts[-1][1] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.script = None

    def data(self):
        assert [kind for kind, _ in self.scripts] == ["application/json", "text/javascript"]
        digest = hashlib.sha256(self.scripts[1][1].encode()).digest()
        assert "script-src 'sha256-" + base64.b64encode(digest).decode() + "'" in self.policy
        return json.loads(self.scripts[0][1])


def test_benchmark_seal_and_tampering(tmp_path):
    path = _write(tmp_path / "calibration.json", "G1 · 相机", [
        dict(robot="YAM", condition="camera", calibrated=True, success=True,
             camera_rotation_error_deg=0.08, calibration_residual_m=0.002),
        dict(robot="YAM", condition="camera", calibrated=False, success=False),
    ], summary=[{"episodes": 2}], aggregate=[{"episodes": 2}])
    result = studio.load_receipt(path)
    assert result["verified"] is True
    assert result["metrics"] == dict(total=2, passed=1, failed=1, unscored=0, pass_rate=0.5)
    assert [(g["role"], g["pass_rate"]) for g in result["groups"]] == [("on", 1), ("baseline", 0)]
    assert result["groups"][0]["group"] == result["groups"][1]["group"]
    record = json.loads(path.read_bytes())
    record["payload"]["episodes"][0]["calibration_residual_m"] = 0.003
    path.write_text(json.dumps(record), encoding="utf-8")
    altered = studio.load_receipt(path)
    assert altered["verified"] is False
    assert altered["sha256"] != altered["computed_sha256"]
    assert altered["episodes"][0]["calibration_residual_m"] == 0.003
    assert not _Document(studio.render_studio_html([path])).data()["receipts"][0]["verified"]
    path.write_text(json.dumps(record["payload"]), encoding="utf-8")
    assert studio.load_receipt(path)["verified"] is False


def test_sdk_envelope_and_verdict_are_independent(tmp_path):
    path = tmp_path / "session.json"
    result = dict(criterion="observation_check", verified=False, completed=True, success=False,
                  requests=[{"instruction": "抓取", "source": "sense()", "compile_attempts": 1}])
    digest = receipts.save(path, result)
    run = studio.load_receipt(path)
    assert run["sha256"] == digest and run["verified"] is True
    row, = run["episodes"]
    assert row["verified"] is False and row["studio"]["passed"] is False
    assert row["studio"]["basis"] == "observation_check"
    assert row["studio"]["programs"][0]["source"] == "sense()"
    tampered = json.loads(path.read_bytes())
    tampered["result"]["success"] = True
    other = tmp_path / "tampered.json"
    other.write_text(json.dumps(tampered), encoding="utf-8")
    assert studio.load_receipt(other)["verified"] is False


def test_v20_receipt_seal_and_metrics(tmp_path):
    payload = {
        "benchmark": "G15_aerial_quadrotor",
        "paradigm": "rua_v2",
        "provider": "openai-compatible",
        "model": "gpt-6.3-astra",
        "summary": {"trials": 2, "qualified_sr": 1.0},
        "trials": [
            {
                "condition": "storm_gates__storm",
                "seed": 700,
                "paradigm": "rua_v2",
                "physical_success": True,
                "qualified_success": True,
                "model_activated": True,
                "step_us_p95": 310.5,
                "gates_passed": 3,
                "fault_detection_ms": 140.0,
                "delta_loc": 2,
            },
            {
                "condition": "storm_gates__storm",
                "seed": 701,
                "paradigm": "static_s0",
                "physical_success": False,
                "qualified_success": False,
                "model_activated": False,
                "step_us_p95": 180.0,
                "gates_passed": 0,
            },
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    record = {**payload, "receipt_sha256": hashlib.sha256(raw).hexdigest()}
    path = tmp_path / "g15_v20.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    loaded = studio.load_receipt(path)
    assert loaded["verified"] is True
    assert loaded["metrics"] == dict(total=2, passed=1, failed=1, unscored=0, pass_rate=0.5)
    assert [g["role"] for g in loaded["groups"]] == ["on", "baseline"]
    assert "G15_aerial_quadrotor" in loaded["title"]
    page = studio.render_studio_html([path])
    assert _Document(page).data()["receipts"][0]["verified"] is True
    tampered = dict(record, trials=[dict(payload["trials"][0], gates_passed=2)])
    bad = tmp_path / "g15_tampered.json"
    bad.write_text(json.dumps(tampered), encoding="utf-8")
    assert studio.load_receipt(bad)["verified"] is False


def test_all_gauntlets_and_showcase(tmp_path):
    mating = dict(socket_center_m=[0.38, 0.1, 0.05], peg_bottom_xyz_m=[0.381, 0.1, 0.01],
                  final_xyz_m=[0.381, 0.1, 0.056], insertion_depth_m=0.04, radial_err_xy_m=0.001,
                  clearance_mm=1.5, upright_deg=0.0, seated=True, spiral_points_searched=13)
    requests = [dict(source="sense()\nmate('red')", compile_attempts=3, compile_repairs=[
        dict(attempt=1, error="Unknown command", source="pick()"),
        dict(attempt=2, error="Missing peg", source="sense()\nmate()"),
    ], request_to_ready_s=0.48, request_to_action_s=0.61)]
    rows = [
        dict(condition="wiring", calibrated=True, robot="Panda", wiring_exact=True, success=True,
             initial_xyz_m=[0.4, 0.05, 0.025], final_xyz_m=[0.6, 0.1, 0.025],
             target_xyz_m=[0.6, 0.1], episode_max_contact_force_n=8.5, episode_max_penetration_mm=0.12,
             perceive_ms=3, esdf_ms=0, grasp_synth_ms=1.5, plan_ms=4, place_synth_ms=1),
        dict(suite="maniskill", scene="PickCube-v1", audit_status="native", native_success=False,
             controller_completed=True, target_xyz=[0.2, -0.1, 0.1], final_objects={"cube": {"pos": [1, 2, 3]}}),
        dict(disturbance="midair_drop", recovery_enabled=True, true_relift=True, recovered=True,
             success=True, detection_latency_ms=50),
        dict(scenario="amend", provider="mock", requests=[dict(source="sense()"), *requests],
             composition_ok=True, success=False),
        dict(scene="articulated_door", method="rua_screw_id", axis_estimate=[0, 0.001, 1],
             axis_world=[0, 0, -1], joint_type="revolute", axis_angle_error_deg=0.057,
             qpos_achieved=0.8, qpos_unit="rad", timings_ms={"grasp": 1, "probe": 8}, success=True),
        dict(mating, scene="mating_peg", method="rua_compliant_spiral", insert_axis=[0, 0, -1]),
        dict(scene="nonprehensile_push", method="rua_closed_loop", target_xy_m=[0.62, 0.14],
             final_xyz_m=[0.64, 0.14, 0.02], pos_tol_m=0.06, push_strokes=3, placed=True, success=True),
        dict(mating, scene="workshop", provider="mock", stage3_peg_mated=True, stage1_drawer_opened=True,
             stage2_peg_extracted=True, stage4_drawer_closed=False, success=False, requests=requests),
        dict(scene="bimanual_handoff", method="handoff", enabled=True, left_robot="Panda",
             right_robot="XArm7", left_tcp_xyz_m=[0.41, 0.12, 0.3], right_tcp_xyz_m=[0.42, -0.12, 0.3],
             min_inter_arm_clearance_m=0.018, controller_metrics={"exchange_center_m": [0.5, 0, 0.12]},
             transfer_complete=False, task_success=True, success=False),
        dict(scene="surprise_blocked_zone", method="rua_agentic", provider="mock", success=True,
             turns=[{"turn": 1, "program": "sense()"}, {"turn": 2, "program": "grasp('red')"}],
             slab_xyz_m=[0.4, 0.04, 0.02], target_clear=True),
    ]
    for i, row in enumerate(rows, 1):
        _write(tmp_path / f"g{i:02d}.json", f"G{i}", [row])
    showcase = tmp_path / "showcase"
    showcase.mkdir()
    _write(showcase / "demo.json", "Workshop showcase", [
        dict(rows[7], first_video_frame=42, video_frames=300, trajectory_xyz_m=[[0, 1, 2], [1, 1, 2]])
    ], metadata={"video": "workshop.mp4", "fps": 20})
    page = studio.render_studio_html([tmp_path, tmp_path / "g01.json"])
    doc = _Document(page)
    assert {"world", "receipt", "chart", "program", "stages", "rows", "rotate", "reset", "sample"} <= doc.ids
    runs = doc.data()["receipts"]
    assert len(runs) == 11 and all(run["verified"] for run in runs)
    assert runs[-1]["metadata"]["video"] == "workshop.mp4"
    views = [run["episodes"][0]["studio"] for run in runs]
    assert views[0]["timings_ms"] == {"Perceive": 3, "ESDF": 0, "Grasp": 1.5, "Plan": 4, "Place": 1}
    assert views[0]["geometry"]["target"] == [0.6, 0.1, 0]
    assert views[1]["passed"] is False and views[1]["geometry"]["objects"][0]["pos"] == [1, 2, 3]
    assert views[2]["role"] == "on" and "midair_drop" in views[2]["group"]
    assert len(views[3]["programs"]) == 2 and views[3]["passed"] is False
    assert views[4]["geometry"]["world"] == [0, 0, -1]
    assert views[4]["geometry"]["estimate"] == rows[4]["axis_estimate"]
    assert views[4]["timings_ms"] == {"Grasp": 1, "Probe": 8}
    assert views[5]["geometry"]["tip"] == mating["peg_bottom_xyz_m"]
    assert views[5]["geometry"]["radial"] == 0.001 and views[5]["geometry"]["depth"] == 0.04
    assert views[6]["geometry"]["target"] == [0.62, 0.14, 0]
    assert [s["id"] for s in views[7]["stages"]] == ["S1", "S2", "S3", "S4"]
    assert [s["passed"] for s in views[7]["stages"]] == [True, True, True, False]
    program, = views[7]["programs"]
    assert program["attempts"] == 3
    one, two = program["repairs"]
    assert "-pick()" in one["diff"] and "+mate()" in one["diff"]
    assert "-mate()" in two["diff"] and "+mate('red')" in two["diff"]
    assert views[8]["passed"] is False
    assert views[8]["geometry"]["handoff"] == [0.5, 0, 0.12]
    assert [a["tcp"] for a in views[8]["geometry"]["arms"]] == [
        rows[8]["left_tcp_xyz_m"], rows[8]["right_tcp_xyz_m"]]
    assert [p["source"] for p in views[9]["programs"]] == ["sense()", "grasp('red')"]
    assert views[9]["method"] == "rua_agentic"
    assert views[10]["geometry"]["path"] == [[0, 1, 2], [1, 1, 2]]


def test_missing_native_results_and_errors_stay_in_denominator(tmp_path):
    path = _write(tmp_path / "set.json", "G2", [
        dict(method="RUA Full", native_success=True),
        dict(method="RUA Full", audit_status="unavailable", error="asset missing"),
        dict(method="RUA Full", audit_status="error", error="interrupted"),
        dict(method="B · 6-DoF + MPLib", native_success=False),
    ])
    result = studio.load_receipt(path)
    assert result["metrics"] == dict(total=4, passed=1, failed=2, unscored=1, pass_rate=0.25)
    assert result["groups"][0]["pass_rate"] == 1 / 3
    assert result["groups"][1]["role"] == "baseline"
    empty = _write(tmp_path / "empty.json", "Empty", [])
    assert studio.load_receipt(empty)["metrics"]["pass_rate"] is None


def test_recorded_and_estimated_geometry_stay_separate(tmp_path):
    before = dict(objects=[dict(id="blue", centroid_m=[0.38, 0.22, 0.02], size_m=[0.15, 0.08, 0.04])],
                  target_zones={"target": [0.38, 0.22], "clear_zone": [0.38, 0.04]})
    after = dict(objects=[dict(id="blue", centroid_m=[0.38, 0.06, 0.02])])
    row = dict(scene="surprise_blocked_zone", provider="mock", success=True,
               slab_xyz_m=[0.38, 0.05, 0.02], slab_stable=True, settling_substeps=1000,
               turns=[dict(turn=1, program="push('blue', 'clear_zone')", prompt_summary=before)],
               final_scene_summary=after)
    path = _write(tmp_path / "workshop.json", "G10", [
        dict(row, method="rua_agentic"), dict(row, method="single_shot", success=False),
    ])
    run = studio.load_receipt(path)
    assert [group["role"] for group in run["groups"]] == ["on", "baseline"]
    geo = run["episodes"][0]["studio"]["geometry"]
    first, last = geo["snapshots"]
    assert first["objects"][0]["size"] == [0.15, 0.08, 0.04]
    assert first["pads"][0]["pos"] == [0.38, 0.22, 0]
    assert last["objects"][0]["pos"] == [0.38, 0.06, 0.02]
    assert geo["objects"][0]["pos"] == row["slab_xyz_m"]
    assert not geo["path"]

    poses = _write(tmp_path / "poses.json", "Insertion", [
        dict(scene="PegInsertionSide-v1", estimated_entry_xyz_m=[0.2, 0.1, 0.1],
             insert_axis=[0, 1, 0], estimated_insert_axis=[0.1, 0.99, 0], native_success=True),
        dict(scene="bimanual_stabilize_insert", socket_center_m=[0.4, 0.1, 0.05],
             radial_err_m=0.002, min_inter_arm_clearance_m=0.022, success=False),
    ])
    fitted, moving = [r["studio"]["geometry"] for r in studio.load_receipt(poses)["episodes"]]
    assert fitted["direction"] == [0.1, 0.99, 0] and fitted["socket"] is None
    assert moving["moving_socket"] and moving["radial"] == 0.002 and moving["direction"] is None
    assert [a["side"] for a in moving["arms"] if a["fixture"]] == ["left", "right"]


def test_untrusted_names_json_and_programs_are_text(tmp_path):
    attack = '</ScRiPt><img src=x onerror="bad()"><script>alert(1)</script>&\u2028\u2029'
    path = _write(tmp_path / "escape.json", attack, [
        dict(scene=attack, provider=attack, success=False, requests=[
            dict(source=attack, compile_repairs=[{"source": "sense()", "error": attack}])
        ])
    ])
    page = studio.render_studio_html([path], title="</title>" + attack)
    assert attack not in page and "<img" not in page
    assert r"\u003c/ScRiPt\u003e" in page and r"\u003c/script\u003e" in page
    assert "&lt;/title&gt;&lt;/ScRiPt&gt;" in page
    assert "http://" not in page and "https://" not in page
    assert "innerHTML" not in page and "document.write" not in page
    run, = _Document(page).data()["receipts"]
    assert run["verified"] is True and run["title"] == attack
    assert run["episodes"][0]["studio"]["programs"][0]["source"] == attack


def test_cli_one_file_and_folder_export(tmp_path):
    folder = tmp_path / "receipts"
    folder.mkdir()
    _write(folder / "a.json", "G5", [dict(success=True)])
    (folder / "info.json").write_text("{}", encoding="utf-8")
    path = _write(tmp_path / "b.json", "G7", [dict(success=False)])
    dest = tmp_path / "out" / "standalone.html"
    command = [sys.executable, "-m", "rua.studio", str(path), str(folder),
               "--no-browser", "--port", "0", "--export", str(dest)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10,
                            cwd=Path(__file__).resolve().parents[2])
    assert result.returncode == 0, result.stderr
    page = dest.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and page.strip().endswith("</html>")
    data = _Document(page).data()
    assert [r["title"] for r in data["receipts"]] == ["G7", "G5"]
    assert "info.json" in data["skipped"][0]
    assert list(dest.parent.iterdir()) == [dest]


def test_cli_forwards_no_browser_and_port_zero(tmp_path, monkeypatch):
    calls = []

    def serve(paths, host, port, open_browser):
        calls.append((paths, host, port, open_browser))

    monkeypatch.setattr(studio, "serve_studio", serve)
    assert studio.main([str(tmp_path), "--port", "0", "--no-browser"]) == 0
    assert calls == [([tmp_path], "127.0.0.1", 0, False)]


def _check_http(get):
    page = get("/", 200, "text/html")
    data = json.loads(get("/api/data.json", 200, "application/json"))
    assert data == _Document(page).data()
    assert data["receipts"][0]["verified"] is True
    get("/run.json", 404, "text/html")


def _request(conn, endpoint, status, mime):
    conn.request("GET", endpoint)
    response = conn.getresponse()
    assert response.status == status
    assert response.headers.get_content_type() == mime
    return response.read().decode("utf-8")


def test_http_handler_over_connected_sockets(tmp_path):
    """Exercise HTTP parsing and response bytes even in a sandbox that denies bind()."""
    path = _write(tmp_path / "run.json", "G9", [dict(scene="bimanual_dual_carry", success=True)])
    handler = studio._handler([path])

    def get(*args):
        client, peer = socket.socketpair()
        with client, peer, closing(HTTPConnection("localhost")) as conn:
            client.settimeout(3)
            conn.sock = client
            worker = Thread(target=handler, args=(peer, ("127.0.0.1", 0), None), daemon=True)
            worker.start()
            body = _request(conn, *args)
            worker.join(timeout=3)
            assert not worker.is_alive()
            return body

    _check_http(get)


def test_http_server_ephemeral_port(tmp_path):
    path = _write(tmp_path / "run.json", "G9", [dict(scene="bimanual_dual_carry", success=True)])
    try:
        server = studio._make_server([path], port=0)
    except PermissionError as exc:
        raise SkipTest(f"Loopback listener denied by host: {exc}") from exc
    with server:
        assert server.server_port != 0
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()

        def get(*args):
            with closing(HTTPConnection(*server.server_address, timeout=3)) as conn:
                return _request(conn, *args)

        try:
            _check_http(get)
        finally:
            server.shutdown()
            worker.join(timeout=3)
        assert not worker.is_alive()
