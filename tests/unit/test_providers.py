"""All transports are local. No credentials, installed CLI, or model required."""

from dataclasses import FrozenInstanceError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
import time

import pytest

from rua.providers import (
    CodexCLIProvider,
    MockProvider,
    OpenAICompatibleProvider,
    PlanResponse,
    PlannerProvider,
    ProviderError,
)


def test_scripted_provider():
    with MockProvider(["one", "two"]) as planner:
        assert isinstance(planner, PlannerProvider)
        first = planner.generate("request")
        assert isinstance(first, PlanResponse)
        assert first.text == "one" and first.request_to_done_s >= 0
        assert first.ttft_s is first.stream_s is None
        with pytest.raises(FrozenInstanceError):
            first.model = "changed"
        second = planner.generate("request", images=["image"], system="instruction")
        assert second.text == "two" and first.tokens is not second.tokens
        with pytest.raises(ProviderError, match="exhausted"):
            planner.generate("again")
    planner.close()
    with pytest.raises(ProviderError, match="closed"):
        planner.generate("again")


@pytest.fixture()
def endpoint(monkeypatch):
    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.received = (self.path, self.headers.get("Authorization"), body)
            self.send_response(server.status)
            self.send_header("Content-Type", server.media)
            self.end_headers()
            try:
                for chunk in server.content:
                    if isinstance(chunk, float):
                        time.sleep(chunk)
                    else:
                        self.wfile.write(chunk.encode())
                        self.wfile.flush()
            except OSError:
                pass  # A timeout test deliberately closes the client.

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("RUA_MODEL", "test-model")
    monkeypatch.setenv("RUA_API_KEY", "test-primary")
    monkeypatch.setenv("OPENAI_API_KEY", "test-fallback")
    with ThreadingHTTPServer(("127.0.0.1", 0), Local) as server:
        server.url = f"http://127.0.0.1:{server.server_port}/v1"
        monkeypatch.setenv("RUA_BASE_URL", server.url)
        server.status = 200
        server.media = "text/event-stream"
        server.content = []
        t = threading.Thread(target=server.serve_forever, args=(0.005,), daemon=True)
        t.start()
        try:
            yield server
        finally:
            server.shutdown()
            t.join()


def test_multimodal_sse_with_usage(endpoint):
    endpoint.content = [
        ": heartbeat\r\n\r\n",
        0.012,
        'event: message\r\ndata: {"model":"resolved","choices":[\r\n'
        'data: {"delta":{"role":"assistant","reasoning_content":"private"}}]}\r\n\r\n',
        0.012,
        'data: {"choices":[{"delta":{"content":"抓"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"取"},"finish_reason":"stop"}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n',
        "data: [DONE]\n\n",
    ]
    image = "data:image/png;base64,AA=="
    with OpenAICompatibleProvider() as client:
        assert isinstance(client, PlannerProvider)
        r = client.generate("动作", images=[image], system="plan")
    path, auth, body = endpoint.received
    assert path == "/v1/chat/completions" and auth == "Bearer test-primary"
    assert body["messages"] == [
        dict(role="system", content="plan"),
        dict(
            role="user",
            content=[
                dict(type="text", text="动作"),
                dict(type="image_url", image_url={"url": image}),
            ],
        ),
    ]
    assert body["model"] == "test-model"
    assert body["stream"] and body["stream_options"]["include_usage"]
    assert r.text == "抓取" and r.model == "resolved"
    assert r.tokens == dict(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    assert r.ttft_s >= 0.01 and r.stream_s >= 0.01
    assert r.request_to_done_s == pytest.approx(r.ttft_s + r.stream_s)
    assert "test-primary" not in repr(r) and "private" not in repr(r)
    assert os.environ["OPENAI_API_KEY"] == "test-fallback"


@pytest.mark.parametrize(
    ("stream", "key", "expected"),
    [
        (True, None, "Bearer test-fallback"),
        (False, "explicit", "Bearer explicit"),
        (False, "", None),
    ],
)
def test_normal_json_and_key_precedence(endpoint, monkeypatch, stream, key, expected):
    monkeypatch.delenv("RUA_API_KEY")
    endpoint.media = "application/json"
    endpoint.content = [
        json.dumps(
            {
                "choices": [{"message": {"content": "place"}}],
                "usage": {"total_tokens": 4},
            },
            indent=2,
        )
    ]
    client = OpenAICompatibleProvider(
        model="override",
        api_key=key,
        base_url=endpoint.url + "/chat/completions",
        stream=stream,
    )
    r = client.generate("hello")
    path, auth, body = endpoint.received
    assert auth == expected and path == "/v1/chat/completions"
    assert body["messages"] == [dict(role="user", content="hello")]
    assert body["stream"] is stream and ("stream_options" in body) == stream
    assert r.text == "place" and r.tokens == {"total_tokens": 4}
    assert r.model == body["model"] == "override" and r.request_to_done_s > 0
    assert r.ttft_s is r.stream_s is None


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (401, "test-primary"),
        (200, 'data: {"error":{"message":"test-primary"}}\n\n'),
        (200, "data: not-json\n\n"),
        (200, 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'),
        (
            200,
            '{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}]}',
        ),
    ],
)
def test_errors_never_return_partial_plans_or_secrets(endpoint, status, payload):
    endpoint.status = status
    endpoint.content = [payload]
    with pytest.raises(ProviderError) as exc:
        OpenAICompatibleProvider().generate("input")
    assert "test-primary" not in str(exc.value)


def test_timeouts(endpoint):
    endpoint.content = [0.2]
    with pytest.raises(TimeoutError):
        OpenAICompatibleProvider().generate("input", timeout_s=0.025)
    with pytest.raises(TimeoutError):
        CodexCLIProvider(
            command=[sys.executable, "-I", "-S", "-c", "import time;time.sleep(1)"]
        ).generate("input", timeout_s=0.04)


CLI_STUB = """
import json,sys,os
def receive(name):
    obj=json.loads(input())
    assert obj["method"]==name
    return obj
def answer(req,value):
    print(json.dumps({"id":req["id"],"result":value}),flush=True)
def send(name,**params):
    print(json.dumps({"method":name,"params":dict(threadId="test",**params)}),flush=True)
assert os.environ["OPENAI_API_KEY"]=="test-secret"
assert os.environ["CODEX_API_KEY"]=="test-secret-2"
answer(receive("initialize"),{})
receive("initialized")
r=receive("thread/start")
p=r["params"]
assert p["sandbox"]=="read-only" and p["ephemeral"]
assert p["model"]=="requested" and p["baseInstructions"]=="system"
assert p["config"]["model_reasoning_effort"]=="low"
answer(r,{"thread":{"id":"test"},"model":"resolved"})
r=receive("turn/start")
assert r["params"]["effort"]=="low"
assert r["params"]["input"]==[{"type":"text","text":"prompt"},{"type":"image","url":"image"}]
answer(r,{"turn":{"id":"turn"}})
send("item/reasoning/textDelta",delta="private")
send("item/agentMessage/delta",itemId="answer",delta="pick")
send("thread/tokenUsage/updated",tokenUsage={"last":{"inputTokens":10,"outputTokens":4}})
send("item/completed",item={"type":"agentMessage","id":"answer","text":"pick"})
send("turn/completed",turn={"id":"turn","status":"completed"})
"""


def test_codex_subprocess_is_optional_and_inherits_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("CODEX_API_KEY", "test-secret-2")
    cmd = [sys.executable, "-I", "-S", "-c", CLI_STUB]
    with CodexCLIProvider("requested", effort="low", command=cmd) as client:
        assert isinstance(client, PlannerProvider)
        r = client.generate("prompt", system="system", images=["image"])
    assert r.text == "pick" and r.model == "resolved"
    assert r.tokens == {"inputTokens": 10, "outputTokens": 4}
    assert r.request_to_done_s == pytest.approx(r.ttft_s + r.stream_s)
    assert "test-secret" not in repr(r) and "private" not in repr(r)
    assert os.environ["OPENAI_API_KEY"] == "test-secret"


def test_codex_subprocess_abort():
    with pytest.raises(ProviderError):
        CodexCLIProvider(command=[sys.executable, "-I", "-S", "-c", "pass"]).generate(
            "input"
        )


def test_optional_cli_needs_explicit_command(monkeypatch):
    monkeypatch.delenv("RUA_CODEX_COMMAND", raising=False)
    with pytest.raises(ValueError, match="RUA_CODEX_COMMAND"):
        CodexCLIProvider().generate("input")


def test_no_implicit_endpoint(monkeypatch):
    monkeypatch.delenv("RUA_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="RUA_BASE_URL"):
        OpenAICompatibleProvider("test")


def test_streamed_session_through_live_device(endpoint, tmp_path):
    from rua import Session
    from rua.hal import DummyTableHAL
    from rua.receipts import read

    endpoint.content = [
        0.022,
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
        0.012,
        'data: {"choices":[{"delta":{"content":"move_joint(index=0,"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"delta=.12,ticks=3)"},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    f = tmp_path / "streamed.json"
    with Session(
        hal=DummyTableHAL(control_hz=200), provider=OpenAICompatibleProvider()
    ) as session:
        r = session.run(
            "Nudge the arm", receipt=f, verify=lambda obs: abs(obs.q[0] - 0.12) < 0.008
        )
    assert r == read(f)
    assert r["success"] and r["steps"] == 3 and r["standby_steps"] >= 2
    assert (
        r["request_to_action_s"]
        >= r["request_to_ready_s"]
        >= r["request_to_done_s"]
        >= 0.034
    )
    assert r["ttft_s"] >= 0.02 and r["stream_s"] >= 0.01
    assert r["requests"][0]["provider"] == "openai_compatible"
    assert "test-primary" not in f.read_text()
    assert "move_joint" in endpoint.received[-1]["messages"][-1]["content"]
