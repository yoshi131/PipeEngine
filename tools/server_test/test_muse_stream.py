"""Drive ASGI directly to check delivery before the worker finishes."""
import asyncio
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import pipe2_muse as api


def test_live():
    received = threading.Event()
    frames = []
    private = "to=analysis<|message|>hidden<|eom|>"
    public = "<|start|>assistant to=user<|message|>"
    outputs = {8: private, 16: private + public + "hello\ufffd",
               24: private + public + "hello world<|eot|>"}

    class Worker:
        cached = 0
        closed = False

        def stream_infer(self, x, cap, tick, scope, settings, progress):
            progress([0] * 8)
            progress([0] * 16)
            assert received.wait(4), "no content before generation finished"
            return dict(ids=[0] * 24, stop="eos", seed_ms=1, decode_ms=2)

    async def drive():
        codec = SimpleNamespace(encode=lambda t: [1], decode=lambda ids: api.native.answer(outputs[len(ids)]))
        app = api.create_app(Worker(), codec, "mock-test-authentication-only", peer=lambda addr: True)
        scope = dict(type="http", method="POST", path="/v1/chat/completions",
                     headers=[], query_string=b"", http_version="1.1", scheme="http")
        req = dict(stream=True, messages=[dict(role="user", content="hi")],
                   stream_options={"include_usage": True})
        payload = json.dumps(req).encode()
        async def receive():
            nonlocal payload
            if payload is None:
                await asyncio.Future()
            body, payload = payload, None
            return dict(type="http.request", body=body, more_body=False)

        async def send(message):
            raw = message.get("body", b"")
            if raw:
                frames.append(raw)
                if b"hello" in raw:
                    received.set()

        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send), 8)

    asyncio.run(drive())
    raw = b"".join(frames)
    assert b"hidden" not in raw and raw.endswith(b"data: [DONE]\n\n")
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: {")]
    parts = [c["delta"].get("content", "") for e in events for c in e["choices"]]
    assert "".join(parts) == "hello world"
    assert events[-1]["usage"]["completion_tokens"] == 24


if __name__ == "__main__":
    test_live()
    print("PASS early SSE, channel filtering, UTF-8 and usage")
