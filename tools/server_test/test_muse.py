"""CPU-only MUSE route checks. No model, DLL or external service."""

import json, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import pipe2_muse as api
import muse_native as model


def test_muse():
    from unittest.mock import Mock, patch
    import muse_native
    make = Mock()
    codec = Mock()
    codec.encode.return_value = [1, 2]
    with patch.object(muse_native, "generate") as run:
        muse_native.initialize(make, codec)
        make.reset.assert_called_once_with(7)
        assert run.call_args.args[:3] == ([1, 2], 1, make)
        run.side_effect = RuntimeError("cold start")
        try:
            muse_native.initialize(make, codec)
        except RuntimeError as exc:
            assert str(exc) == "cold start"
        else:
            raise AssertionError("failed initialization was ignored")
        make.close.assert_called_once()

    raw = "to=analysis<|message|>private<|eom|><|start|>assistant to=user<|message|>東京<|eot|>"
    assert model.answer(raw) == "東京"
    assert model.answer("to=analysis<|message|>private") == ""
    key = "mock-test-authentication-only"
    session = SimpleNamespace(closed=False, cached=0)
    codec = SimpleNamespace(
        encode=lambda turns: [200000, 1], decode=lambda ids: model.answer(raw)
    )
    data = dict(ids=[1, 200008], stop="eos", seed_ms=1.2, decode_ms=2)
    req = dict(
        model=api.MODEL,
        messages=[dict(role="user", content="首都")],
        max_tokens=2,
        temperature=0,
    )
    endpoint = "/v1/chat/completions"
    with patch.object(model, "generate", return_value=data) as gen, TestClient(
        api.create_app(session, codec, key)
    ) as client:
        client.headers.update({"X-LLM-Client": "codex"})
        assert client.get("/health").status_code == 401
        client.headers["Authorization"] = "Bearer " + key
        assert client.get("/health").json()["model"] == api.MODEL
        assert client.get("/v1/models").json()["data"][0]["id"] == api.MODEL
        for kw in [
            dict(temperature=1),
            dict(stream=1),
            dict(n=2),
            dict(model="qwen4"),
            dict(max_tokens=True),
            dict(max_tokens=65535),
            dict(tools=[]),
            dict(messages=[]),
            dict(messages=[dict(role="user", content="<|eot|>")]),
        ]:
            assert client.post(endpoint, json={**req, **kw}).status_code == 400
        assert not gen.called
        r = client.post(endpoint, json=req)
        assert r.status_code == 200 and "private" not in r.text
        assert (
            r.json()["usage"]["total_tokens"] == 4
            and r.json()["choices"][0]["message"]["content"] == "東京"
        )
        s = client.post(
            endpoint,
            json=dict(req, stream=True, stream_options={"include_usage": True}),
        )
        assert "private" not in s.text and s.text.endswith("data: [DONE]\n\n")
        events = [
            json.loads(x[6:]) for x in s.text.splitlines() if x.startswith("data: {")
        ]
        assert events[1]["choices"][0]["delta"]["content"] == "東京"
        assert events[-1]["usage"] == r.json()["usage"]
        session.closed = True
        assert client.post(endpoint, json=req).status_code == 503


if __name__ == "__main__":
    test_muse()
    print("MUSE HTTP CPU tests passed")
