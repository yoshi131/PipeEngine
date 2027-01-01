"""Offline compatibility checks with synthetic messages and mocked generation."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import pipe2_muse as api


def test_compat():
    session = SimpleNamespace(closed=False, cached=0)
    codec = SimpleNamespace(encode=lambda turns: [200000, 1], decode=lambda ids: "ok")
    result = dict(ids=[1], stop="cap", seed_ms=1, decode_ms=0)
    url = "/v1/chat/completions"
    req = dict(messages=[dict(role="user", content="hello")], max_tokens=6000,
               stream=True, chat_template_kwargs=dict(enable_thinking=False))
    with patch.object(api.native, "generate", return_value=result) as gen, TestClient(
        api.create_app(session, codec, "mock-test-authentication-only", peer=lambda addr: True)
    ) as client:
        response = client.post(url, json=req)
        assert response.status_code == 200 and "[DONE]" in response.text
        for effort in ("off", "none", "minimal", "disabled", "false", False, "low"):
            body = dict(req, model=api.MODEL, reasoning_effort=effort, stream=False)
            assert client.post(url, json=body).status_code == 200
        gen.reset_mock()
        for opts in (None, {"enable_thinking": 0}, {"enable_thinking": "false"},
                     {"unknown": False}, {"reasoning_effort": "invalid"}):
            r = client.post(url, json=dict(req, chat_template_kwargs=opts))
            assert r.status_code == 400
        r = client.post(url, json=dict(req, reasoning_effort="high"))
        assert r.status_code == 400 and "reasoning_effort" in r.json()["error"]["message"]
        gen.assert_not_called()


if __name__ == "__main__":
    test_compat()
