"""CPU-only checks for configuration precedence and request isolation."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import pipe2_muse as api
from muse_settings import Settings, add_arguments, startup
from muse_sampling import Sampler


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted invalid setting")


def test_config():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    assert startup(parser.parse_args([])) == Settings()
    with TemporaryDirectory() as temp:
        path = Path(temp) / "generation.json"
        path.write_text(json.dumps(dict(reasoning_effort="medium", max_tokens=80,
                                        temperature=0.6, context_length=300)), encoding="utf-8-sig")
        args = ["--config", str(path)]
        a = startup(parser.parse_args(args))
        assert a.max_tokens == 80 and a.reasoning_effort == "medium" and a.sampling
        b = startup(parser.parse_args(args + ["--max-tokens", "60", "--temperature", "0",
                                               "--reasoning-effort", "high", "--ctx", "400"]))
        assert b == Settings(reasoning_effort="high", max_tokens=60, context_length=400)
        path.write_text('{"exe":"ignored"}', encoding="utf8")
        reject(lambda: startup(parser.parse_args(args)))
    assert b.request(dict(max_tokens=90, max_completion_tokens="42")).max_tokens == 42
    assert b.request(dict(max_tokens=0)).remaining(390) == 10
    assert b.request(dict(max_completion_tokens=-1)).remaining(399) == 1
    assert Settings(max_tokens=0).remaining(65519) == 1
    reject(lambda: Settings(max_tokens=0).remaining(65520))
    reject(lambda: b.remaining(350))
    for bad in [dict(max_tokens=True), dict(max_tokens=-2), dict(max_tokens=1.25),
                dict(temperature=float("nan")), dict(top_k=False), dict(top_p=1.1),
                dict(repeat_penalty=0), dict(seed=-2), dict(max_tokens=False, max_completion_tokens=3)]:
        reject(lambda: b.request(bad))


def test_http():
    session = SimpleNamespace(closed=False, cached=0)
    calls = []
    def encode(turns, reasoning_effort="low"):
        calls.append(reasoning_effort)
        return [1, 2, 3]
    codec = SimpleNamespace(encode=encode, decode=lambda ids: "ok")
    data = dict(ids=[1], stop="cap", seed_ms=1, decode_ms=0)
    app = api.create_app(session, codec, "mock-test-authentication-only",
                         defaults=Settings(reasoning_effort="medium", max_tokens=42, context_length=99),
                         peer=lambda addr: True)
    with patch.object(api.native, "generate", return_value=data) as gen, TestClient(app) as client:
        for params, level, cap in [
            ({}, "medium", 42),
            (dict(reasoning_effort="xhigh", max_tokens=0), "xhigh", 96),
            (dict(chat_template_kwargs=dict(enable_thinking=False), max_tokens=-1), "low", 96),
            (dict(max_tokens=4, max_completion_tokens=8, reasoning_effort="high"), "high", 8),
            ({}, "medium", 42),
        ]:
            r = client.post("/v1/chat/completions", json=dict(
                messages=[dict(role="user", content="hello")], **params))
            assert r.status_code == 200, r.text
            assert calls[-1] == level and gen.call_args.args[1] == cap


def test_sampler():
    scores = np.array([1., 1.2, 0.])
    for field in ("frequency_penalty", "presence_penalty", "repeat_penalty"):
        sampler = Sampler(Settings(**{field: 1.5}), [1])
        assert sampler(scores) == 0
    for kwargs in [dict(top_k=1), dict(min_p=1), dict(top_p=0.01)]:
        assert Sampler(Settings(temperature=1, **kwargs), [])(scores) == 1
    a, b = [Sampler(Settings(temperature=1, seed=17), []) for _ in range(2)]
    seq = [a(scores) for _ in range(32)]
    assert seq == [b(scores) for _ in range(32)] and len(set(seq)) > 1


if __name__ == "__main__":
    test_config()
    test_http()
    test_sampler()
    print("PASS config, HTTP overrides, limits, seeded sampling and penalties")
