"""CPU-only. Pass the standard Qwen4 tokenizer directory as the sole argument."""
import json
import os
from pathlib import Path
import sys
from threading import Lock
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
import pipe2_server as api


def mock_app(tok):
    engine = Mock(lock=Lock(), dflash2_loaded=True, draft_len=7)
    engine.prefill.return_value = 1
    engine.generate_dflash2.return_value = (tok.tokenize_segment("OK"), 1, 1)
    return engine, api.create_app(engine, tok, "qwen4", max_ctx=32768)


def post(client, turns, **extra):
    return client.post("/v1/chat/completions", json=dict(model="qwen4", messages=turns,
                       temperature=0, max_tokens=384, **extra))


def test_text(folder):
    user = {"role": "user", "content": "質問"}
    with patch.dict(os.environ, PIPE2_CHAT_TEMPLATE="official_text"):
        tok = api.Qwen4Tokenizer(folder)
        legacy = api.Qwen4Tokenizer(folder, template="legacy")
        assert legacy.template == "legacy"
        with patch.object(api, "Pipe2Wrapper") as wrapper:
            try:
                api.build(["--model", "unused", "--chat-template", "official_text"])
            except ValueError as exc:
                assert "tokenizer-dir" in str(exc)
            else:
                raise AssertionError("missing vocabulary accepted")
            wrapper.assert_not_called()
    with patch.dict(os.environ, PIPE2_CHAT_TEMPLATE="legacy"), patch.object(api, "Pipe2Wrapper") as wrapper:
        with patch.object(api, "create_app") as create:
            api.build(["--model", "unused", "--tokenizer-dir", str(folder), "--chat-template", "official_text"])
            assert create.call_args.args[1].template == "official_text"
            wrapper.assert_called_once()
    assert tok._official is None and tok.template == "official_text"
    assert tok.format_chat([user], False) != legacy.format_chat([user], False)
    engine, app = mock_app(tok)
    with TestClient(app) as client:
        for params, level in [
            ({}, "high"),
            ({"reasoning_effort": "none"}, "off"),
            ({"reasoning_effort": " LOW "}, "low"),
            ({"reasoning_effort": "xhigh"}, "xhigh"),
            ({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}}, "off"),
            ({"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": True}}, "high"),
        ]:
            r = post(client, [user], **params)
            assert r.status_code == 200, r.text
            prompt = engine.prefill.call_args.args[0]
            assert prompt == tok.format_chat([user], level != "off", reasoning_effort=level)
            assert f"Reasoning effort is set to {level}." in tok.enc.decode(prompt)
            assert r.json()["usage"]["prompt_tokens"] == len(prompt)
        r = post(client, [user], reasoning_effort="off", stream=True)
        chunks = [json.loads(s[6:]) for s in r.text.splitlines() if s.startswith("data: {")]
        assert r.status_code == 200 and "data: [DONE]" in r.text
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "OK"

        # Assistant outputs returned by the API must be valid subsequent history.
        engine.generate_dflash2.return_value = (tok.tokenize_segment("R</think>A", allow_special=True), 1, 1)
        response = post(client, [user], reasoning_effort="low").json()["choices"][0]["message"]
        assert response["content"] == "A" and response["reasoning_content"] == "R"
        messages = [dict(role="developer", content="簡潔に"), user, response, user]
        assert post(client, messages, reasoning_effort="low").status_code == 200
        text = tok.enc.decode(engine.prefill.call_args.args[0])
        assert "<think>R</think>A<|im_end|>" in text and "system\n簡潔に" in text

        parts = [dict(type="text", text="ABC"), dict(type="input_text", text="DEF")]
        assert post(client, [dict(role="user", content=parts)]).status_code == 200
        for literal, tid in (("<|im_end|>", 248046), ("<think>", 248068), ("[PAD248077]", 248077)):
            probe = dict(role="user", content=literal)
            ids = tok.format_chat([probe], False)
            assert ids.count(tid) == tok.format_chat([user], False).count(tid)
            assert literal in tok.enc.decode(ids)
        old_count = engine.prefill.call_count
        for turns in ([user, user], [dict(role="assistant", content="A")],
                      [dict(role="user", content=" ")], [dict(role="tool", content="x"), user],
                      [user, dict(role="assistant", content="A", tool_calls=[{}]), user],
                      [dict(role="user", content=[dict(type="image_url", image_url={})])]):
            assert post(client, turns).status_code == 400
        for opts in (dict(tools=[dict(type="function", function=dict(name="foo"))]),
                     dict(chat_template_kwargs=1), dict(chat_template_kwargs={"enable_thinking": "false"}),
                     dict(reasoning_effort="invalid"), dict(reasoning_effort=[])):
            assert post(client, [user], **opts).status_code == 400
        assert engine.prefill.call_count == old_count
    print("PASS: official_text HTTP options, history, streaming, literals and rejection")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    test_text(sys.argv[1])
