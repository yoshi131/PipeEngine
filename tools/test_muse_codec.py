"""Run with python -I -B tools/test_muse_codec.py MODEL_DIRECTORY."""
from pathlib import Path
import hashlib
import json
import random
import sys


def user(text):
    return dict(role="user", content=text)


def fingerprint(codec):
    cases = [[user(s)] for s in ["こんにちは。", "I'm 1234567!\n\nOK?  ", "👩‍💻 𠮷 é", "العربية 中文 한국어",
                                  "def f(x):\n    return x+1\r\n", "長文。"*1200]]
    cases.append([dict(role="system", content="日本語で"), user("1+1"), dict(role="assistant", content="2"), user("なぜ？")])
    for n in (1, 4):
        cases.append([user([dict(type="image_url", image_url={"url":"data:image/png;base64,AA=="})]*n
                           + [dict(type="text", text="何色？")])])
    digest = hashlib.sha256()

    def record(value):
        digest.update(json.dumps(value, separators=(",", ":")).encode() + b"\n")

    for case in cases:
        text = codec.tpl.render(case, reasoning_effort="low")
        if isinstance(case[-1]["content"], list):
            ids = codec.tok.encode(text, parse_special=True)
            assert ids.count(200092) == len(case[-1]["content"]) - 1
        else:
            ids = codec.encode(case)
        assert codec.tok.decode(ids) == text
        record([text, ids])
    for i in range(202048):
        record(codec.tok.decode([i]))
    gen = random.Random(65)
    for _ in range(500):
        text = codec.tok.decode(gen.choices(range(202048), k=32))
        record([text, codec.tok.encode(text, parse_special=True)])
    return digest.hexdigest()


def main(model):
    import os
    import subprocess

    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use python -I without -O")
    root = Path(__file__).resolve().parents[1]
    os.environ.pop("STRATA_ROOT", None)

    def guard(event, args):
        if event == "import" and args[0].split(".")[0] in {"strata_tokenizer", "serve"}:
            raise RuntimeError(args[0])
        if event == "open" and isinstance(args[0], str):
            if any(part.lower().startswith("strata") or part.lower() == "terminal"
                   for part in Path(args[0]).parts):
                raise RuntimeError(args[0])

    sys.addaudithook(guard)
    sys.path.insert(0, str(root / "server"))
    import pipe2_muse
    native = pipe2_muse.native
    before = sys.path.copy()
    codec = native.Codec(model)
    # Reference from 50c6317 with Strata 0.2.42, using the same fingerprint function.
    actual = fingerprint(codec)
    assert actual == "92ffae0e7fb87c7be16c91cb6133078fbb809ffe5e2b7bc30fdae2ae04c90375", actual
    assert before == sys.path
    assert not {"strata_tokenizer", "serve.frontend"} & sys.modules.keys()
    raw = "to=private<|message|>hidden<|eom|><|start|>assistant to=user<|message|>公開<|eot|>"
    assert codec.decode(codec.tok.encode(raw, parse_special=True)) == "公開"
    for check in (lambda: codec.encode([]), lambda: codec.encode([user(" ")]),
                  lambda: codec.decode([-1]), lambda: codec.decode([202048]),
                  lambda: codec.tok.encode("a", parse_special=False)):
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    cmd = [sys.executable, "-I", "-B", str(root / "pipeengine.py"), "muse"]
    help_text = subprocess.check_output(cmd + ["--help"], text=True)
    assert "--terminal" not in help_text and "--models" in help_text
    print("PASS: CLI, 9 prompts, 202048 IDs, 500 sequences, response filtering and invalid inputs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
