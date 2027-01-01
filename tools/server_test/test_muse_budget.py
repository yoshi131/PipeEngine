"""Exercise budget rollover with no model or hardware."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from muse_generation import generate
from muse_settings import Settings


def test_budget():
    class Backend:
        def infer(self, prompt, cap, tick, scope):
            calls.append((prompt, cap))
            return dict(ids=[1] * cap, stop="cap", seed_ms=1, decode_ms=2)

    tok = SimpleNamespace(encode=lambda text, parse_special: [3] if text.startswith(" ") else [4, 5])
    for raw, expected in [(" to=self<|message|>private", [4, 5]),
                          (" to=user<|message|>hello", []),
                          (" to=self<|message|>private<|eom|>", [])]:
        calls = []
        tok.decode = lambda ids: raw
        data = generate(None, Backend(), SimpleNamespace(tok=tok), [0], 12, None, None,
                        Settings(reasoning_budget_tokens=3), None, None)
        assert calls == [([0], 4), ([0, 1, 1, 1, 1] + expected, 8 - len(expected))]
        assert len(data["ids"]) == 12 and data["decode_ms"] == 5
    calls = []
    generate(None, Backend(), SimpleNamespace(tok=tok), [0], 5, None, None,
             Settings(reasoning_budget_tokens=3), None, None)
    assert calls == [([0], 5)]


if __name__ == "__main__":
    test_budget()
    print("PASS thinking budget, channel transition and total limit")
