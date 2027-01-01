"""Offline image tests. Set MUSE_TEST_MODELS to include the real CPU projector."""

import argparse
import base64
import ctypes as c
import io
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import pipe2_muse as api
import muse_images as vision
from muse_settings import Settings, add_arguments, startup


def uri(fmt="PNG", size=(56, 56), color=(245, 30, 60)):
    data = io.BytesIO()
    Image.new("RGB", size, color).save(data, fmt)
    return (
        "data:image/"
        + fmt.lower()
        + ";base64,"
        + base64.b64encode(data.getvalue()).decode()
    )


def part(url):
    return dict(type="image_url", image_url=dict(url=url, detail="auto"))


def req(parts, **kw):
    return dict(model=api.MODEL, messages=[dict(role="user", content=parts)], **kw)


class Inputs(unittest.TestCase):
    def test_formats(self):
        for fmt in ("PNG", "JPEG", "WEBP", "BMP"):
            self.assertEqual(vision.decode(uri(fmt)).size, (56, 56))
        url = uri()
        variants = [
            part(url),
            dict(type="image_url", image_url=url),
            dict(type="input_image", image_url=url),
            dict(
                type="image",
                source=dict(
                    type="base64", media_type="image/png", data=url.split(",")[1]
                ),
            ),
        ]
        clean, urls = vision.normalize(req(variants)["messages"], True)
        self.assertEqual(urls, [url] * 4)
        self.assertNotIn("base64", repr(clean))
        for parts in (
            variants * 2,
            [part("file:///invalid")],
            [part("https://example.invalid")],
            [dict(type="text", text="<|patch|>")],
            [part("data:image/gif;base64,AAAA")],
        ):
            with self.assertRaises(ValueError):
                vision.normalize(req(parts)["messages"], True)
        with self.assertRaises(ValueError):
            vision.decode(uri("PNG", (8193, 1)))
        with self.assertRaises(ValueError):
            vision.decode("data:image/png;base64,AAAA")

    def test_config(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "options.json"
            path.write_text(
                json.dumps(dict(mmproj="test.gguf", vision_mode="cpu")), encoding="utf8"
            )
            args = parser.parse_args(["--config", str(path)])
            self.assertEqual(startup(args), Settings())
            self.assertEqual(args.mmproj, path.parent / "test.gguf")
            args = parser.parse_args(["--config", str(path), "--mmproj", "other.gguf"])
            startup(args)
            self.assertEqual(args.mmproj, Path("other.gguf"))
        with self.assertRaises(ValueError):
            startup(parser.parse_args(["--vision-mode", "cpu"]))

    def test_image_budget_stream(self):
        class Engine:
            def stream_infer(
                self, tokens, cap, tick, scope, settings, progress, *, image_rows
            ):
                seen.append((len(tokens), cap, scope, image_rows))
                progress([1] * cap)
                return dict(ids=[1] * cap, stop="cap", seed_ms=1, decode_ms=2)

        seen, parts = [], []
        tok = SimpleNamespace(
            encode=lambda text, parse_special: [1],
            decode=lambda ids: " to=self<|message|>...",
        )
        import muse_generation

        blocks = [(1, np.zeros((2, 6656), dtype=np.uint16))]
        result = muse_generation.generate(
            None,
            Engine(),
            SimpleNamespace(tok=tok),
            [0, 200092, 200092],
            12,
            None,
            None,
            Settings(temperature=0.2, reasoning_budget_tokens=2),
            parts.append,
            None,
            image_rows=blocks,
        )
        self.assertEqual(
            [(n, c, k) for n, c, k, _ in seen], [(3, 3, None), (7, 8, None)]
        )
        self.assertTrue(all(rows is blocks for *_, rows in seen))
        self.assertEqual(parts[-1], result["ids"])

    def test_bad_projector(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "invalid.gguf"
            p.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                vision.Projector(p)

    def test_http(self):
        class Engine:
            cached = 0
            closed = False

            def infer(self, tokens, cap, tick, scope, **kwargs):
                calls.append((tokens, cap, scope, kwargs))
                return dict(ids=[1], stop="eos", seed_ms=1, decode_ms=0)

        calls = []
        codec = SimpleNamespace(
            encode=lambda x: [1, 2],
            decode=lambda x: "ok",
            tpl=SimpleNamespace(render=lambda turns, reasoning_effort: "prompt"),
            tok=SimpleNamespace(
                encode=lambda t, parse_special: [200000, 200092, 42, 200092],
                decode=lambda ids: "prompt",
            ),
        )
        proj = SimpleNamespace(
            grid=lambda w, h: (8, 8),
            rows=Mock(
                side_effect=lambda im, n: np.full((n, 6656), im.width, np.uint16)
            ),
        )
        parts = [
            part(uri()),
            dict(type="input_text", text="describe"),
            part(uri(size=(57, 56))),
        ]
        for enabled in [False, True]:
            app = api.create_app(
                Engine(),
                codec,
                "mock-test-authentication-only",
                projector=proj if enabled else None,
            )
            with TestClient(app) as client:
                client.headers.update(
                    {
                        "Authorization": "Bearer mock-test-authentication-only",
                        "X-PipeEngine-Session": "x",
                    }
                )
                self.assertEqual(client.get("/health").json()["images"], enabled)
                post = lambda content, **kw: client.post(
                    "/v1/chat/completions", json=req(content, **kw)
                )
                if not enabled:
                    self.assertEqual(post(parts).status_code, 400)
                    continue
                self.assertEqual(post(parts, max_tokens=65500).status_code, 400)
                self.assertFalse(proj.rows.called)
                self.assertEqual(
                    post([part("data:image/png;base64,AAAA"), part(uri())]).status_code,
                    400,
                )
                r = post(parts, max_tokens=-1, reasoning_effort="high")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["timings"]["vision_tokens"], 128)
                tokens, cap, scope, kw = calls[-1]
                self.assertIsNone(scope)
                self.assertEqual(len(tokens), 134)
                self.assertEqual(cap, 65520 - 134)
                self.assertEqual(
                    [(pos, int(rows[0, 0])) for pos, rows in kw["image_rows"]],
                    [(2, 56), (69, 57)],
                )
                self.assertEqual(post("hello").status_code, 200)
                self.assertEqual(calls[-1][2:], ("x", {}))


@unittest.skipUnless(
    (Path(api.__file__).parent / "muse_fast.py").exists(), "5c164 only"
)
class ResidentTests(unittest.TestCase):
    def test_boundary(self):
        import muse_fast as f

        table = np.zeros((5, 2), np.uint16)
        tokens = [1] * 8192
        rows = np.arange(8, dtype=np.uint16).reshape(4, 2)
        blocks = [(4094, rows)]
        a, ia = f.prompt_rows(table, tokens, 0, 4096, 1, blocks)
        b, ib = f.prompt_rows(table, tokens, 4096, 8192, 1, blocks)
        self.assertIsNone(ia)
        self.assertIsNone(ib)
        np.testing.assert_array_equal(np.vstack([a[-2:], b[:2]]), rows)
        self.assertFalse(table.any())

    @unittest.skipUnless(os.environ.get("MUSE_TEST_MODELS"), "optional real CPU assets")
    def test_projection(self):
        import muse_fast as f

        root = Path(os.environ["MUSE_TEST_MODELS"])
        codec = api.native.Codec(root)
        projector = vision.Projector(root / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf")

        class DLL:
            def resume156(self, state, cursor, keep, goal):
                self.pos = keep
                self.blocks = []
                return 1

            def run156(self, state, x, n, out, mode, anchor, room, tm, idx, count):
                assert mode in (0, 1)
                self.blocks.append(
                    np.ctypeslib.as_array((c.c_ushort * (n * f.H)).from_address(x))
                    .reshape(n, f.H)
                    .copy()
                )
                self.pos += n
                c.c_int.from_address(out).value = 200008
                return self.pos

            def close95(self, state):
                return 0

        engine = f.Resident.__new__(f.Resident)
        engine.lib = DLL()
        engine.total = 0
        engine.pool156 = ThreadPoolExecutor(max_workers=1)
        engine.table = np.broadcast_to(np.uint16(0), (f.V, f.H))
        engine.state = 1
        self.addCleanup(engine.close)
        app = api.create_app(
            engine,
            codec,
            "mock-test-authentication-only",
            projector=projector,
            peer=lambda addr: True,
        )
        with TestClient(app) as client:
            client.headers["X-PipeEngine-Session"] = "same"
            for content, expected in [
                (
                    [
                        part(uri()),
                        dict(type="text", text="Identify both colors"),
                        part(uri(size=(320, 128), color=(0, 0, 240))),
                    ],
                    129,
                ),
                ("hello", 0),
            ]:
                response = client.post(
                    "/v1/chat/completions", json=req(content, max_tokens=5)
                )
                self.assertEqual(response.status_code, 200, response.text)
                timings = response.json()["timings"]
                self.assertEqual(timings.get("vision_tokens", 0), expected)
                self.assertEqual(timings["cache_n"], 0)
                present = np.vstack(engine.lib.blocks).any(axis=1)
                self.assertEqual(int(present.sum()), expected)
                if expected:
                    self.assertIsNone(engine.owner)
                    self.assertFalse(engine.committed)
                    self.assertEqual(
                        len(np.flatnonzero(np.diff(present.astype(int)) == 1)), 2
                    )


if __name__ == "__main__":
    unittest.main()
